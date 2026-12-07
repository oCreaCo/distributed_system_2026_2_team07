"""GPU placement for DT-FM: assign N = pp x dp GPUs to (pipeline stage, data-parallel replica).

opt_v31_fit (2026-12-05). opt_v31's annealing on a surrogate of the step-time model, but the surrogate's constants
are not copied from the simulator's documentation: they are fitted at run time to cost_fn measurements of this
topology (least squares on log time). Only the functional structure of the model and facts from the task prompt
(or the public GPT-3 XL architecture, or generic physics) are built in.

Representation. A placement is a dp x pp grid: grid[d][s] = GPU of stage s in replica d (rank_map[gpu] = d * pp + s).
Two GPUs are interchangeable when swapping them leaves both matrices unchanged (in practice: same region); swaps
inside such a class are never tried.

Surrogate structure (parameters in brackets are fitted, see "Fitted parameters"):
    T = GA_STEPS * (max_d F_d + max_d B_d) + overlap([opt], max_s Y_s, [beta])
  F_d / B_d   forward / backward phase of replica d: (M - 1) * P + sum of stage compute + [fill_k] * sum of hop delays.
              Stage compute is [c_fwd] / [c_bwd] per micro-batch, plus [c_fwd_end] / [c_bwd_end] on the first and
              last stage (embedding, LM head). P = the largest per-micro-batch cycle: a stage's compute, a hop's rate
              or window limit A * max(1 / B, 2 d / [buf]), and the send / receive round trips of the hops around each
              stage, in two regimes: the activation A larger than the per-peer buffer (pp >= 5, one NCCL channel per
              peer) or not (pp <= 4, two channels); [read_ahead] bytes are received before the receive kernel runs.
              Pipeline rates are the nominal link rates times [pipe_eff].
  Y_s         gradient sync of stage s: reduce chain (replica 1 -> 2 -> ... -> dp-1 -> 0), then broadcast chain
              (0 -> 1 -> ... -> dp-1); each = gradient bytes / slowest chain link + sum of chain delays, link rate =
              min([dp_eff] * B, [window] / RTT). Gradient bytes = 2 x stage parameters; stage 0 also holds [emb],
              the last stage [head] extra parameters.
  overlap(x, y, k) = max(x, y) + k * min(x, y)   (CPU optimizer step and gradient sync run together).

Built-in facts (task prompt or public GPT-3 XL): 24 layers, hidden size 2048 (12 h^2 + 13 h parameters per layer),
activation A = 8 MiB (sequence 2048 x hidden 2048 x fp16), 128 micro-batches per iteration (structure: 2 gradient
accumulation steps of 64), fp16 gradients (2 bytes per parameter), TCP window ~10 MB.

Fitted parameters (initial value; bounds) - every value derived from the prompt or generic physics:
  c_fwd       compute of one stage per micro-batch: layers per stage x 2 x layer parameters x 2048 tokens at an
              assumed 100 TFLOP/s (a third of the A100 fp16 peak), i.e. ~2 ms per layer; bounds / 20 .. x 20.
  c_bwd       2 x c_fwd (backward = 2 x forward FLOPs); same bounds relative to it.
  c_fwd_end   LM head of the public GPT-3 vocabulary (50257 x 2048) at the same rate, ~2 layers; 0 .. 20 layers.
  c_bwd_end   2 x c_fwd_end; 0 .. 40 layers.
  buf         per-peer socket buffer (bytes): pp >= 5: geometric middle of [A / 8, A) (the regime needs buf < A);
              pp <= 4: geometric middle of [A, 4 A) (two channels: the message fits).
  read_ahead  0 (no read-ahead); 0 .. 4 MiB (NCCL's default buffer).
  fill_k      18 one-way delays per hop for the first micro-batch: TCP slow start from 10 segments (RFC 6928)
              needs ~log2(8 MB / 14.5 kB) ~ 9 round trips; 0 .. 60.
  pipe_eff    1 (line rate); 0.25 .. 1.
  opt         CPU optimizer step (s): a third of the fastest time measured in the design phase; / 30 .. x 1 of it.
  beta        0.5 (the prompt: "overlaps only partly"); 0 .. 1.
  window      10 MB (the prompt); 2.5 .. 40 MB.
  dp_eff      1 (line rate); 0.25 .. 1.
  emb         public GPT-3 XL token + position embedding, 50257 x 2048 + 2048 x 2048; 0 .. 2.1e8.
  head        0 (tied output embedding); 0 .. 2.1e8.
The fit minimizes the squared error of log time over all measurements so far. The model is piecewise linear (max /
min kinks) and has several basins, so: FIT_RANDOM_STARTS random parameter vectors (log-uniform / uniform inside the
bounds) and the initial guess are compared by their loss; Levenberg-Marquardt (numerical Jacobian, box constraints,
parameters held at a bound the gradient pushes against) runs from the best FIT_LM_STARTS by successive halving
(3 iterations each, the better half continues with twice as many); the winner alternates Levenberg-Marquardt with
one-parameter grid scans and a joint grid over (window, dp_eff, opt, beta), until no scan improves, the fit is exact
(RMS 1e-5) or its CPU time (FIT_CPU) is spent. Refits start from the current values; if they stay above
REFIT_RMS_RESTART they also try random starts. Identifiability is limited (e.g. compute that never limits a pipeline,
opt / beta when the gradient sync always dominates); the values only need to rank this topology's placements.

Algorithm (each step is marked "---- k." in the code):
  1. Classes of interchangeable GPUs. Tiny inputs (n! <= budget) are solved by trying every placement with cost_fn;
     a single class means every placement is equivalent.
  2. Link tables, parameter-free features of replicas / gradient chains, and the surrogate for a parameter vector.
  3. Design: N_DESIGN cost_fn calls on diverse placements (row- and column-chunked class orders, the same with random
     swaps, random permutations), then the first fit.
  4. Screening: SCREEN_RUNS short annealing runs on the fitted surrogate, as in opt_v31 (class-order chunk starts,
     half of them hotter; greedy-chain starts when there are more than MAX_CHUNK_CLASSES classes). Every result is
     measured.
  5. Halfway through the screening: N_LOCAL_DESIGN random annealing moves around the best measured result so far are
     measured (they resolve the differences the search has to rank), then all measurements are fitted again; the
     second half of the screening runs on the refitted surrogate (a poor first fit only spoils half the runs).
  6. Refinement: the REFINE_RUNS best distinct screening results (by cost_fn) are annealed again on the refitted
     surrogate, longer and from a lower temperature; the results are measured, the best is kept.
  7. Local search with cost_fn from there: GPU swaps in order of the surrogate's prediction, first improvement, until
     no swap improves or the call budget or time runs out; every REFIT_EVERY new measurements the surrogate is
     refitted to all of them and the remaining swaps are ranked again.

Budget: N_DESIGN (240) design calls + N_LOCAL_DESIGN (60) + ~15 annealing results measured; the rest goes to the
cost_fn local search (N32 ends at a local optimum after ~600-800 calls in total, N64 / N128 often use all 2000).
Search constants were not tuned on the scoring seeds (development: generated seeds 7000-7005, test: 7100-7107).

Contract: standard library only; at most `budget` cost_fn calls (cached, never exceeded); search time is CPU-time
budgeted (SA_CPU, FIT_CPU) but bounded by wall-clock marks (SA_WALL_END, WALL_CAP): official evaluator mean
12-14 s, max 19.4 s per topology; N128 (PP8 x DP16) at most 20.7 s with 9 parallel runs.
"""
import itertools
import math
import random
import time


# EVOLVE-BLOCK-START
WALL_CAP = 22.0          # s: stop everything by then (limit 30 s)
SA_CPU = 11.0            # s of CPU time for the annealing (steps 4 and 6) ...
SA_WALL_END = 17.0       # ... unless the wall clock passes this mark (s after the start) first
SCREEN_RUNS = 12         # short annealing runs ...
SCREEN_SHARE = 0.4       # ... sharing this fraction of SA_CPU / the annealing wall time
SCREEN_HOT_FACTOR = 3.0  # runs 2, 3 of every 4 start at T_START x this
REFINE_RUNS = 3          # best distinct screening results annealed again
REFINE_T_START = 0.002   # their start temperature, relative to their value
SMOOTH = 1e-3            # weight of the mean terms in the annealing objective
T_START, T_END = 0.01, 5e-5    # annealing temperature, relative to the start value (geometric schedule)
MAX_CHUNK_CLASSES = 16   # with more classes (not region-structured) the screening starts from greedy chains ...
T_START_RANDOM = 0.05    # ... at this start temperature,
SCREEN_RUNS_RANDOM = 6   # ... in fewer, longer runs
MEMO_LIMIT = 200_000     # entries per memo table of the surrogate (cleared when full)
P_ROTATE = 0.1           # probability of the segment-rotation move
N_DESIGN = 240           # cost_fn calls on diverse placements before the first fit
N_LOCAL_DESIGN = 60      # random moves around the best screening result measured before the refit
REFIT_EVERY = 250        # local search: refit after this many new measurements
FIT_CPU = 1.5            # s of CPU time per fit (the first fit: 2 x this)
FIT_RANDOM_STARTS = 300  # first fit: random parameter vectors compared with the initial guess by their loss ...
FIT_LM_STARTS = 12       # ... the best this many are fitted (successive halving)
REFIT_RANDOM_STARTS = 100  # a refit whose warm start stays above REFIT_RMS_RESTART also tries random starts
REFIT_LM_STARTS = 4
REFIT_RMS_RESTART = 0.01
FIT_ITERS = 40           # Levenberg-Marquardt iterations per run at most
SCAN_POINTS = 9          # coordinate scan between Levenberg-Marquardt runs: values tried per parameter
OVERLAP_SCAN_POINTS = 7  # joint (window, dp_eff, opt, beta) scan: values per axis for opt and beta ...
SYNC_SCAN_POINTS = 5     # ... and for window and dp_eff

# Facts from the task prompt and the public GPT-3 XL architecture
LAYERS = 24
HIDDEN = 2048
LAYER_PARAMS = 12 * HIDDEN ** 2 + 13 * HIDDEN
ACT_BYTES = 8 * 2 ** 20          # activation (and its gradient) per micro-batch: 2048 tokens x 2048 x fp16
TOKENS = ACT_BYTES // (2 * HIDDEN)
MICRO_BATCHES, GA_STEPS = 64, 2  # 128 micro-batches per iteration
GRAD_BYTES_PER_PARAM = 2         # fp16 gradients
ASSUMED_FLOPS = 100e12           # for the initial compute guess only (a third of the A100 fp16 peak)
VOCAB = 50257                    # public GPT-3 vocabulary (initial embedding / LM-head guesses only)
PARAMS = ("c_fwd", "c_fwd_end", "c_bwd", "c_bwd_end", "buf", "read_ahead", "fill_k", "pipe_eff",
          "opt", "beta", "window", "dp_eff", "emb", "head")
LOG_SCALE = {"c_fwd", "c_bwd", "buf", "opt", "window"}    # fitted on a log scale; the others linearly


def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    t_start = time.time()
    n = pp * dp
    rng = random.Random(12345)
    if n == 1:
        return [0]

    def time_left():
        return WALL_CAP - (time.time() - t_start)

    # ---- cost_fn with a cache and a hard budget; every measurement is kept for the fit ---------------------------
    calls = 0
    cache = {}
    measurements = []                             # (grid, seconds)

    def to_rank_map(grid):
        rank_map = [0] * n
        for d in range(dp):
            for s in range(pp):
                rank_map[grid[d][s]] = d * pp + s
        return rank_map

    def measured(grid):
        """cost_fn of a grid, or None when the budget is spent."""
        nonlocal calls
        key = tuple(to_rank_map(grid))
        if key not in cache:
            if calls >= budget:
                return None
            calls += 1
            cache[key] = cost_fn(list(key))
            measurements.append(([row[:] for row in grid], cache[key]))
        return cache[key]

    # ---- 1. classes of interchangeable GPUs; trivial inputs ------------------------------------------------------
    def interchangeable(i, k):
        if delay_ms[i][k] != delay_ms[k][i] or bandwidth_gbps[i][k] != bandwidth_gbps[k][i]:
            return False
        for j in range(n):
            if j != i and j != k and (delay_ms[i][j] != delay_ms[k][j] or delay_ms[j][i] != delay_ms[j][k]
                                      or bandwidth_gbps[i][j] != bandwidth_gbps[k][j]
                                      or bandwidth_gbps[j][i] != bandwidth_gbps[j][k]):
                return False
        return True

    cls = [-1] * n
    num_classes = 0
    for i in range(n):
        if cls[i] < 0:
            cls[i] = num_classes
            for k in range(i + 1, n):
                if cls[k] < 0 and interchangeable(i, k):
                    cls[k] = num_classes
            num_classes += 1

    if num_classes == 1:                          # all GPUs interchangeable: every placement is equivalent
        return list(range(n))
    if math.factorial(n) <= budget:               # tiny inputs: try every placement with cost_fn
        best = min(itertools.permutations(range(n)), key=lambda perm: cost_fn(list(perm)))
        return list(best)
    members = [[g for g in range(n) if cls[g] == c] for c in range(num_classes)]

    # ---- 2. link tables, parameter-free features, the surrogate ---------------------------------------------------
    delay = [[delay_ms[i][j] / 1e3 for j in range(n)] for i in range(n)]                 # s
    rate = [[max(bandwidth_gbps[i][j], 1e-9) * 1e9 / 8 for j in range(n)] for i in range(n)]   # bytes / s
    A = ACT_BYTES
    channels = 2 if pp <= 4 else 1                # NCCL p2p channels (TCP connections) per peer
    layers = LAYERS / pp
    shared_queue = {}                             # (prev, mid, next): ACKs of the incoming hop share the netem queue

    def shared(prv, mid, nxt):
        key = (prv, mid, nxt)
        if key not in shared_queue:
            shared_queue[key] = (delay_ms[mid][prv] == delay_ms[mid][nxt]
                                 and bandwidth_gbps[mid][prv] == bandwidth_gbps[mid][nxt])
        return shared_queue[key]

    def phase_features(order):
        """One phase of one replica, GPUs in data-flow order: (sum of hop delays, largest delay, largest 1 / rate,
        first hop, last hop, middle stages), hop = (delay, 1 / rate), middle = (incoming hop, outgoing hop, shared)."""
        hops = [(delay[a][b], 1 / rate[a][b]) for a, b in zip(order, order[1:])]
        if not hops:
            return 0.0, 0.0, 0.0, None, None, []
        middles = [(hops[i - 1], hops[i], shared(order[i - 1], order[i], order[i + 1])) for i in range(1, pp - 1)]
        return (sum(d for d, _ in hops), max(d for d, _ in hops), max(r for _, r in hops), hops[0], hops[-1], middles)

    def chain_features(column):
        """Gradient sync of one stage, column[d] = GPU of replica d: per chain (slowest rate, largest delay, sum of
        delays) for the reduce and the broadcast chain."""
        chains = []
        for chain in ([(d, (d + 1) % dp) for d in range(1, dp)], [(d, d + 1) for d in range(dp - 1)]):
            links = [(column[a], column[b]) for a, b in chain]
            chains.append((min(rate[a][b] for a, b in links), max(delay[a][b] for a, b in links),
                           sum(delay[a][b] for a, b in links)))
        return chains

    def phase_time(feat, c_mid, c_end, th):
        """(M - 1) * P + sum of compute + fill_k * sum of delays; th = the parameter dict."""
        sum_d, max_d, max_inv, first, last, middles = feat
        if first is None:
            return MICRO_BATCHES * c_end
        buf, read_ahead, inv_eff = channels * th["buf"], th["read_ahead"], 1 / th["pipe_eff"]
        period = c_end                            # >= c_mid (the end stages add the embedding / head)
        hop = A * max(max_inv * inv_eff, 2 * max_d / buf)
        if hop > period:
            period = hop
        if A > buf:                               # every send / recv waits for a window round trip
            recv_bytes = max(0.0, A - buf - read_ahead) * inv_eff
            send_bytes = (A - buf) * inv_eff
            period = max(period, 2 * first[0] + send_bytes * first[1], 2 * last[0] + recv_bytes * last[1])
            for (d_in, inv_in), (d_out, inv_out), sh in middles:
                v = c_mid + 2 * d_in + recv_bytes * inv_in + 2 * d_out + send_bytes * inv_out
                if sh:                            # backlog in the shared queue
                    backlog = buf * inv_out * inv_eff - 2 * d_out
                    if backlog > 0:
                        v += backlog
                if v > period:
                    period = v
        else:                                     # message fits: 2- and 3-micro-batch cycles through the ACKs
            two = max(0.0, 2 * A - buf) * inv_eff
            three = max(0.0, 4 * A - 2 * buf - read_ahead) * inv_eff
            two_shared = max(0.0, 3 * A - buf - read_ahead) * inv_eff
            for (d_in, _), (d_out, inv_out), sh in middles:
                v = (2 * d_out + c_mid + two * inv_out) / 2
                v3 = (2 * d_in + 2 * d_out + c_mid + three * inv_out) / 3
                if v3 > v:
                    v = v3
                if sh:
                    v2 = (2 * d_out + c_mid + two_shared * inv_out) / 2
                    if v2 > v:
                        v = v2
                if v > period:
                    period = v
        compute_sum = 2 * c_end + (pp - 2) * c_mid
        return (MICRO_BATCHES - 1) * period + compute_sum + th["fill_k"] * sum_d

    def stage_grad_bytes(th, s):
        params = layers * LAYER_PARAMS + (th["emb"] if s == 0 else 0) + (th["head"] if s == pp - 1 else 0)
        return GRAD_BYTES_PER_PARAM * params

    def chain_time(feat, grad, th):
        total = 0.0
        for slowest_rate, max_d, sum_d in feat:
            bw = th["dp_eff"] * slowest_rate
            if max_d > 0:
                bw = min(bw, th["window"] / (2 * max_d))
            total += grad / bw + sum_d
        return total

    def combine(fwd, bwd, sync, th):
        y, opt = max(sync), th["opt"]
        return GA_STEPS * (max(fwd) + max(bwd)) + max(opt, y) + th["beta"] * min(opt, y)

    # features memoized by the class sequence (interchangeable GPUs give equal features)
    row_feature_memo, column_feature_memo = {}, {}

    def row_features(row):
        key = tuple([cls[g] for g in row])
        if key not in row_feature_memo:
            if len(row_feature_memo) > MEMO_LIMIT:
                row_feature_memo.clear()
            row_feature_memo[key] = (phase_features(row), phase_features(row[::-1]))
        return row_feature_memo[key]

    def column_features(column):
        key = tuple([cls[g] for g in column])
        if key not in column_feature_memo:
            if len(column_feature_memo) > MEMO_LIMIT:
                column_feature_memo.clear()
            column_feature_memo[key] = chain_features(column)
        return column_feature_memo[key]

    # the surrogate used by the search: the current parameters, times memoized by class sequence
    model = {}
    replica_memo, sync_memo = {}, {}

    def set_model(th):
        model.clear()
        model.update(th)
        model["grad"] = [stage_grad_bytes(th, s) for s in range(pp)]
        replica_memo.clear()
        sync_memo.clear()

    def replica_times(row):
        key = tuple([cls[g] for g in row])
        if key not in replica_memo:
            if len(replica_memo) > MEMO_LIMIT:
                replica_memo.clear()
            f_fwd, f_bwd = row_features(row)
            th = model
            replica_memo[key] = (phase_time(f_fwd, th["c_fwd"], th["c_fwd"] + th["c_fwd_end"], th),
                                 phase_time(f_bwd, th["c_bwd"], th["c_bwd"] + th["c_bwd_end"], th))
        return replica_memo[key]

    def sync_time(column, s):
        """Gradient sync of stage s; column[d] = GPU of replica d."""
        if dp == 1:
            return 0.0
        key = (s, tuple([cls[g] for g in column]))
        if key not in sync_memo:
            if len(sync_memo) > MEMO_LIMIT:
                sync_memo.clear()
            sync_memo[key] = chain_time(column_features(column), model["grad"][s], model)
        return sync_memo[key]

    def iteration_time(fwd, bwd, sync):
        return combine(fwd, bwd, sync, model)

    def annealing_objective(fwd, bwd, sync):
        mean_terms = GA_STEPS * (sum(fwd) + sum(bwd)) / dp + sum(sync) / pp
        return iteration_time(fwd, bwd, sync) + SMOOTH * mean_terms

    def predicted(grid):
        times = [replica_times(row) for row in grid]
        sync = [sync_time([grid[d][s] for d in range(dp)], s) for s in range(pp)]
        return iteration_time([t[0] for t in times], [t[1] for t in times], sync)

    # ---- the fit: Levenberg-Marquardt on log time over all measurements ------------------------------------------
    def parameter_space():
        """Initial values and bounds (see the module docstring)."""
        fastest = min(c for _, c in measurements)
        layer_fwd = 2 * LAYER_PARAMS * TOKENS / ASSUMED_FLOPS
        head_fwd = 2 * VOCAB * HIDDEN * TOKENS / ASSUMED_FLOPS
        c_fwd = layers * layer_fwd
        space = {"c_fwd": (c_fwd, c_fwd / 20, c_fwd * 20),
                 "c_fwd_end": (head_fwd, 0.0, 20 * layer_fwd),
                 "c_bwd": (2 * c_fwd, 2 * c_fwd / 20, 2 * c_fwd * 20),
                 "c_bwd_end": (2 * head_fwd, 0.0, 40 * layer_fwd),
                 "buf": (10e6, 2 ** 19, 20 * 2 ** 20),
                 "read_ahead": (0.0, 0.0, 4 * 2 ** 20),
                 "fill_k": (18.0, 0.0, 60.0),
                 "pipe_eff": (1.0, 0.25, 1.0),
                 "opt": (fastest / 3, fastest / 90, fastest),
                 "beta": (0.5, 0.0, 1.0),
                 "window": (10e6, 2.5e6, 40e6),
                 "dp_eff": (1.0, 0.25, 1.0),
                 "emb": (float(VOCAB * HIDDEN + TOKENS * HIDDEN), 0.0, 2.1e8),
                 "head": (0.0, 0.0, 2.1e8)}
        return space

    def to_z(th, space):
        return [math.log(th[p]) if p in LOG_SCALE else th[p] / (space[p][2] - space[p][1]) for p in PARAMS]

    def from_z(z, space):
        th = {}
        for p, v in zip(PARAMS, z):
            lo, hi = space[p][1], space[p][2]
            th[p] = min(max(math.exp(v) if p in LOG_SCALE else v * (hi - lo), lo), hi)
        return th

    def fit(starts, cpu_seconds, random_starts=0, lm_starts=1):
        """Parameters (dict) fitted to all measurements and their RMS log error. The given starts and random_starts
        random parameter vectors (log-uniform / uniform inside the bounds) are compared by their loss; the
        lm_starts best are fitted, the best fit wins."""
        space = parameter_space()
        cpu_end = time.process_time() + cpu_seconds
        # parameter-free data: unique replica rows and (column, stage) pairs; per measurement their indices
        row_index, col_index, rows, cols, data = {}, {}, [], [], []
        for grid, cost in measurements:
            r_ids, c_ids = [], []
            for row in grid:
                key = tuple([cls[g] for g in row])
                if key not in row_index:
                    row_index[key] = len(rows)
                    rows.append(row_features(row))
                r_ids.append(row_index[key])
            if dp > 1:
                for s in range(pp):
                    column = [grid[d][s] for d in range(dp)]
                    key = (s, tuple([cls[g] for g in column]))
                    if key not in col_index:
                        col_index[key] = len(cols)
                        cols.append((s, column_features(column)))
                    c_ids.append(col_index[key])
            data.append((r_ids, c_ids, math.log(cost)))

        def residuals(z, parts=None, base=None):
            """Log-time residuals; parts / base: recompute only the parts a parameter touches."""
            th = from_z(z, space)
            fwd = bwd = sync = None
            if base is not None:
                fwd, bwd, sync = base
            if base is None or "fwd" in parts:
                fwd = [phase_time(f, th["c_fwd"], th["c_fwd"] + th["c_fwd_end"], th) for f, _ in rows]
            if base is None or "bwd" in parts:
                bwd = [phase_time(b, th["c_bwd"], th["c_bwd"] + th["c_bwd_end"], th) for _, b in rows]
            if base is None or "sync" in parts:
                grad = [stage_grad_bytes(th, s) for s in range(pp)]
                sync = [chain_time(feat, grad[s], th) for s, feat in cols]
            res = []
            for r_ids, c_ids, log_cost in data:
                t = combine([fwd[i] for i in r_ids], [bwd[i] for i in r_ids], [sync[i] for i in c_ids] or [0.0], th)
                res.append(math.log(t) - log_cost)
            return res, (fwd, bwd, sync)

        touches = {"c_fwd": ("fwd",), "c_fwd_end": ("fwd",), "c_bwd": ("bwd",), "c_bwd_end": ("bwd",),
                   "buf": ("fwd", "bwd"), "read_ahead": ("fwd", "bwd"), "fill_k": ("fwd", "bwd"),
                   "pipe_eff": ("fwd", "bwd"), "opt": (), "beta": (), "window": ("sync",), "dp_eff": ("sync",),
                   "emb": ("sync",), "head": ("sync",)}
        lo_z = to_z({p: space[p][1] for p in PARAMS}, space)
        hi_z = to_z({p: space[p][2] for p in PARAMS}, space)
        candidates = [to_z({p: min(max(start[p], space[p][1]), space[p][2]) for p in PARAMS}, space)
                      for start in starts]
        for _ in range(random_starts):
            candidates.append([rng.uniform(lo, hi) for lo, hi in zip(lo_z, hi_z)])
        screened_starts = []
        for z in candidates:
            res, parts_now = residuals(z)
            screened_starts.append((sum(r * r for r in res), z, res, parts_now))
        screened_starts.sort(key=lambda c: c[0])
        exact = 1e-10 * len(data)                 # RMS 1e-5: nothing left to fit

        def out_of_time():
            return time.process_time() > cpu_end or time_left() < 3

        def levenberg_marquardt(z, res, parts_now, loss, iterations=FIT_ITERS):
            """Projected Levenberg-Marquardt from z until no progress; returns the final state."""
            damping = 1e-3
            k = len(PARAMS)
            for _ in range(iterations):
                if out_of_time() or loss < exact:
                    break
                # numerical Jacobian, one column per parameter (forward differences, inward at the upper bound)
                jac = []
                for j, p in enumerate(PARAMS):
                    h = 1e-4 if p in LOG_SCALE else 1e-4 + 1e-4 * abs(z[j])
                    if z[j] + h > hi_z[j]:
                        h = -h
                    zj = z[:]
                    zj[j] += h
                    res_j, _ = residuals(zj, touches[p], parts_now)
                    jac.append([(a - b) / h for a, b in zip(res_j, res)])
                jtr = [sum(x * y for x, y in zip(jac[a], res)) for a in range(k)]
                # parameters at a bound that the gradient pushes outward stay there (projected method)
                free = [a for a in range(k) if not (z[a] <= lo_z[a] and jtr[a] > 0 or z[a] >= hi_z[a] and jtr[a] < 0)]
                jtj = [[sum(x * y for x, y in zip(jac[a], jac[b])) for b in free] for a in free]
                improved = False
                while damping < 1e8:
                    # solve (J'J + damping * diag(J'J)) step = -J'r on the free parameters (Gaussian elimination)
                    f_n = len(free)
                    m = [jtj[a][:] + [-jtr[free[a]]] for a in range(f_n)]
                    for a in range(f_n):
                        m[a][a] += damping * (jtj[a][a] + 1e-12)
                    for col in range(f_n):
                        piv = max(range(col, f_n), key=lambda r: abs(m[r][col]))
                        m[col], m[piv] = m[piv], m[col]
                        if abs(m[col][col]) < 1e-300:
                            continue
                        for r in range(col + 1, f_n):
                            f = m[r][col] / m[col][col]
                            if f:
                                for c in range(col, f_n + 1):
                                    m[r][c] -= f * m[col][c]
                    free_step = [0.0] * f_n
                    for a in range(f_n - 1, -1, -1):
                        if abs(m[a][a]) > 1e-300:
                            free_step[a] = (m[a][f_n] - sum(m[a][c] * free_step[c] for c in range(a + 1, f_n))) / m[a][a]
                    step = [0.0] * k
                    for a, dv in zip(free, free_step):
                        step[a] = dv
                    z_new = [min(max(v + dv, lo), hi) for v, dv, lo, hi in zip(z, step, lo_z, hi_z)]
                    res_new, parts_new = residuals(z_new)
                    loss_new = sum(r * r for r in res_new)
                    if loss_new < loss:
                        improved = loss_new < loss * (1 - 1e-6)
                        z, res, parts_now, loss = z_new, res_new, parts_new, loss_new
                        damping = max(damping / 3, 1e-9)
                        break
                    damping *= 4
                if not improved:
                    break
            return z, res, parts_now, loss

        def coordinate_scan(z, res, parts_now, loss):
            """One parameter at a time: the best of SCAN_POINTS values spread over its bounds, if it is better
            (escapes the local minima of the max / min kinks). Returns the state and whether it improved."""
            improved = False
            for j, p in enumerate(PARAMS):
                if out_of_time():
                    break
                best_j = None
                for t in range(SCAN_POINTS):
                    zj = z[:]
                    zj[j] = lo_z[j] + (hi_z[j] - lo_z[j]) * (t + 0.5) / SCAN_POINTS
                    res_j, _ = residuals(zj, touches[p], parts_now)
                    loss_j = sum(r * r for r in res_j)
                    if loss_j < loss * (1 - 1e-3) and (best_j is None or loss_j < best_j[0]):
                        best_j = (loss_j, zj)
                if best_j is not None:
                    z = best_j[1]
                    res, parts_now = residuals(z)
                    loss = sum(r * r for r in res)
                    improved = True
            return z, res, parts_now, loss, improved

        def overlap_scan(z, res, parts_now, loss):
            """Joint grid over the gradient-sync parameters (window, dp_eff) and the overlap (opt, beta). Two kinks
            have a second basin that neither Levenberg-Marquardt nor one-parameter scans can leave: the overlap
            max(opt, Y) + beta * min(opt, Y) with opt and Y in swapped roles, and the gradient link rate
            min(dp_eff * B, window / RTT) with the two limits swapped. Returns the state and whether it improved."""
            j_opt, j_beta, j_win, j_eff = (PARAMS.index(p) for p in ("opt", "beta", "window", "dp_eff"))
            fwd, bwd, _ = parts_now
            pipeline = [GA_STEPS * (max(fwd[i] for i in r_ids) + max(bwd[i] for i in r_ids)) for r_ids, _, _ in data]
            log_costs = [log_cost for _, _, log_cost in data]
            opts = [math.exp(lo_z[j_opt] + (hi_z[j_opt] - lo_z[j_opt]) * (u + 0.5) / OVERLAP_SCAN_POINTS)
                    for u in range(OVERLAP_SCAN_POINTS)]
            betas = [space["beta"][2] * v / (OVERLAP_SCAN_POINTS - 1) for v in range(OVERLAP_SCAN_POINTS)]
            best_scan = None
            for t in range(SYNC_SCAN_POINTS):
                for w in range(SYNC_SCAN_POINTS):
                    z_s = z[:]
                    z_s[j_win] = lo_z[j_win] + (hi_z[j_win] - lo_z[j_win]) * (t + 0.5) / SYNC_SCAN_POINTS
                    z_s[j_eff] = lo_z[j_eff] + (hi_z[j_eff] - lo_z[j_eff]) * (w + 0.5) / SYNC_SCAN_POINTS
                    _, (_, _, sync) = residuals(z_s, ("sync",), parts_now)
                    y = [max([sync[i] for i in c_ids] or [0.0]) for _, c_ids, _ in data]
                    for u, opt in enumerate(opts):
                        if out_of_time():
                            return z, res, parts_now, loss, False
                        lo_y = [min(opt, v) for v in y]
                        hi_y = [max(opt, v) for v in y]
                        for v, beta in enumerate(betas):
                            loss_c = 0.0
                            for pl, h, l, lc in zip(pipeline, hi_y, lo_y, log_costs):
                                r = math.log(pl + h + beta * l) - lc
                                loss_c += r * r
                            if loss_c < loss * (1 - 1e-3) and (best_scan is None or loss_c < best_scan[0]):
                                z_c = z_s[:]
                                z_c[j_opt] = math.log(opt)
                                z_c[j_beta] = beta / (space["beta"][2] - space["beta"][1])
                                best_scan = (loss_c, z_c)
            if best_scan is None:
                return z, res, parts_now, loss, False
            z = best_scan[1]
            res, parts_now = residuals(z)
            return z, res, parts_now, sum(r * r for r in res), True

        # successive halving: short Levenberg-Marquardt runs from the best starts, the better half continues with
        # twice the iterations, until one is left
        pool = [(z, res, parts_now, loss) for loss, z, res, parts_now in screened_starts[:lm_starts]]
        iterations = 3
        while True:
            pool = [levenberg_marquardt(*state, iterations=iterations) for state in pool]
            pool.sort(key=lambda state: state[3])
            if len(pool) == 1 or pool[0][3] < exact or out_of_time():
                break
            pool = pool[:(len(pool) + 1) // 2]
            iterations *= 2
        # the winner: alternate scans (to leave local minima) and Levenberg-Marquardt
        z, res, parts_now, loss = levenberg_marquardt(*pool[0])
        while not out_of_time() and loss > exact:
            z, res, parts_now, loss, improved = coordinate_scan(z, res, parts_now, loss)
            z, res, parts_now, loss, improved_overlap = overlap_scan(z, res, parts_now, loss)
            if not improved and not improved_overlap:
                break
            z, res, parts_now, loss = levenberg_marquardt(z, res, parts_now, loss)
        return from_z(z, space), math.sqrt(loss / len(data))

    # ---- annealing on the surrogate (steps 4 and 6) ---------------------------------------------------------------
    def anneal(grid, cpu_seconds, wall_deadline, t_start_rel=None):
        """Returns the best grid seen (by the surrogate iteration time) and its value."""
        grid = [row[:] for row in grid]
        times = [replica_times(row) for row in grid]
        fwd, bwd = [t[0] for t in times], [t[1] for t in times]
        sync = [sync_time([grid[d][s] for d in range(dp)], s) for s in range(pp)]
        current = annealing_objective(fwd, bwd, sync)
        best_value, best_grid = iteration_time(fwd, bwd, sync), [row[:] for row in grid]
        temp_hi, temp_lo = (t_start_rel or T_START) * best_value, T_END * best_value
        cpu0, wall0 = time.process_time(), time.time()
        temp = temp_hi
        step = 0
        while True:
            step += 1
            if step % 256 == 0:
                frac = max((time.process_time() - cpu0) / cpu_seconds,
                           (time.time() - wall0) / max(wall_deadline - wall0, 1e-9))
                if frac >= 1:
                    break
                temp = temp_hi * (temp_lo / temp_hi) ** frac
            move = rng.random()
            if dp > 1 and move < 0.2:             # swap two replicas: only the gradient chains change
                d1, d2 = rng.sample(range(dp), 2)
                grid[d1], grid[d2] = grid[d2], grid[d1]
                fwd[d1], fwd[d2] = fwd[d2], fwd[d1]
                bwd[d1], bwd[d2] = bwd[d2], bwd[d1]
                new_sync = [sync_time([grid[d][s] for d in range(dp)], s) for s in range(pp)]
                value = annealing_objective(fwd, bwd, new_sync)
                if value <= current or rng.random() < math.exp((current - value) / temp):
                    current, sync = value, new_sync
                else:
                    grid[d1], grid[d2] = grid[d2], grid[d1]
                    fwd[d1], fwd[d2] = fwd[d2], fwd[d1]
                    bwd[d1], bwd[d2] = bwd[d2], bwd[d1]
                    continue
            elif dp > 1 and move < 0.5:           # swap the tails (stages s0..pp-1) of two replicas
                d1, d2 = rng.sample(range(dp), 2)
                s0 = rng.randrange(1, pp) if pp > 1 else 0
                old_rows, old_times, old_sync = (grid[d1], grid[d2]), (fwd[d1], bwd[d1], fwd[d2], bwd[d2]), sync[:]
                grid[d1], grid[d2] = grid[d1][:s0] + grid[d2][s0:], grid[d2][:s0] + grid[d1][s0:]
                fwd[d1], bwd[d1] = replica_times(grid[d1])
                fwd[d2], bwd[d2] = replica_times(grid[d2])
                for s in range(s0, pp):
                    sync[s] = sync_time([grid[d][s] for d in range(dp)], s)
                value = annealing_objective(fwd, bwd, sync)
                if value <= current or rng.random() < math.exp((current - value) / temp):
                    current = value
                else:
                    grid[d1], grid[d2] = old_rows
                    fwd[d1], bwd[d1], fwd[d2], bwd[d2] = old_times
                    sync = old_sync
                    continue
            elif pp > 1 and move < 0.5 + P_ROTATE:  # rotate a segment of one replica by one position
                d1 = rng.randrange(dp)
                i, j = sorted(rng.sample(range(pp), 2))
                old_row, old_times, old_sync = grid[d1], (fwd[d1], bwd[d1]), sync[:]
                segment = old_row[i:j + 1]
                segment = segment[-1:] + segment[:-1] if rng.random() < 0.5 else segment[1:] + segment[:1]
                grid[d1] = old_row[:i] + segment + old_row[j + 1:]
                fwd[d1], bwd[d1] = replica_times(grid[d1])
                for s in range(i, j + 1):
                    sync[s] = sync_time([grid[d][s] for d in range(dp)], s)
                value = annealing_objective(fwd, bwd, sync)
                if value <= current or rng.random() < math.exp((current - value) / temp):
                    current = value
                else:
                    grid[d1] = old_row
                    fwd[d1], bwd[d1] = old_times
                    sync = old_sync
                    continue
            else:                                 # swap two GPUs of different classes
                d1, s1, d2, s2 = rng.randrange(dp), rng.randrange(pp), rng.randrange(dp), rng.randrange(pp)
                a, b = grid[d1][s1], grid[d2][s2]
                if cls[a] == cls[b]:
                    continue
                old = (fwd[d1], bwd[d1], fwd[d2], bwd[d2], sync[s1], sync[s2])
                grid[d1][s1], grid[d2][s2] = b, a
                fwd[d1], bwd[d1] = replica_times(grid[d1])
                if d2 != d1:
                    fwd[d2], bwd[d2] = replica_times(grid[d2])
                sync[s1] = sync_time([grid[d][s1] for d in range(dp)], s1)
                if s2 != s1:
                    sync[s2] = sync_time([grid[d][s2] for d in range(dp)], s2)
                value = annealing_objective(fwd, bwd, sync)
                if value <= current or rng.random() < math.exp((current - value) / temp):
                    current = value
                else:
                    grid[d1][s1], grid[d2][s2] = a, b
                    fwd[d1], bwd[d1], fwd[d2], bwd[d2], sync[s1], sync[s2] = old
                    continue
            value = iteration_time(fwd, bwd, sync)
            if value < best_value - 1e-12:
                best_value, best_grid = value, [row[:] for row in grid]
        return best_grid, best_value

    def chunked_grid(class_order, by_column):
        """GPUs listed class by class in class_order, filled into the grid row by row (replicas made of few
        classes) or column by column (stage groups made of few classes)."""
        gpus = [g for c in class_order for g in members[c]]
        if by_column:
            return [[gpus[s * dp + d] for s in range(pp)] for d in range(dp)]
        return [gpus[d * pp:(d + 1) * pp] for d in range(dp)]

    def class_order_start(cpu_seconds, wall_end, by_column):
        """A random class order improved by pairwise class swaps (surrogate, first improvement, until cpu_seconds of
        CPU or the wall_end time), returned as a chunked grid."""
        order = list(range(num_classes))
        rng.shuffle(order)
        value = predicted(chunked_grid(order, by_column))
        cpu_end = time.process_time() + cpu_seconds
        improved = True
        while improved:
            improved = False
            for i in range(num_classes):
                if time.process_time() > cpu_end or time.time() > wall_end:
                    return chunked_grid(order, by_column)
                for j in range(i + 1, num_classes):
                    order[i], order[j] = order[j], order[i]
                    v = predicted(chunked_grid(order, by_column))
                    if v < value - 1e-12:
                        value, improved = v, True
                    else:
                        order[i], order[j] = order[j], order[i]
        return chunked_grid(order, by_column)

    def random_move(grid):
        """A copy of grid changed by one random annealing move (replica swap, tail swap or GPU swap)."""
        g = [row[:] for row in grid]
        move = rng.random()
        if dp > 1 and move < 0.2:
            d1, d2 = rng.sample(range(dp), 2)
            g[d1], g[d2] = g[d2], g[d1]
        elif dp > 1 and pp > 1 and move < 0.4:
            d1, d2 = rng.sample(range(dp), 2)
            s0 = rng.randrange(1, pp)
            g[d1], g[d2] = g[d1][:s0] + g[d2][s0:], g[d2][:s0] + g[d1][s0:]
        else:
            (d1, s1), (d2, s2) = rng.sample([(d, s) for d in range(dp) for s in range(pp)], 2)
            g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
        return g

    def refit(theta):
        """Warm-started fit to all measurements; with random starts as well if the warm start fits badly."""
        new_theta, rms = fit([theta], FIT_CPU)
        if rms > REFIT_RMS_RESTART and time_left() > 6:
            alternative, rms_alternative = fit([new_theta], FIT_CPU, REFIT_RANDOM_STARTS, REFIT_LM_STARTS)
            if rms_alternative < rms:
                new_theta = alternative
        return new_theta

    # ---- 3. design: diverse placements measured, first fit ----------------------------------------------------
    for k in range(min(N_DESIGN, budget // 4)):
        kind = k % 4
        if kind == 3:                             # a random permutation
            gpus = list(range(n))
            rng.shuffle(gpus)
            grid = [gpus[d * pp:(d + 1) * pp] for d in range(dp)]
        else:                                     # chunked class order (row / column), kind 2 with random swaps
            order = list(range(num_classes))
            rng.shuffle(order)
            grid = chunked_grid(order, by_column=rng.random() < 0.5)
            if kind == 2:
                for _ in range(rng.randint(1, max(1, n // 4))):
                    grid = random_move(grid)
        measured(grid)
    space = parameter_space()
    initial = {p: space[p][0] for p in PARAMS}
    theta, _ = fit([initial], 2 * FIT_CPU, FIT_RANDOM_STARTS, FIT_LM_STARTS)
    set_model(theta)

    # ---- 4. screening: many short annealing runs from row- and column-chunked starts, all measured; halfway: ------
    # ---- 5. refit with random moves around the best measured result (the first fit may have been poor) ----------
    sa_cpu = SA_CPU
    sa_wall_end = SA_WALL_END
    screened = []                                 # (measured seconds, grid)
    screen_runs = SCREEN_RUNS if num_classes <= MAX_CHUNK_CLASSES else SCREEN_RUNS_RANDOM
    screen_cpu = sa_cpu * SCREEN_SHARE / screen_runs
    screen_wall_end = (time.time() - t_start) + (sa_wall_end - (time.time() - t_start)) * SCREEN_SHARE
    for run in range(screen_runs):
        if run == screen_runs // 2 and screened:
            centre = min(screened, key=lambda c: c[0])[1]
            for _ in range(N_LOCAL_DESIGN):
                measured(random_move(centre))
            theta = refit(theta)
            set_model(theta)
        wall_deadline = time.time() + (screen_wall_end - (time.time() - t_start)) / (screen_runs - run)
        hot = SCREEN_HOT_FACTOR if run % 4 >= 2 else 1.0     # half of the runs start hotter (diversity)
        if num_classes <= MAX_CHUNK_CLASSES:
            start = class_order_start(0.25 * screen_cpu, time.time() + 0.2 * (wall_deadline - time.time()),
                                      by_column=run % 2 == 1)
            grid, _ = anneal(start, screen_cpu, wall_deadline, T_START * hot)
        else:                                     # many classes: chunks mean little, start from greedy chains
            # nearest-neighbour chain over the pipeline hop time (both directions) from a random first GPU,
            # filled into the grid row by row or column by column like the chunks
            def hop(a, b):
                return A * max(1 / rate[a][b], 2 * delay[a][b] / (channels * model["buf"]))
            chain = [rng.randrange(n)]
            unused = set(range(n)) - {chain[0]}
            while unused:
                last = chain[-1]
                nxt = min(unused, key=lambda g: (hop(last, g) + hop(g, last), rng.random()))
                chain.append(nxt)
                unused.remove(nxt)
            if run % 2 == 1:
                start = [[chain[s * dp + d] for s in range(pp)] for d in range(dp)]
            else:
                start = [chain[d * pp:(d + 1) * pp] for d in range(dp)]
            grid, _ = anneal(start, screen_cpu, wall_deadline, T_START_RANDOM)
        c = measured(grid)
        if c is not None:
            screened.append((c, grid))
    screened.sort(key=lambda c: c[0])
    best_cost, best_grid = screened[0] if screened else (measurements[0][1], measurements[0][0])

    # ---- 6. refinement: the best few distinct results again, longer and from a lower temperature ------------------
    finalists = []
    for c, grid in screened:
        if len(finalists) < REFINE_RUNS and all(abs(c - v) > 1e-9 * c for v, _ in finalists):
            finalists.append((c, grid))
    refine_cpu = sa_cpu * (1 - SCREEN_SHARE) / max(1, len(finalists))
    for k, (c, grid) in enumerate(finalists):
        wall_deadline = time.time() + (sa_wall_end - (time.time() - t_start)) / (len(finalists) - k)
        grid, _ = anneal(grid, refine_cpu, wall_deadline, REFINE_T_START)
        c = measured(grid)
        if c is not None and c < best_cost:
            best_grid, best_cost = grid, c
    for grid, c in measurements:                  # any measured placement may be the best so far
        if c < best_cost:
            best_grid, best_cost = [row[:] for row in grid], c

    # ---- 7. local search with cost_fn: swaps ranked by the surrogate, periodic refits --------------------------
    fitted_at = len(measurements)
    improved = True
    while improved and calls < budget and time_left() > 1:
        improved = False
        if len(measurements) - fitted_at >= REFIT_EVERY and time_left() > 4:
            theta = refit(theta)
            set_model(theta)
            fitted_at = len(measurements)
        times = [replica_times(row) for row in best_grid]
        fwd, bwd = [t[0] for t in times], [t[1] for t in times]
        sync = [sync_time([best_grid[d][s] for d in range(dp)], s) for s in range(pp)]
        moves = []                                # (predicted value, slot pair)
        slots = [(d, s) for d in range(dp) for s in range(pp)]
        for x in range(len(slots)):
            if time_left() < 2:
                break
            for y in range(x + 1, len(slots)):
                (d1, s1), (d2, s2) = slots[x], slots[y]
                if cls[best_grid[d1][s1]] == cls[best_grid[d2][s2]]:
                    continue
                g = best_grid
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
                f2, b2, y2 = fwd[:], bwd[:], sync[:]
                f2[d1], b2[d1] = replica_times(g[d1])
                f2[d2], b2[d2] = replica_times(g[d2])
                y2[s1] = sync_time([g[d][s1] for d in range(dp)], s1)
                y2[s2] = sync_time([g[d][s2] for d in range(dp)], s2)
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
                moves.append((iteration_time(f2, b2, y2), (d1, s1, d2, s2)))
        moves.sort(key=lambda m: m[0])
        for value, (d1, s1, d2, s2) in moves:
            if calls >= budget or time_left() < 1:
                break
            if len(measurements) - fitted_at >= REFIT_EVERY and time_left() > 4:
                improved = True                   # refit, then rank the swaps again
                break
            g = [row[:] for row in best_grid]
            g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
            c = measured(g)
            if c is not None and c < best_cost - 1e-9:
                best_grid, best_cost = g, c
                improved = True
                break
    return to_rank_map(best_grid)
# EVOLVE-BLOCK-END
