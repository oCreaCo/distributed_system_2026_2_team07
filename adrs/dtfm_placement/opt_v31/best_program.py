"""GPU placement for DT-FM: assign N = pp x dp GPUs to (pipeline stage, data-parallel replica).

opt_v31 (2026-12-05). Annealing on a model of the calibrated simulator v3.1, with cost_fn as the final judge.

Representation. A placement is a dp x pp grid: grid[d][s] = GPU of stage s in replica d (rank_map[gpu] = d * pp + s).
Two GPUs are interchangeable when swapping them leaves both matrices unchanged (in practice: same region); swaps
inside such a class are never tried.

Surrogate (the structure of the v3.1 step-time model, docs/simulator.md; constants listed below):
    T = G * (max_d F_d + max_d B_d) + overlap(opt0, max_s Y_s, beta)
  F_d / B_d   forward / backward phase of replica d: (M - 1) * P + sum of stage compute + FILL_K * sum of hop delays,
              P = the largest per-micro-batch cycle: a stage's compute, a hop's rate / window limit, and the
              send/receive round trips of the hops around each stage (two regimes: the 8 MiB activation larger
              than the per-peer socket buffer (pp >= 5, one NCCL channel) or not (pp <= 4, two channels)).
  Y_s         gradient sync of stage s: NCCL reduce chain (replica 1 -> 2 -> ... -> dp-1 -> 0), then broadcast chain
              (0 -> 1 -> ... -> dp-1); each = gradient bytes / slowest chain link + sum of chain delays. The order of
              the replicas therefore matters.
  overlap(x, y, k) = max(x, y) + k * min(x, y)   (CPU optimizer step and gradient sync run together).
Swapping two GPUs changes only two replicas and two stages, so a move is evaluated in O(pp + dp).

Algorithm (each step is marked "---- k." in the code):
  1. Classes of interchangeable GPUs. Tiny inputs (n! <= budget) are solved by trying every placement with cost_fn;
     a single class means every placement is equivalent.
  2. Link tables and the surrogate.
  3. Screening: SCREEN_RUNS short annealing runs. Each starts from a "chunked" grid: the classes are put in an
     order (random, then improved by pairwise swaps of classes on the surrogate) and their GPUs are filled into the
     grid row by row (replicas made of few, nearby classes) or, every other run, column by column (stage groups
     made of few classes). Half of the runs start hotter. Annealing outcomes are heavy-tailed (a run can end in a
     basin several to tens of % worse), so many independent short runs are worth more than one long run.
     With more than MAX_CHUNK_CLASSES classes (inputs without region structure) chunks mean little: then
     SCREEN_RUNS_RANDOM longer runs start at T_START_RANDOM from greedy nearest-neighbour chains of GPUs (pipeline
     hop cost), filled row by row or column by column.
  4. Refinement: the REFINE_RUNS best distinct screening results are annealed again, longer and from a lower
     temperature.
     Annealing moves: swap two whole replicas (20 %, only the gradient chains change), swap the tails (stages
     s..pp-1) of two replicas (30 %), rotate a segment of one replica by one position (10 %), swap two GPUs of
     different classes (40 %). Geometric temperature schedule; the objective adds SMOOTH x (mean replica phase time
     + mean stage sync time) to the max-based model so that progress below the bottleneck is rewarded.
  5. cost_fn decides: every screening and refinement result is scored, the best is kept.
  6. Local search with cost_fn from there: GPU swaps in order of the surrogate's prediction, first improvement,
     until no swap improves or the call budget or time runs out. If the surrogate is exact this only confirms a
     local optimum; if the real model differs (e.g. another simulator version) it repairs what the surrogate missed.

Constants. The model constants below are the documented v3.1 values (docs/simulator.md, rounded as printed there);
the program never reads the simulator's files. Search constants were tuned on generated topologies (seeds 7000-7035,
N32 / N64), not on the scoring seeds.

Contract: standard library only; at most `budget` cost_fn calls (cached, never exceeded); search time is CPU-time
budgeted (SA_CPU) but bounded by wall-clock marks (SA_WALL_END, WALL_CAP), so a loaded machine gets less search but
the same deadline: 13-17 s per topology in the official evaluator, at most 21.4 s (N128, or 3-4 copies per core)
against the 30 s limit.
"""
import itertools
import math
import random
import time


# EVOLVE-BLOCK-START
WALL_CAP = 22.0          # s: stop everything by then (limit 30 s)
SA_CPU = 13.0            # s of CPU time for steps 3-4 (the same search whatever the machine load ...)
SCREEN_RUNS = 12         # short annealing runs ...
SCREEN_SHARE = 0.4       # ... sharing this fraction of SA_CPU / SA_WALL_END
SCREEN_HOT_FACTOR = 3.0  # runs 2, 3 of every 4 start at T_START x this
REFINE_RUNS = 3          # best distinct screening results annealed again
REFINE_T_START = 0.002   # their start temperature, relative to their value
SA_WALL_END = 17.0       # ... unless the wall clock passes this mark (s after the start) first
SMOOTH = 1e-3            # weight of the mean terms in the annealing objective
T_START, T_END = 0.01, 5e-5    # annealing temperature, relative to the start value (geometric schedule)
MAX_CHUNK_CLASSES = 16   # with more classes (not region-structured) the screening starts from greedy chains ...
T_START_RANDOM = 0.05    # ... at this start temperature,
SCREEN_RUNS_RANDOM = 6   # ... in fewer, longer runs (few memo hits: moves are slower)
MEMO_LIMIT = 200_000     # entries per memo table of the surrogate (cleared when full)
P_ROTATE = 0.1           # probability of the segment-rotation move

# Model constants (DT-FM GPT-3 XL training as run by the course testbed; see docs/simulator.md, v3.1)
LAYERS = 24
LAYER_PARAMS = 50_358_272
EMB_PARAMS = 63_582_208          # word embedding, first stage only
HEAD_PARAMS = 4_200_450          # classification head, last stage only
ACT_BYTES = 8 * 2 ** 20          # activation (and its gradient) per micro-batch
MICRO_BATCHES, GA_STEPS = 64, 2
F_LAYER, B_LAYER, F_EMB, B_EMB = 0.00409, 0.01107, 0.01243, 0.02111     # s per micro-batch
OPT_PER_GPARAM = 13.49           # s per 1e9 parameters (CPU-offloaded optimizer)
BETA = 0.047                     # non-overlapped fraction of the shorter of optimizer step / gradient sync
TCP_WINDOW = 7.55e6              # bytes: gradient-link bandwidth <= window / RTT
DP_BW_EFF = 0.904                # gradient transfers reach this fraction of the link bandwidth
SOCK_BUF = 4.5 * 2 ** 20         # bytes per NCCL channel (one TCP connection)
NCCL_READ_AHEAD = 2 ** 20        # bytes the NCCL proxy receives before the recv kernel runs
FILL_K = 14.0                    # first micro-batch crosses every hop in TCP slow start


def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    t_start = time.time()
    n = pp * dp
    rng = random.Random(12345)
    if n == 1:
        return [0]

    def time_left():
        return WALL_CAP - (time.time() - t_start)

    # ---- cost_fn with a cache and a hard budget ----------------------------------------------------------------
    calls = 0
    cache = {}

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

    # ---- 2. link tables and the surrogate --------------------------------------------------------------------------
    delay = [[delay_ms[i][j] / 1e3 for j in range(n)] for i in range(n)]                 # s
    rate = [[max(bandwidth_gbps[i][j], 1e-9) * 1e9 / 8 for j in range(n)] for i in range(n)]   # bytes / s
    layers = LAYERS / pp
    params = [layers * LAYER_PARAMS + (EMB_PARAMS if s == 0 else HEAD_PARAMS if s == pp - 1 else 0) for s in range(pp)]
    grad_bytes = [2 * p for p in params]
    opt_time = OPT_PER_GPARAM * max(params) / 1e9
    fwd_compute = [F_LAYER * layers + (F_EMB if s in (0, pp - 1) else 0) for s in range(pp)]
    bwd_compute = [B_LAYER * layers + (B_EMB if s in (0, pp - 1) else 0) for s in range(pp)]
    bwd_compute_flow = bwd_compute[::-1]          # backward runs the stages in reverse order
    A = ACT_BYTES
    buf = (2 if pp <= 4 else 1) * SOCK_BUF        # per-peer socket buffer (NCCL p2p channels x buffer)
    big_message = A > buf
    hop_limit = [[A * max(1 / rate[i][j], 2 * delay[i][j] / buf) for j in range(n)] for i in range(n)]
    shared_queue = {}                             # (prev, mid, next): ACKs of the incoming hop share the netem queue

    def shared(prv, mid, nxt):
        key = (prv, mid, nxt)
        if key not in shared_queue:
            shared_queue[key] = (delay_ms[mid][prv] == delay_ms[mid][nxt]
                                 and bandwidth_gbps[mid][prv] == bandwidth_gbps[mid][nxt])
        return shared_queue[key]

    grad_link = [[None] * n for _ in range(n)]    # (latency s, effective bytes / s) of a gradient transfer
    for i in range(n):
        for j in range(n):
            bw = rate[i][j] * DP_BW_EFF
            if delay[i][j] > 0:
                bw = min(bw, TCP_WINDOW / (2 * delay[i][j]))
            grad_link[i][j] = (delay[i][j], bw)

    def phase_time(order, compute):
        """One replica, one phase; `order` = GPUs in data-flow order, compute[i] = compute of the i-th of them."""
        period = max(compute)
        delay_sum = 0.0
        for h in range(pp - 1):
            a, b = order[h], order[h + 1]
            delay_sum += delay[a][b]
            period = max(period, hop_limit[a][b])
        if pp >= 2 and big_message:               # every send / recv waits for a window round trip
            a, b = order[0], order[1]
            period = max(period, 2 * delay[a][b] + (A - buf) / rate[a][b])
            a, b = order[-2], order[-1]
            period = max(period, 2 * delay[a][b] + max(0.0, A - buf - NCCL_READ_AHEAD) / rate[a][b])
            for i in range(1, pp - 1):
                p, m, x = order[i - 1], order[i], order[i + 1]
                d_out, r_out = delay[m][x], rate[m][x]
                backlog = max(0.0, buf - 2 * d_out * r_out) / r_out if shared(p, m, x) else 0.0
                period = max(period, compute[i] + 2 * delay[p][m] + max(0.0, A - buf - NCCL_READ_AHEAD) / rate[p][m]
                             + 2 * d_out + (A - buf) / r_out + backlog)
        else:                                     # message fits: 2- and 3-micro-batch cycles through the ACKs
            for i in range(1, pp - 1):
                p, m, x = order[i - 1], order[i], order[i + 1]
                d_in, d_out, r_out = delay[p][m], delay[m][x], rate[m][x]
                cycle = max((2 * d_out + compute[i] + max(0.0, 2 * A - buf) / r_out) / 2,
                            (2 * d_in + 2 * d_out + compute[i]
                             + max(0.0, 4 * A - 2 * buf - NCCL_READ_AHEAD) / r_out) / 3)
                if shared(p, m, x):
                    cycle = max(cycle, (2 * d_out + compute[i] + max(0.0, 3 * A - buf - NCCL_READ_AHEAD) / r_out) / 2)
                period = max(period, cycle)
        return (MICRO_BATCHES - 1) * period + sum(compute) + FILL_K * delay_sum

    replica_memo, sync_memo = {}, {}          # keyed by the class sequence (interchangeable GPUs give equal times)

    def replica_times(row):
        key = tuple([cls[g] for g in row])
        if key not in replica_memo:
            if len(replica_memo) > MEMO_LIMIT:
                replica_memo.clear()
            replica_memo[key] = (phase_time(row, fwd_compute), phase_time(row[::-1], bwd_compute_flow))
        return replica_memo[key]

    def sync_time(column, s):
        """Gradient sync of stage s; column[d] = GPU of replica d."""
        if dp == 1:
            return 0.0
        key = (s, tuple([cls[g] for g in column]))
        if key not in sync_memo:
            if len(sync_memo) > MEMO_LIMIT:
                sync_memo.clear()
            sync_memo[key] = chain_time(column, s)
        return sync_memo[key]

    def chain_time(column, s):
        total = 0.0
        for chain in ([(d, (d + 1) % dp) for d in range(1, dp)], [(d, d + 1) for d in range(dp - 1)]):
            slowest, latency = float("inf"), 0.0
            for a, b in chain:
                lat, bw = grad_link[column[a]][column[b]]
                latency += lat
                slowest = min(slowest, bw)
            total += grad_bytes[s] / slowest + latency
        return total

    def iteration_time(fwd, bwd, sync):
        y = max(sync)
        return GA_STEPS * (max(fwd) + max(bwd)) + max(opt_time, y) + BETA * min(opt_time, y)

    def annealing_objective(fwd, bwd, sync):
        mean_terms = GA_STEPS * (sum(fwd) + sum(bwd)) / dp + sum(sync) / pp
        return iteration_time(fwd, bwd, sync) + SMOOTH * mean_terms

    def predicted(grid):
        times = [replica_times(row) for row in grid]
        sync = [sync_time([grid[d][s] for d in range(dp)], s) for s in range(pp)]
        return iteration_time([t[0] for t in times], [t[1] for t in times], sync)

    # ---- annealing on the surrogate (steps 3 and 4) ---------------------------------------------------------------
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

    members = [[g for g in range(n) if cls[g] == c] for c in range(num_classes)]
    # ---- 3. screening: many short annealing runs from row- and column-chunked starts ------------------------------
    screened = []                                 # (surrogate value, grid)
    screen_runs = SCREEN_RUNS if num_classes <= MAX_CHUNK_CLASSES else SCREEN_RUNS_RANDOM
    screen_cpu = SA_CPU * SCREEN_SHARE / screen_runs
    for run in range(screen_runs):
        wall_deadline = time.time() + (SA_WALL_END * SCREEN_SHARE - (time.time() - t_start)) / (screen_runs - run)
        hot = SCREEN_HOT_FACTOR if run % 4 >= 2 else 1.0     # half of the runs start hotter (diversity)
        if num_classes <= MAX_CHUNK_CLASSES:
            start = class_order_start(0.25 * screen_cpu, time.time() + 0.2 * (wall_deadline - time.time()),
                                      by_column=run % 2 == 1)
            screened.append(anneal(start, screen_cpu, wall_deadline, T_START * hot)[::-1])
        else:                                     # many classes: chunks mean little, start from greedy chains
            # nearest-neighbour chain over the pipeline hop cost (both directions) from a random first GPU,
            # filled into the grid row by row or column by column like the chunks
            chain = [rng.randrange(n)]
            unused = set(range(n)) - {chain[0]}
            while unused:
                last = chain[-1]
                nxt = min(unused, key=lambda g: (hop_limit[last][g] + hop_limit[g][last], rng.random()))
                chain.append(nxt)
                unused.remove(nxt)
            if run % 2 == 1:
                start = [[chain[s * dp + d] for s in range(pp)] for d in range(dp)]
            else:
                start = [chain[d * pp:(d + 1) * pp] for d in range(dp)]
            screened.append(anneal(start, screen_cpu, wall_deadline, T_START_RANDOM)[::-1])
    screened.sort(key=lambda c: c[0])
    # ---- 4. refinement: the best few distinct results again, longer and from a lower temperature ------------------
    finalists = []
    for value, grid in screened:
        if len(finalists) < REFINE_RUNS and all(abs(value - v) > 1e-9 * value for v, _ in finalists):
            finalists.append((value, grid))
    candidates = list(screened)
    refine_cpu = SA_CPU * (1 - SCREEN_SHARE) / len(finalists)
    for k, (value, grid) in enumerate(finalists):
        wall_deadline = time.time() + (SA_WALL_END - (time.time() - t_start)) / (len(finalists) - k)
        candidates.append(anneal(grid, refine_cpu, wall_deadline, REFINE_T_START)[::-1])

    # ---- 5. cost_fn decides among the annealing results ---------------------------------------------------------
    candidates.sort(key=lambda c: c[0])
    best_grid, best_cost = None, float("inf")
    for value, grid in candidates:
        c = measured(grid)
        if c is not None and c < best_cost:
            best_grid, best_cost = grid, c
    if best_grid is None:                         # budget already spent
        return to_rank_map(candidates[0][1])

    # ---- 6. local search with cost_fn: swaps ranked by the surrogate's prediction -----------------------------
    improved = True
    while improved and calls < budget and time_left() > 1:
        improved = False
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
            g = [row[:] for row in best_grid]
            g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
            c = measured(g)
            if c is not None and c < best_cost - 1e-9:
                best_grid, best_cost = g, c
                improved = True
                break
    return to_rank_map(best_grid)
# EVOLVE-BLOCK-END
