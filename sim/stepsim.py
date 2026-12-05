"""Calibrated step-time simulator for DT-FM placements (GPipe pipeline + central_ps data parallelism).

Predicts the time of one training iteration (seconds) for a placement `rank_map` on a network given by one-way delay
(ms) and bandwidth (Gbit/s) matrices between pods. Full description and validation: docs/simulator.md.

Terms
  S, D      pipeline stages (PP) and data-parallel replicas (DP); rank r runs stage r mod S of replica r div S
  M, G      micro-batches per gradient-accumulation (GA) step, GA steps per iteration
  hop h     stage h -> h+1 inside one replica; d_h its one-way delay, B_h its bandwidth (bytes/s)
  A         activation bytes per micro-batch (ACT_BYTES = 8 MiB; the backward gradient has the same size)
  f_s, b_s  forward / backward compute of stage s per micro-batch
            = (f_layer, b_layer) * layers + (f_emb, b_emb) on the first and the last stage
  phase     the forward (or backward) pass of all M micro-batches of one GA step through the pipeline
  overlap(x, y, k) = max(x, y) + k * min(x, y): two activities that overlap except for a fraction k of the shorter

Model per iteration, all versions:
  T_iter = G * (T_fwd + T_bwd) + T_opt,    T_fwd / T_bwd = phase time of the slowest replica
  T_opt  = overlap(opt_per_gparam * (parameters of the largest stage) / 1e9, T_dp, beta)    CPU-offload optimizer step;
           the DP gradient sync T_dp runs alongside it and only the excess shows

The length of theta selects the model (PARAM_NAMES gives the order):
  15 entries  v3.2 (sim/theta_v32.json)       pipeline: v3.1 + TCP in-flight limit + netem wire bytes; DP: NCCL chain
  13 entries  v3.1 (current sim/theta.json)   pipeline: cycle-mean model (_pipe_v31);            DP: NCCL chain (_dp_v3)
  11 entries  v3   (sim/theta_v3.json)        pipeline: link time + hop-latency term (_pipe_v3); DP: NCCL chain (_dp_v3)
  10 entries  v2   (output/sim_v2/theta.json) pipeline: latency + link time (_pipe_v2);          DP: star (_dp_v2)
  (v1 used other parameter counts per stage and needs the v1 code, docs/simulator.md section 7.)

v3.1 pipeline (derivation: sim/v3_log.md round 4; distilled from the event model sim/scratch/r3_net.py)
  Per replica and phase, with stages in data-flow order (reversed for backward):
    T_phase = (M - 1) * P + sum_s c_s + fill_k * sum_h d_h
  where P is the steady-state period per micro-batch, the largest of the cycle means listed in _pipe_v31, and the last
  term is the first micro-batch crossing every hop in TCP slow start. No pipeline parameter is fitted: sock_buf_mb = 4.5
  (socket buffer per NCCL connection) and fill_k = 14 are fixed constants in theta; alpha and hop_lat are unused.
  v3.2 (round 10, sim/v3_log.md) adds two fixed constants: inflight_mb = 4 (unacked bytes per TCP connection, bounded by
  the send buffer, Linux tcp_wmem max 4 MiB; the sender can hold inflight_mb + the NCCL send FIFO of 1 MiB) and
  wire_eff = 1448 / 1514 (netem's rate counts Ethernet / IP / TCP headers, so payload moves at wire_eff * bw).

v3 pipeline (per replica d; x_h = A / effective bandwidth of hop h, l_h = its latency)
  c_s = max(x_{s-1}, x_s);   H_d = lam * (sum_h l_h - l_b),  lam = hop_lat * S / 4,  b = argmax_h (x_h - lam * l_h)
  P_fwd = max_d [max_s overlap(f_s, c_s, alpha) + H_d]  (P_bwd with b_s);   T_fwd = (M + S - 1) * P_fwd
  The bottleneck hop b streams micro-batches back to back and hides its own latency; every other hop adds lam times
  its latency per micro-batch. lam ~ S is fitted, not derived (v3.1 replaces this term).

v2 pipeline: c_s = l + x of the slowest adjacent link over all replicas, no hop term; T_fwd = (M + S - 1) * P_fwd.

DP sync (_dp_v3, v3 and v3.1): DT-FM's CentralPSDP does an NCCL reduce to DP rank 0 and then a broadcast; NCCL runs
each as a chain along the ring in DP-rank order: grad_bytes / (slowest chain link) + the chain's latencies.
v2 used a star around replica 0 (same result for D = 2).

Link model (DP, v2, v3): latency l = delay + lat_fixed_ms; effective bandwidth = min(bw, tcp_window_mb / RTT) (measured:
iteration time doubled from 10 to 50 ms one-way delay at 1 Gbit/s); DP transfers also scale bw by dp_bw_eff (NCCL
pair bench: 64 MB transfers reach 50-88% of the tc rate). No tc: 10 Gbit/s and lat_fixed_ms only.

Fitting (fit_two_stage, driven by sim/fit.py): compute parameters on runs without tc, then network parameters on all
runs. The paper's communication-only cost model is kept separately in k8s/run_scheduler.py for comparison.
"""
import itertools

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

PARAM_NAMES = ["f_layer", "b_layer", "f_emb", "b_emb", "alpha", "beta", "opt_per_gparam", "lat_fixed_ms", "tcp_window_mb",
               "dp_bw_eff", "hop_lat", "sock_buf_mb", "fill_k", "inflight_mb", "wire_eff"]
THETA_LO = [0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0.3, 0, 1, 0, 0.5, 0.5]
THETA_HI = [1, 1, 1, 1, 1, 3, 100, 5, 1000, 1.0, 3, 16, 40, 16, 1.0]
COMPUTE_IDX = [0, 1, 2, 3, 6]      # f_layer, b_layer, f_emb, b_emb, opt_per_gparam: fitted on runs without tc
NET_IDX = [4, 5, 7, 8, 9, 10]      # alpha, beta, lat_fixed_ms, tcp_window_mb, dp_bw_eff, hop_lat: fitted on all runs
NET_IDX_V31 = [5, 7, 8, 9]         # v3.1 / v3.2: alpha and hop_lat unused; sock_buf_mb, fill_k (, inflight_mb, wire_eff) fixed

NF_BYTES = 1 << 20                 # v3.1: NCCL proxy read-ahead before the recv kernel runs (8 steps x 128 KiB chunks)
LAYER_PARAMS = 50_358_272          # measured: 302,149,632 / 6 layers (hidden 2048)
EMB_PARAMS = 63_582_208            # measured: 365,731,840 - 302,149,632 (stage 0 only: word embedding)
HEAD_PARAMS = 4_200_450            # measured: 306,350,082 - 302,149,632 (last stage: classification head)
ACT_BYTES = 2048 * 2048 * 2        # seq x hidden x fp16 per micro-batch (micro-batch size 1)
LINK_SUM = False                   # v2 only: stage comm = max(upstream, downstream) link time; True (sum) fits worse


class RunSpec:
    """One training configuration. delay_ms / bw_gbps: pod x pod matrices (None = no tc); rank_map[pod] = DT-FM rank.
    p2p_channels: v3.1 only, for what-if predictions (e.g. NCCL_NCHANNELS_PER_NET_PEER runs): NCCL p2p channels per
    peer. None = the NCCL 2.20.5 rule assumed by v3.1 (2 for S <= 4, else 1). v2 / v3 ignore it."""

    def __init__(self, delay_ms, bw_gbps, rank_map, pp=4, dp=2, micro_batches=64, ga_steps=2,
                 layers=6, offload=True, p2p_channels=None):
        assert len(rank_map) == pp * dp
        self.pp, self.dp, self.M, self.G, self.layers, self.offload = pp, dp, micro_batches, ga_steps, layers, offload
        self.p2p_channels = p2p_channels
        self.delay = None if delay_ms is None else np.asarray(delay_ms, float)
        self.bw = None if bw_gbps is None else np.asarray(bw_gbps, float)
        self.pod = {(rank % pp, rank // pp): pod for pod, rank in enumerate(rank_map)}   # (stage, replica) -> pod

    def link(self, a, b, lat_fixed_ms, tcp_window_mb, bw_eff=1.0):
        """(latency s, effective bandwidth bytes/s) for pod a -> pod b (v2 / v3 / DP link model, module docstring)."""
        if self.delay is None:
            lat, bw = lat_fixed_ms / 1e3, 10e9 / 8     # measured no-tc baseline ~10 Gbit/s, 0.06 ms
        else:
            lat, bw = self.delay[a, b] / 1e3 + lat_fixed_ms / 1e3, self.bw[a, b] * 1e9 / 8 * bw_eff
        rtt = 2 * lat
        if rtt > 0:
            bw = min(bw, tcp_window_mb * 1e6 / rtt)
        return lat, bw

    def params(self, s):
        """Parameter count of stage s."""
        return self.layers * LAYER_PARAMS + (EMB_PARAMS if s == 0 else HEAD_PARAMS if s == self.pp - 1 else 0)


def overlap(compute, comm, k):
    """Time of two activities that can overlap: the longer one, plus a fraction k of the shorter."""
    return max(compute, comm) + k * min(compute, comm)


def predict(theta, spec):
    """Iteration time (s); the model is selected by len(theta) (module docstring)."""
    return predict_breakdown(theta, spec)["iter"]


def predict_breakdown(theta, spec):
    """Iteration time and the parts rank 0 logs: fwd / bwd per GA step, opt = DP sync + optimizer step."""
    f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_per_gparam, lat_fixed_ms, tcp_window_mb, dp_bw_eff = theta[:10]
    S, M, G = spec.pp, spec.M, spec.G
    fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
    bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]

    if len(theta) >= 13:                                   # v3.1 / v3.2 (15 entries): phase times directly
        t_fwd, t_bwd = (G * t for t in _pipe_v31(spec, fs, bs, lat_fixed_ms, *theta[11:15]))
    else:                                                  # v2 / v3: period per micro-batch, M + S - 1 slots
        if len(theta) == 10:
            p_fwd, p_bwd = _pipe_v2(spec, fs, bs, alpha, lat_fixed_ms, tcp_window_mb)
        else:
            p_fwd, p_bwd = _pipe_v3(spec, fs, bs, alpha, lat_fixed_ms, tcp_window_mb, theta[10])
        t_fwd = G * (M + S - 1) * p_fwd
        t_bwd = G * (M + S - 1) * p_bwd

    dp_sync = _dp_v2 if len(theta) == 10 else _dp_v3
    t_dp = max(dp_sync(spec, s, lat_fixed_ms, tcp_window_mb, dp_bw_eff) for s in range(S))
    t_opt0 = opt_per_gparam * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
    t_opt = overlap(t_opt0, t_dp, beta)
    return {"iter": t_fwd + t_bwd + t_opt, "fwd": t_fwd / G, "bwd": t_bwd / G, "opt": t_opt}


def _pipe_v31(spec, fs, bs, lat_fixed_ms, sock_buf_mb, fill_k, inflight_mb=None, wire_eff=None):
    """v3.1 (and v3.2 when inflight_mb / wire_eff are given): forward and backward phase time (s, one GA step) of the
    slowest replica.

    Per replica and phase, stages in data-flow order; c_s = compute of stage s; w = c(S) * sock_buf = socket buffer per
    NCCL peer, c(S) = p2p channels per peer (2 for S <= 4, else 1, or spec.p2p_channels); NF = NF_BYTES. P is the
    largest of these cycle means (time around a dependency cycle / micro-batches on it):
      always:   c_s;   A * max(1 / B_h, 2 d_h / w)                  compute; rate or window limit of a hop
      A > w     (message larger than the buffer, PP8: every send / recv waits for a window round trip)
                first stage  2 d_0 + (A - w) / B_0;     last stage  2 d + (A - w - NF) / B   (its incoming hop)
                middle s     c_s + 2 d_in + (A - w - NF) / B_in + 2 d_out + (A - w) / B_out + q_s
      A <= w    (message fits, PP <= 4: 2- and 3-micro-batch cycles through the previous message's ACK)
                middle s     (2 d_out + c_s + (2A - w) / B_out) / 2,   (2 d_in + 2 d_out + c_s + (4A - 2w - NF) / B_out) / 3,
                             and if shared: (2 d_out + c_s + (3A - w - NF) / B_out) / 2
    "shared": the stage's ACKs for its incoming hop leave through the same netem queue as its outgoing activations
    (k8s/test.py: one netem qdisc per distinct (delay, bw) pair per pod); q_s = max(0, w - 2 d_out B_out) / B_out is the
    backlog in that queue. Then T_phase = (M - 1) P + sum_s c_s + fill_k * sum_h d_h. All replicas are computed at once
    (one row each); the result is the maximum over rows.
    v3.2: tc bandwidths B are scaled by wire_eff; the window limit 2 d_h / w and the queue backlog q_s use the in-flight
    bytes wf = c(S) * inflight_mb instead of w; the A > w send-side terms (A - w) / B_0, (A - w) / B_out use the sender's
    capacity sb = c(S) * (inflight_mb MiB + NF_BYTES) (socket send buffer + NCCL send FIFO). All other terms keep w."""
    S, M = spec.pp, spec.M
    if S == 1:
        return M * fs[0], M * bs[0]
    A = float(ACT_BYTES)
    ch = spec.p2p_channels or (2 if S <= 4 else 1)
    w = ch * sock_buf_mb * (1 << 20)
    wf = sb = w                                                           # v3.1: one buffer size for every term
    if inflight_mb is not None:                                           # v3.2
        wf = ch * inflight_mb * (1 << 20)
        sb = ch * (inflight_mb * (1 << 20) + NF_BYTES)
    pods = np.array([[spec.pod[(s, d)] for s in range(S)] for d in range(spec.dp)])   # row = replica, column = stage
    out = []
    for comp, order in ((fs, pods), (bs[::-1], pods[:, ::-1])):          # forward; backward runs the stages reversed
        c = np.asarray(comp, float)
        src, dst = order[:, :-1], order[:, 1:]                            # hop h: column h -> h + 1
        if spec.delay is None:
            d = np.full(src.shape, lat_fixed_ms / 1e3)
            B = np.full(src.shape, 10e9 / 8)
            shared = np.ones((len(order), S - 2), bool)
        else:
            d = spec.delay[src, dst] / 1e3 + lat_fixed_ms / 1e3
            B = spec.bw[src, dst] * 1e9 / 8
            if wire_eff is not None:
                B = B * wire_eff
            mid, prv, nxt = order[:, 1:-1], order[:, :-2], order[:, 2:]
            shared = (spec.delay[mid, prv] == spec.delay[mid, nxt]) & (spec.bw[mid, prv] == spec.bw[mid, nxt])
        P = np.maximum(c.max(), (A * np.maximum(1 / B, 2 * d / wf)).max(axis=1))
        if S > 2:                                                         # middle stages: incoming / outgoing hop
            d_in, d_out, B_in, B_out, c_mid = d[:, :-1], d[:, 1:], B[:, :-1], B[:, 1:], c[1:-1]
        if A > w:
            P = np.maximum(P, np.maximum(2 * d[:, 0] + max(0.0, A - sb) / B[:, 0],
                                         2 * d[:, -1] + max(0.0, A - w - NF_BYTES) / B[:, -1]))
            if S > 2:
                q = np.where(shared, np.maximum(0.0, wf - 2 * d_out * B_out) / B_out, 0.0)
                middle = c_mid + 2 * d_in + max(0.0, A - w - NF_BYTES) / B_in + 2 * d_out + max(0.0, A - sb) / B_out + q
                P = np.maximum(P, middle.max(axis=1))
        elif S > 2:
            middle = np.maximum((2 * d_out + c_mid + max(0.0, 2 * A - w) / B_out) / 2,
                                (2 * d_in + 2 * d_out + c_mid + max(0.0, 4 * A - 2 * w - NF_BYTES) / B_out) / 3)
            middle = np.where(shared, np.maximum(middle, (2 * d_out + c_mid + max(0.0, 3 * A - w - NF_BYTES) / B_out) / 2),
                              middle)
            P = np.maximum(P, middle.max(axis=1))
        out.append(float(((M - 1) * P + c.sum() + fill_k * d.sum(axis=1)).max()))
    return out[0], out[1]


def _pipe_v3(spec, fs, bs, alpha, lat_fixed_ms, tcp_window_mb, hop_lat):
    """v3: forward / backward period per micro-batch (s) of the slowest replica (module docstring)."""
    S = spec.pp
    lam = hop_lat * S / 4      # hop_lat is the PP4 value
    p_fwd = p_bwd = 0.0
    for d in range(spec.dp):
        lats, xs = [], []
        for h in range(S - 1):
            lat, bw = spec.link(spec.pod[(h, d)], spec.pod[(h + 1, d)], lat_fixed_ms, tcp_window_mb)
            lats.append(lat)
            xs.append(ACT_BYTES / bw)
        hop_term = 0.0
        if xs:   # the bottleneck hop hides its own latency; every other hop adds lam * its latency
            b = max(range(S - 1), key=lambda h: xs[h] - lam * lats[h])
            hop_term = lam * (sum(lats) - lats[b])
        for s in range(S):
            c = max(xs[s - 1] if s > 0 else 0.0, xs[s] if s < S - 1 else 0.0)
            p_fwd = max(p_fwd, overlap(fs[s], c, alpha) + hop_term)
            p_bwd = max(p_bwd, overlap(bs[s], c, alpha) + hop_term)
    return p_fwd, p_bwd


def _pipe_v2(spec, fs, bs, alpha, lat_fixed_ms, tcp_window_mb):
    """v2: forward / backward period per micro-batch: stage comm = lat + x of the slowest adjacent link over all
    replicas (pipelines run in lockstep), overlapped with the stage's compute; no hop term."""
    S = spec.pp
    fwd_terms, bwd_terms = [], []
    for s in range(S):
        c_s = 0.0
        for t in (s - 1, s + 1):
            if 0 <= t < S:
                worst = 0.0
                for d in range(spec.dp):
                    lat, bw = spec.link(spec.pod[(s, d)], spec.pod[(t, d)], lat_fixed_ms, tcp_window_mb)
                    worst = max(worst, lat + ACT_BYTES / bw)
                c_s = c_s + worst if LINK_SUM else max(c_s, worst)
        fwd_terms.append(overlap(fs[s], c_s, alpha))
        bwd_terms.append(overlap(bs[s], c_s, alpha))
    return max(fwd_terms), max(bwd_terms)


def _dp_v3(spec, s, lat_fixed_ms, tcp_window_mb, dp_bw_eff):
    """v3 / v3.1 gradient sync of stage s: NCCL reduce to DP rank 0 (chain 1 -> 2 -> ... -> D-1 -> 0), then NCCL
    broadcast from DP rank 0 (chain 0 -> 1 -> ... -> D-1); each takes grad_bytes / (slowest chain link) + the chain's
    latencies. For D = 2 this equals v2's 2 * (lat + grad_bytes / bw)."""
    D = spec.dp
    if D == 1:
        return 0.0
    grad_bytes = spec.params(s) * 2
    t = 0.0
    for chain in ([(d, (d + 1) % D) for d in range(1, D)], [(d, d + 1) for d in range(D - 1)]):
        links = [spec.link(spec.pod[(s, a)], spec.pod[(s, b)], lat_fixed_ms, tcp_window_mb, dp_bw_eff) for a, b in chain]
        t += grad_bytes / min(bw for _, bw in links) + sum(lat for lat, _ in links)
    return t


def _dp_v2(spec, s, lat_fixed_ms, tcp_window_mb, dp_bw_eff):
    """v2 gradient sync of stage s: every replica exchanges grads / params with the replica-0 "server" (star)."""
    grad_bytes = spec.params(s) * 2
    terms = [0.0]
    for d in range(1, spec.dp):
        lat, bw = spec.link(spec.pod[(s, d)], spec.pod[(s, 0)], lat_fixed_ms, tcp_window_mb, dp_bw_eff)
        terms.append(2 * (lat + grad_bytes / bw))
    return max(terms)


def fit_two_stage(specs, measured, breakdowns, is_notc, theta0=None):
    """Least-squares fit of theta; returns the fitted list (same length as theta0, which selects the model).
    Stage 1: COMPUTE_IDX on the runs without tc (network terms cannot matter there). Stage 2: the network entries on all
    runs, compute frozen (avoids the joint fit shrinking compute to absorb network error). Network entries: NET_IDX
    (v2 / v3; compare_versions.py narrows it to fix dp_bw_eff), for v3.1 / v3.2 only those also in NET_IDX_V31.
    Residuals per run: relative error of the iteration time, plus 0.5 x the relative error of each breakdown part
    (fwd / bwd / opt) present in that run's breakdowns dict."""
    theta = list(theta0 or [0.0066, 0.0095, 0.004, 0.025, 0.0, 0.13, 13.7, 0.0, 9.6, 0.9, 0.5])
    lo, hi = THETA_LO[:len(theta)], THETA_HI[:len(theta)]
    if len(theta) >= 13:
        net_idx = [i for i in NET_IDX_V31 if i in NET_IDX]
    else:
        net_idx = [i for i in NET_IDX if i < len(theta)]

    def residuals(th, runs):
        out = []
        for spec, m, bd in runs:
            pr = predict_breakdown(th, spec)
            out.append((pr["iter"] - m) / m)
            for k in ("fwd", "bwd", "opt"):
                if bd.get(k):
                    out.append(0.5 * (pr[k] - bd[k]) / bd[k])
        return out

    def fit_entries(idxs, runs):
        def r(x):
            th = list(theta)
            for i, v in zip(idxs, x):
                th[i] = v
            return residuals(th, runs)
        res = least_squares(r, [theta[i] for i in idxs], bounds=([lo[i] for i in idxs], [hi[i] for i in idxs]), x_scale="jac")
        for i, v in zip(idxs, res.x):
            theta[i] = float(v)

    runs = list(zip(specs, measured, breakdowns))
    fit_entries(COMPUTE_IDX, [run for run, notc in zip(runs, is_notc) if notc])
    fit_entries(net_idx, runs)
    return theta


def ranking_metrics(pred, meas):
    """MAPE, Spearman, pairwise order accuracy and top-1 regret (s) of predictions vs measurements."""
    pred, meas = np.asarray(pred), np.asarray(meas)
    n = len(pred)
    out = {"n": n, "mape": float(np.mean(np.abs(pred - meas) / meas))}
    if n >= 3:
        out["spearman"] = float(spearmanr(pred, meas).correlation)
    agree = tot = 0
    for i, j in itertools.combinations(range(n), 2):
        if meas[i] == meas[j]:
            continue
        tot += 1
        agree += (pred[i] < pred[j]) == (meas[i] < meas[j])
    out["pairwise_acc"] = agree / tot if tot else None
    out["top1_regret_s"] = float(meas[int(np.argmin(pred))] - meas.min())
    return out


def spec_from_summary(run, topologies):
    """RunSpec of a run entry (A100_results/summary.json or a batch config with "args"): network from the run itself,
    the homogeneous sweep's delay / bw, or the named topology of the manifest; parallel config from the DT-FM args."""
    args = run.get("args", [])

    def arg(name, default):  # last occurrence wins, as in argparse (common args come first, run args after)
        idx = [i for i, a in enumerate(args) if a == name]
        return type(default)(args[idx[-1] + 1]) if idx else default
    topo = topologies.get(run.get("topology"))
    if run.get("delay_ms") is not None:
        d, b = run["delay_ms"], run["bandwidth_gbps"]
    elif run.get("topology") == "homo":
        d = np.full((8, 8), float(run["delay"])).tolist()
        b = np.full((8, 8), float(run["bw"])).tolist()
    elif topo:
        d, b = topo["delay_ms"], topo["bandwidth_gbps"]
    else:
        d = b = None
    return RunSpec(d, b, run.get("rank_map") or list(range(8)),
                   pp=arg("--pipeline-group-size", 4), dp=arg("--data-group-size", 2),
                   micro_batches=arg("--batch-size", 64), ga_steps=arg("--gradient-accumulate-step", 2),
                   layers=arg("--num-layers", 6), offload=arg("--use-offload", "true").lower() == "true")
