"""Calibrated step-time simulator for DT-FM placements (GPipe + central_ps DP).

Model v3.1 (2026-12-05, current sim/theta.json: 13 entries) replaces v3's pipeline term by a closed form distilled from
an event-level model of the testbed (sim/scratch/r3_net.py: netem queues shared per (delay, bw) class, TCP windows and
slow start, NCCL p2p channels per peer, NCCL kernels of one communicator serialized in launch order). Per replica and
phase the per-micro-batch period P is the largest of a few cycle means of that model (see _pipe_v31) and
  T_phase = (M - 1) P + sum_s c_s + fill_k * sum_h d_h,     T_iter = G (T_fwd + T_bwd) + T_opt   (T_opt as in v3)
with the slowest replica per phase. No pipeline parameter is fitted: sock_buf_mb = 4.5 (socket buffer per NCCL
connection: middle of the 4-5 MiB range where the event model fits the non-PP8 runs best) and fill_k = 14 (first
micro-batch in TCP slow start, regression on event-model fills) are fixed; alpha and hop_lat are unused.
Derivation and checks: sim/v3_log.md round 4.

Model v3 (11-entry theta; per training iteration, S pipeline stages, M micro-batches per gradient-accumulation
step, G accumulation steps; pipeline terms per DP replica d, the slowest replica counts):

  f_s, b_s        = per-micro-batch forward / backward compute of stage s
                    = (f_layer, b_layer) * layers_s + (f_emb, b_emb) on the first and the last stage
  l_h, x_h        = one-way latency and activation transfer time act_bytes / bw_eff of pipeline hop h (stage h -> h+1)
  c_s             = max(x_{s-1}, x_s)                 (transfer time on the stage's upstream / downstream hop)
  H_d             = lam * (sum_h l_h - l_b)           lam = hop_lat * S / 4, b = argmax_h (x_h - lam * l_h) (bottleneck)
  overlap(x, y, k)= max(x, y) + k * min(x, y)        (k = 0: perfect overlap, k = 1: none)
  P_fwd           = max_d [ max_s overlap(f_s, c_s, alpha) + H_d ]      (P_bwd likewise with b_s)
  T_pipe          = G * (M + S - 1) * (P_fwd + P_bwd)
  T_dp            = max_s [reduce + broadcast of stage s's gradients]          (central_ps = NCCL reduce + bcast)
                    each = grad_bytes_s / min bw over the NCCL ring chain + sum of the chain latencies
  T_opt           = overlap(opt_per_gparam * params_max, T_dp, beta)             (CPU-offload optimizer)
  T_iter          = T_pipe + T_opt

The bottleneck hop streams micro-batches back to back, so its own latency is hidden; every other hop adds lam times its
one-way latency to each micro-batch (measured: one more slow hop costs about its latency per micro-batch, worklog
2026-11-15 16:33; analysis in sim/v3_log.md). lam is proportional to the pipeline group size S (about 0.4 at PP4, 0.8
at PP8): fitted, not derived; one candidate cause is that NCCL gives each peer fewer p2p channels (less data in flight)
in a larger communicator. The DP sync follows DT-FM's CentralPSDP
(data_parallel/dist_dp_central_ps.py: NCCL reduce to rank 0, then broadcast), i.e. a chain along the NCCL ring in
DP-rank order, not a star around the hub; identical to the star for DP = 2.
v2 used c_s = lat + x of the slowest adjacent link, no hop term (H_d = 0) and the star DP model: a theta with 10
entries (v1/v2 files) is evaluated with that v2 model.

Free parameters theta = [f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_per_gparam, lat_fixed_ms, tcp_window_mb,
dp_bw_eff, hop_lat] (v3), + [sock_buf_mb, fill_k] (v3.1, fixed constants).
Effective link bandwidth is min(bw, tcp_window / RTT): measured iteration time doubled going from
10 ms to 50 ms one-way delay at 1 Gbit, which the paper's pure delay+size/bw model cannot produce.
alpha / beta in [0,1] are the non-overlapped fractions for PP activation transfer vs compute and
for DP gradient transfer vs optimizer work. dp_bw_eff scales the link bandwidth for the large DP gradient transfers
(NCCL pair bench 2026-11-15: 64 MB transfers reach 50-88% of the tc rate; v2, 2026-11-15, together with the
last-stage parameter count). The paper's communication-only cost model
is kept separately in k8s/run_scheduler.py for comparison.
"""
import itertools
import json
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

PARAM_NAMES = ["f_layer", "b_layer", "f_emb", "b_emb", "alpha", "beta", "opt_per_gparam", "lat_fixed_ms", "tcp_window_mb",
               "dp_bw_eff", "hop_lat", "sock_buf_mb", "fill_k"]
THETA_LO = [0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0.3, 0, 1, 0]
THETA_HI = [1, 1, 1, 1, 1, 3, 100, 5, 1000, 1.0, 3, 16, 40]
NF_BYTES = 1 << 20                 # v3.1: NCCL proxy read-ahead before the recv kernel runs (8 steps x 128 KiB chunks)
LAYER_PARAMS = 50_358_272          # measured: 302,149,632 / 6 layers (hidden 2048)
EMB_PARAMS = 63_582_208            # measured: 365,731,840 - 302,149,632 (stage 0 only: word embedding)
HEAD_PARAMS = 4_200_450            # measured: 306,350,082 - 302,149,632 (last stage: classification head)
ACT_BYTES = 2048 * 2048 * 2        # seq x hidden x fp16 per micro-batch (micro-batch size 1)
LINK_SUM = False                   # v2 only: stage comm = max(upstream, downstream) link time; True (sum) fits worse


class RunSpec:
    def __init__(self, delay_ms, bw_gbps, rank_map, pp=4, dp=2, micro_batches=64, ga_steps=2,
                 layers=6, offload=True, p2p_channels=None):
        n = len(rank_map)
        assert n == pp * dp
        self.pp, self.dp, self.M, self.G, self.layers, self.offload = pp, dp, micro_batches, ga_steps, layers, offload
        # v3.1 only, for what-if predictions (e.g. NCCL_NCHANNELS_PER_NET_PEER runs): NCCL p2p channels per peer.
        # None = the NCCL 2.20.5 rule assumed by v3.1 (2 for pp <= 4, else 1). v2 / v3 ignore it.
        self.p2p_channels = p2p_channels
        self.delay = None if delay_ms is None else np.asarray(delay_ms, float)
        self.bw = None if bw_gbps is None else np.asarray(bw_gbps, float)
        # pod holding (stage, dp_idx)
        self.pod = {}
        for pod, rank in enumerate(rank_map):
            self.pod[(rank % pp, rank // pp)] = pod

    def link(self, a, b, lat_fixed_ms, tcp_window_mb, bw_eff=1.0):
        """(latency_s, effective bandwidth_bytes_per_s) for pod a -> pod b."""
        if self.delay is None:
            lat, bw = lat_fixed_ms / 1e3, 10e9 / 8     # measured no-tc baseline ~10 Gbit/s, 0.06 ms
        else:
            lat, bw = self.delay[a, b] / 1e3 + lat_fixed_ms / 1e3, self.bw[a, b] * 1e9 / 8 * bw_eff
        rtt = 2 * lat
        if rtt > 0:
            bw = min(bw, tcp_window_mb * 1e6 / rtt)
        return lat, bw

    def params(self, s):
        return self.layers * LAYER_PARAMS + (EMB_PARAMS if s == 0 else HEAD_PARAMS if s == self.pp - 1 else 0)


def overlap(compute, comm, k):
    """Time of two activities that can overlap: the longer one, plus a fraction k of the shorter."""
    return max(compute, comm) + k * min(compute, comm)


def predict_breakdown(theta, spec):
    f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_per_gparam, lat_fixed_ms, tcp_window_mb, dp_bw_eff = theta[:10]
    S, M, G = spec.pp, spec.M, spec.G
    fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
    bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
    if len(theta) == 13:
        t_fwd, t_bwd = (G * t for t in _pipe_v31(spec, fs, bs, lat_fixed_ms, theta[11], theta[12]))
    else:
        if len(theta) == 10:
            p_fwd, p_bwd = _pipe_v2(spec, fs, bs, alpha, lat_fixed_ms, tcp_window_mb)
        else:
            p_fwd, p_bwd = _pipe_v3(spec, fs, bs, alpha, lat_fixed_ms, tcp_window_mb, theta[10])
        t_fwd = G * (M + S - 1) * p_fwd
        t_bwd = G * (M + S - 1) * p_bwd
    t_dp = max((_dp_v2 if len(theta) == 10 else _dp_v3)(spec, s, lat_fixed_ms, tcp_window_mb, dp_bw_eff) for s in range(S))
    t_opt0 = opt_per_gparam * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
    # gradient sync overlaps with the (CPU-offloaded) optimizer work; only the excess shows up
    t_opt = overlap(t_opt0, t_dp, beta)
    return {"iter": t_fwd + t_bwd + t_opt,
            "fwd": t_fwd / G, "bwd": t_bwd / G,      # per gradient-accumulation step, as rank 0 logs them
            "opt": t_opt}                            # rank 0's "optimizer step" covers DP sync + optimizer


def _pipe_v3(spec, fs, bs, alpha, lat_fixed_ms, tcp_window_mb, hop_lat):
    """Per-micro-batch forward / backward period (s) of the slowest pipeline replica."""
    S = spec.pp
    lam = hop_lat * S / 4      # per-hop penalty grows with the pipeline group size (hop_lat is the PP4 value)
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


def _pipe_v31(spec, fs, bs, lat_fixed_ms, sock_buf_mb, fill_k):
    """v3.1: forward / backward phase time (s, one gradient-accumulation step) of the slowest pipeline replica.
    Per replica and phase (stages in data-flow order; hop h = stage h -> h+1 with one-way delay d_h, rate B_h; c_s =
    per-micro-batch compute of stage s; A = activation bytes; w = c(S) * sock_buf = socket buffer per NCCL peer with
    c(S) = 2 p2p channels for S <= 4, else 1, or spec.p2p_channels if set; NF = NCCL read-ahead):
      P = max of the cycle means below; T = (M - 1) P + sum_s c_s + fill_k * sum_h d_h.
      always:   c_s;  xw_h = A * max(1 / B_h, 2 d_h / w)                   (compute; rate / window limit of a hop)
      A > w:    first stage 2 d_0 + (A - w) / B_0;  last stage 2 d + (A - w - NF) / B
                middle stage s: c_s + 2 d_in + (A - w - NF) / B_in + 2 d_out + (A - w) / B_out + q_s
      A <= w:   middle stage s: (2 d_out + c_s + (2A - w) / B_out) / 2,
                                (2 d_in + 2 d_out + c_s + (4A - 2w - NF) / B_out) / 3,
                                if shared: (2 d_out + c_s + (3A - w - NF) / B_out) / 2
      shared = the stage's ACKs for its incoming hop leave through the same netem class as its outgoing activations
      (k8s/test.py: one netem qdisc per distinct (delay, bw) pair per pod); q_s = max(0, w - 2 d_out B_out) / B_out.
    All replicas of a phase are evaluated at once (rows)."""
    S, M = spec.pp, spec.M
    if S == 1:
        return M * fs[0], M * bs[0]
    A = float(ACT_BYTES)
    w = (spec.p2p_channels or (2 if S <= 4 else 1)) * sock_buf_mb * (1 << 20)
    pods = np.array([[spec.pod[(s, d)] for s in range(S)] for d in range(spec.dp)])
    out = []
    for comp, order in ((fs, pods), (bs, pods[:, ::-1])):
        c = np.asarray(comp if order is pods else comp[::-1], float)
        a, b = order[:, :-1], order[:, 1:]
        if spec.delay is None:
            dl = np.full(a.shape, lat_fixed_ms / 1e3); bw = np.full(a.shape, 10e9 / 8)
            sh = np.ones((len(order), S - 2), bool)
        else:
            dl = spec.delay[a, b] / 1e3 + lat_fixed_ms / 1e3
            bw = spec.bw[a, b] * 1e9 / 8
            mid, prv, nxt = order[:, 1:-1], order[:, :-2], order[:, 2:]
            sh = (spec.delay[mid, prv] == spec.delay[mid, nxt]) & (spec.bw[mid, prv] == spec.bw[mid, nxt])
        P = np.maximum(c.max(), (A * np.maximum(1 / bw, 2 * dl / w)).max(axis=1))
        if S > 2:
            din, dout, bin_, bout, cm = dl[:, :-1], dl[:, 1:], bw[:, :-1], bw[:, 1:], c[1:-1]
        if A > w:
            P = np.maximum(P, np.maximum(2 * dl[:, 0] + (A - w) / bw[:, 0], 2 * dl[:, -1] + max(0.0, A - w - NF_BYTES) / bw[:, -1]))
            if S > 2:
                q = np.where(sh, np.maximum(0.0, w - 2 * dout * bout) / bout, 0.0)
                mids = cm + 2 * din + max(0.0, A - w - NF_BYTES) / bin_ + 2 * dout + (A - w) / bout + q
                P = np.maximum(P, mids.max(axis=1))
        elif S > 2:
            mids = np.maximum((2 * dout + cm + max(0.0, 2 * A - w) / bout) / 2,
                              (2 * din + 2 * dout + cm + max(0.0, 4 * A - 2 * w - NF_BYTES) / bout) / 3)
            mids = np.where(sh, np.maximum(mids, (2 * dout + cm + max(0.0, 3 * A - w - NF_BYTES) / bout) / 2), mids)
            P = np.maximum(P, mids.max(axis=1))
        out.append(float(((M - 1) * P + c.sum() + fill_k * dl.sum(axis=1)).max()))
    return out[0], out[1]


def _dp_v3(spec, s, lat_fixed_ms, tcp_window_mb, dp_bw_eff):
    """Gradient sync of stage s: DT-FM central_ps = NCCL reduce to DP rank 0, then NCCL broadcast from DP rank 0.
    Both run as a chunk-pipelined chain along the NCCL ring in DP-rank order: reduce 1 -> 2 -> ... -> D-1 -> 0,
    broadcast 0 -> 1 -> ... -> D-1. Each takes grad_bytes / (slowest chain link) + the chain's latencies.
    For DP = 2 this equals v2's 2 * (lat + grad_bytes / bw)."""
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
    """v2: every replica of stage s exchanges grads/params with the replica-0 "server" (star)."""
    grad_bytes = spec.params(s) * 2
    terms = [0.0]
    for d in range(1, spec.dp):
        lat, bw = spec.link(spec.pod[(s, d)], spec.pod[(s, 0)], lat_fixed_ms, tcp_window_mb, dp_bw_eff)
        terms.append(2 * (lat + grad_bytes / bw))
    return max(terms)


def _pipe_v2(spec, fs, bs, alpha, lat_fixed_ms, tcp_window_mb):
    """v2 (2026-11-15): stage comm = lat + x of the slowest adjacent link over all replicas, no hop term."""
    S = spec.pp
    fwd_terms, bwd_terms = [], []
    for s in range(S):
        # Each link: worst over the DP replicas (pipelines run in lockstep per replica).
        c_s = 0.0
        for t in (s - 1, s + 1):
            if 0 <= t < S:
                worst = 0.0
                for d in range(spec.dp):
                    lat, bw = spec.link(spec.pod[(s, d)], spec.pod[(t, d)], lat_fixed_ms, tcp_window_mb)
                    worst = max(worst, lat + ACT_BYTES / bw)
                c_s = c_s + worst if LINK_SUM else max(c_s, worst)
        # per micro-batch: activation transfer overlaps with compute of the neighbouring micro-batch
        fwd_terms.append(overlap(fs[s], c_s, alpha))
        bwd_terms.append(overlap(bs[s], c_s, alpha))
    return max(fwd_terms), max(bwd_terms)


def predict(theta, spec):
    return predict_breakdown(theta, spec)["iter"]


def fit(specs, measured, theta0=None, breakdowns=None):
    """measured: iteration times; breakdowns (optional): per-run dicts with any of fwd/bwd/opt
    (rank-0 phase means) used as extra relative residuals so the parameters are identifiable."""
    theta0 = theta0 or [0.05, 0.08, 0.01, 0.01, 0.3, 1.0, 8.0, 0.1, 6.0, 1.0, 0.5]
    lo, hi = THETA_LO[:len(theta0)], THETA_HI[:len(theta0)]
    breakdowns = breakdowns or [{} for _ in specs]

    def residuals(th):
        out = []
        for s, m, bd in zip(specs, measured, breakdowns):
            pr = predict_breakdown(th, s)
            out.append((pr["iter"] - m) / m)
            for k in ("fwd", "bwd", "opt"):
                if bd.get(k):
                    out.append(0.5 * (pr[k] - bd[k]) / bd[k])
        return out
    res = least_squares(residuals, theta0, bounds=(lo, hi))
    return list(res.x)


def ranking_metrics(pred, meas):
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
    args = run.get("args", [])
    def arg(name, default):  # last occurrence wins, as in argparse (common args come first, run args after)
        idx = [i for i, a in enumerate(args) if a == name]
        return type(default)(args[idx[-1] + 1]) if idx else default
    topo = topologies.get(run.get("topology"))
    if run.get("delay_ms") is not None:
        d, b = run["delay_ms"], run["bandwidth_gbps"]
    elif run.get("topology") == "homo":   # homogeneous sweep: every link delay/bw from the manifest meta
        d = np.full((8, 8), float(run["delay"])).tolist()
        b = np.full((8, 8), float(run["bw"])).tolist()
    elif topo:
        d, b = topo["delay_ms"], topo["bandwidth_gbps"]
    else:
        d = b = None
    batch = arg("--batch-size", 64)
    return RunSpec(d, b, run.get("rank_map") or list(range(8)),
                   pp=arg("--pipeline-group-size", 4), dp=arg("--data-group-size", 2),
                   micro_batches=batch, ga_steps=arg("--gradient-accumulate-step", 2),
                   layers=arg("--num-layers", 6), offload=arg("--use-offload", "true").lower() == "true")


COMPUTE_IDX = [0, 1, 2, 3, 6]      # f_layer, b_layer, f_emb, b_emb, opt_per_gparam
NET_IDX = [4, 5, 7, 8, 9, 10]      # alpha, beta, lat_fixed_ms, tcp_window_mb, dp_bw_eff, hop_lat
NET_IDX_V31 = [5, 7, 8, 9]         # v3.1 (13-entry theta): alpha and hop_lat are unused, sock_buf_mb and fill_k are fixed


def fit_two_stage(specs, measured, breakdowns, is_notc, theta0=None):
    """Stage 1: compute + optimizer parameters on runs without tc (network terms cannot matter there).
    Stage 2: network parameters on all runs with the compute parameters frozen. Avoids the trade-off
    where the joint fit shrinks compute to absorb network error. A 10-entry theta0 fits the v2 model."""
    theta = list(theta0 or [0.0066, 0.0095, 0.004, 0.025, 0.0, 0.13, 13.7, 0.0, 9.6, 0.9, 0.5])
    lo, hi = THETA_LO[:len(theta)], THETA_HI[:len(theta)]

    def residuals(th, idxs):
        out = []
        for s, m, bd in zip(specs, measured, breakdowns):
            if s is None:
                continue
            pr = predict_breakdown(th, s)
            out.append((pr["iter"] - m) / m)
            for k in ("fwd", "bwd", "opt"):
                if bd.get(k):
                    out.append(0.5 * (pr[k] - bd[k]) / bd[k])
        return out

    def sub_fit(idxs, mask):
        sub_specs = [s if keep else None for s, keep in zip(specs, mask)]
        def r(x):
            th = list(theta)
            for i, v in zip(idxs, x):
                th[i] = v
            return [v for s_, m, bd in zip(sub_specs, measured, breakdowns) if s_ is not None
                    for v in _run_residuals(th, s_, m, bd)]
        res = least_squares(r, [theta[i] for i in idxs], bounds=([lo[i] for i in idxs], [hi[i] for i in idxs]), x_scale="jac")
        for i, v in zip(idxs, res.x):
            theta[i] = float(v)

    sub_fit(COMPUTE_IDX, is_notc)
    net = [i for i in NET_IDX if i < len(theta)] if len(theta) < 13 else [i for i in NET_IDX_V31 if i in NET_IDX]
    sub_fit(net, [True] * len(specs))
    return theta


def _run_residuals(th, spec, m, bd):
    pr = predict_breakdown(th, spec)
    out = [(pr["iter"] - m) / m]
    for k in ("fwd", "bwd", "opt"):
        if bd.get(k):
            out.append(0.5 * (pr[k] - bd[k]) / bd[k])
    return out
