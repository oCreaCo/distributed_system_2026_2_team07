"""Round 4 closed form ("local serialized-stage" model) derived from the event model's steady state.

Per pipeline replica and phase (data-flow order, hops h = 0..S-2, stage compute c_s):
  w      = c(S) * b                c(S) = NCCL p2p channels per peer (2 if S <= 4 else 1), b = socket buffer per connection
  g_s(h) = 2 d_h + max(0, A - w) / B_h            send kernel: ends when A - w bytes are acked (window-update round trip)
  g_r(h) = 2 d_h + max(0, A - w - NF) / B_h       recv kernel: rest of the message after the receive window opens
  q_s    = max(0, w - 2 d_out B_out) / B_out  if stage s's outgoing data and its ACKs/window updates of the incoming hop
           share one netem class (same (delay, bw)), else 0           (standing queue in front of the ACKs)
  stage cycle  (NCCL kernels of one communicator serialized: recv(i+1) after send(i); send(i) after compute(i)):
     first stage: max(c_0, g_s(0));  last: max(c_{S-1}, g_r(S-2));  middle: c_s + g_r(in) + g_s(out) + q_s
  P = max(stage cycles, A / B_h)
  T_phase = (M - 1) P + sum_s c_s + k_f * sum_h d_h       (fill: first micro-batch + TCP slow start)
"""
import numpy as np
MiB = 1 << 20
A = 2048 * 2048 * 2
NF = MiB


def chan(S):
    return 2 if S <= 4 else 1


def phase_time(c, dl, bw, sh, M, b=4.5 * MiB, k_f=13.0, nf=NF, sh_on=True, wire=True, ret_parts=False):
    S = len(c)
    if S == 1:
        return M * c[0]
    w = chan(S) * b
    gs = 2 * dl + max(0.0, A - w) / bw
    gr = 2 * dl + max(0.0, A - w - nf) / bw
    cyc = np.empty(S)
    cyc[0] = max(c[0], gs[0])
    cyc[-1] = max(c[-1], gr[-1])
    if S > 2:
        q = np.where(sh[1:-1], np.maximum(0.0, w - 2 * dl[1:] * bw[1:]) / bw[1:], 0.0) if sh_on else 0.0
        cyc[1:-1] = c[1:-1] + gr[:-1] + gs[1:] + q
    P = cyc.max()
    if wire:
        P = max(P, (A / bw).max())
    T = (M - 1) * P + c.sum() + k_f * dl.sum()
    return (T, P, cyc) if ret_parts else T


def replica_inputs(spec, d, delay_s, bw_Bps, ph, cf, cb):
    S = spec.pp
    pods = [spec.pod[(s, d)] for s in range(S)]
    if ph == "B":
        pods = pods[::-1]; c = np.array(cb[::-1])
    else:
        c = np.array(cf)
    dl = np.array([delay_s[pods[h], pods[h + 1]] for h in range(S - 1)])
    bw = np.array([bw_Bps[pods[h], pods[h + 1]] for h in range(S - 1)])
    sh = np.array([delay_s[pods[s], pods[s - 1]] == delay_s[pods[s], pods[s + 1]] and bw_Bps[pods[s], pods[s - 1]] == bw_Bps[pods[s], pods[s + 1]]
                   for s in range(1, S - 1)] if S > 2 else [], bool)
    sh = np.concatenate([[False], sh, [False]]) if S > 2 else np.zeros(S, bool)
    return c, dl, bw, sh
