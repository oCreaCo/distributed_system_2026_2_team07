"""Round 10 closed form candidate (v3.2 = v3.1 + two Linux/netem mechanisms), one replica and phase in data-flow order.
  in-flight limit per connection Wf (tcp_wmem[2] = 4 MiB: sndbuf holds every unacked byte) separate from the buffer
  capacities: sender SB = Wf + NCCL send FIFO (8 x 128 KiB), receiver RB (= v3.1's sock_buf); netem rate counts wire
  bytes (qdisc_pkt_len: + 66 B of Ethernet/IP/TCP headers per 1448 B segment), so B_payload = eff * B.
Terms as r4_v31.period; which capacity enters which term is selected by `mode` (checked against the event model)."""
import numpy as np
MiB = 1 << 20
A = 2048 * 2048 * 2
NF = MiB
EFF = 1448 / 1514


def chan(S):
    return 2 if S <= 4 else 1


def period(c, dl, bw, sh, S, Wf=4.0, SB=5.0, RB=4.5, eff=EFF, mode="split"):
    ch = chan(S)
    bw = bw * eff
    wf, sb, rb = ch * Wf * MiB, ch * SB * MiB, ch * RB * MiB
    if mode == "rb":            # every capacity = RB (v3.1 structure, only xw / q use Wf)
        sb = rb
    xw = A * np.maximum(1 / bw, 2 * dl / wf)
    P = max(c.max(), xw.max())
    w = rb if mode == "rb" else min(sb, rb)
    if A > w:
        P = max(P, 2 * dl[0] + max(0.0, A - sb) / bw[0], 2 * dl[-1] + max(0.0, A - rb - NF) / bw[-1])
        for s in range(1, len(c) - 1):
            v = c[s] + 2 * dl[s - 1] + max(0.0, A - rb - NF) / bw[s - 1] + 2 * dl[s] + max(0.0, A - sb) / bw[s]
            if sh[s]:
                v += max(0.0, wf - 2 * dl[s] * bw[s]) / bw[s]
            P = max(P, v)
    else:
        if mode == "mix":       # A <= w cycles with the receiver capacity only (event-model check, round 10)
            sb = rb
        k2, ksh, k3 = max(0.0, 2 * A - sb), max(0.0, 3 * A - sb - NF), max(0.0, 4 * A - sb - rb - NF)
        for s in range(1, len(c) - 1):
            v = max((2 * dl[s] + c[s] + k2 / bw[s]) / 2, (2 * dl[s - 1] + 2 * dl[s] + c[s] + k3 / bw[s]) / 3)
            if sh[s]:
                v = max(v, (2 * dl[s] + c[s] + ksh / bw[s]) / 2)
            P = max(P, v)
    return P


def phase_time(c, dl, bw, sh, M, k_f=14.0, **kw):
    S = len(c)
    if S == 1:
        return M * c[0]
    return (M - 1) * period(c, dl, bw, sh, S, **kw) + c.sum() + k_f * dl.sum()
