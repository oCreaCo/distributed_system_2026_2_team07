"""Round 4: unified closed form v3.1 for one pipeline replica and phase (data-flow order), derived from the event model.
Max-plus view: the per-micro-batch period is the largest cycle mean of the event model's constraint graph; the cycles
that matter (identified by sweeps in r4_sweep.py and residual analysis r4_diag*.py / r4_pp4*.py):
  w = c(S) * b  (per-peer socket buffer; c(S) = NCCL p2p channels: 2 if S <= 4 else 1), xw_h = A max(1/B_h, 2 d_h / w)
  always:  max_s c_s, max_h xw_h
  A > w  (message larger than the buffer; 1-token cycles, every kernel blocks for a window-update round trip):
           first stage 2 d_0 + (A - w)/B_0; last 2 d + (A - w - NF)/B; middle stage s (serialized recv -> compute -> send):
           c_s + [2 d_in + (A - w - NF)/B_in] + [2 d_out + (A - w)/B_out] + q_s,
           q_s = max(0, w - 2 d_out B_out)/B_out if the stage's ACKs share the netem class with its outgoing data
  A <= w (message fits; 2- and 3-token cycles through the previous message's ACKs):
           middle s: (2 d_out + c_s + (2A - w)/B_out) / 2
           shared s: (2 d_s + c_s + (3A - w - NF)/B_s) / 2
           middle s: (2 d_in + 2 d_out + c_s + (4A - 2w - NF)/B_out) / 3
  T_phase = (M - 1) P + sum_s c_s + k_f sum_h d_h            (k_f = 14: first micro-batch in TCP slow start)
"""
import numpy as np
MiB = 1 << 20
A = 2048 * 2048 * 2
NF = MiB


def chan(S):
    return 2 if S <= 4 else 1


def period(c, dl, bw, sh, w, parts=False):
    S = len(c)
    xw = A * np.maximum(1 / bw, 2 * dl / w)
    P = max(c.max(), xw.max())
    if S < 2:
        return P
    if A > w:
        P = max(P, 2 * dl[0] + (A - w) / bw[0], 2 * dl[-1] + max(0.0, A - w - NF) / bw[-1])
        for s in range(1, S - 1):
            v = c[s] + 2 * dl[s - 1] + max(0.0, A - w - NF) / bw[s - 1] + 2 * dl[s] + (A - w) / bw[s]
            if sh[s]:
                v += max(0.0, w - 2 * dl[s] * bw[s]) / bw[s]
            P = max(P, v)
    else:
        k2, ksh, k3 = max(0.0, 2 * A - w), max(0.0, 3 * A - w - NF), max(0.0, 4 * A - 2 * w - NF)
        for s in range(1, S - 1):
            v = max((2 * dl[s] + c[s] + k2 / bw[s]) / 2, (2 * dl[s - 1] + 2 * dl[s] + c[s] + k3 / bw[s]) / 3)
            if sh[s]:
                v = max(v, (2 * dl[s] + c[s] + ksh / bw[s]) / 2)
            P = max(P, v)
    return P


def phase_time(c, dl, bw, sh, M, b=4.5 * MiB, k_f=14.0):
    S = len(c)
    if S == 1:
        return M * c[0]
    w = chan(S) * b
    return (M - 1) * period(c, dl, bw, sh, w) + c.sum() + k_f * dl.sum()
