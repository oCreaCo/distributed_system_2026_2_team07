"""Round 7: for each PP8 tc phase, v3.1's period split into the best non-compute bound (hop xw, first / last stage
cycles) and the compute-including middle cycle, with measured period."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r4_v31 as V31
import r7_ev_sens as E
A, NF = V31.A, V31.NF; MiB = 1 << 20
TH = E.TH


def parts(c, dl, bw, sh, w):
    S = len(c)
    xw = A * np.maximum(1 / bw, 2 * dl / w)
    nc = max(xw.max(), 2 * dl[0] + (A - w) / bw[0], 2 * dl[-1] + max(0.0, A - w - NF) / bw[-1])
    mids = []
    for s in range(1, S - 1):
        v = c[s] + 2 * dl[s - 1] + max(0.0, A - w - NF) / bw[s - 1] + 2 * dl[s] + (A - w) / bw[s]
        if sh[s]:
            v += max(0.0, w - 2 * dl[s] * bw[s]) / bw[s]
        mids.append(v)
    return nc, max(mids), int(np.argmax(mids)) + 1, xw.max()


out = []
for r in E.FIT.load("phase"):
    sp = r["spec"]
    if sp.pp != 8 or sp.delay is None:
        continue
    S, L = 8, sp.layers
    fs = np.array([TH["f_layer"] * L + (TH["f_emb"] if s in (0, S - 1) else 0) for s in range(S)])
    bs = np.array([TH["b_layer"] * L + (TH["b_emb"] if s in (0, S - 1) else 0) for s in range(S)])
    pods = [sp.pod[(s, 0)] for s in range(S)]
    for ph, pp, c, T in (("F", pods, fs, r["breakdown"]["fwd"]), ("B", pods[::-1], bs[::-1], r["breakdown"]["bwd"])):
        dl = np.array([sp.delay[pp[h], pp[h + 1]] / 1e3 for h in range(S - 1)])
        bw = np.array([sp.bw[pp[h], pp[h + 1]] * 1e9 / 8 for h in range(S - 1)])
        sh = np.zeros(S, bool)
        for s in range(1, S - 1):
            sh[s] = sp.delay[pp[s], pp[s - 1]] == sp.delay[pp[s], pp[s + 1]] and sp.bw[pp[s], pp[s - 1]] == sp.bw[pp[s], pp[s + 1]]
        Pm = (T - c.sum() - TH["fill_k"] * dl.sum()) / (sp.M - 1)
        nc, mid, sm, xw = parts(c, dl, bw, sh, 4.5 * MiB)
        out.append((r["tag"], ph, Pm, nc, mid, sm, xw))
        print(f"{r['tag']:20s} {ph} meas {1e3*Pm:6.1f} | noncomp {1e3*nc:6.1f} (xw {1e3*xw:6.1f}) | mid cycle {1e3*mid:6.1f} at s{sm} "
              f"(c {1e3*c[sm]:4.1f}) | meas-noncomp {1e3*(Pm-nc):+6.1f}  mid-meas {1e3*(mid-Pm):+6.1f}")
