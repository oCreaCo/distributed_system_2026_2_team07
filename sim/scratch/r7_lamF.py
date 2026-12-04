"""Round 7: forward phase of pipeline replica 0 only (clean target for DP > 1), v3.1 closed form with the cycle compute
scaled by lambda (fill unscaled). Per PP group: MAPE / bias, and the model's own d(period)/d(compute) share."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r4_v31 as V31
import r7_lam as L
MiB = 1 << 20
TH = L.TH


def rep0(sp, lam, ph="F"):
    S = sp.pp
    c = np.array([TH["f_layer"] * sp.layers + (TH["f_emb"] if s in (0, S - 1) else 0) for s in range(S)])
    pods = [sp.pod[(s, 0)] for s in range(S)]
    dl = np.array([sp.delay[pods[h], pods[h + 1]] / 1e3 for h in range(S - 1)])
    bw = np.array([sp.bw[pods[h], pods[h + 1]] * 1e9 / 8 for h in range(S - 1)])
    sh = np.zeros(S, bool)
    for s in range(1, S - 1):
        sh[s] = sp.delay[pods[s], pods[s - 1]] == sp.delay[pods[s], pods[s + 1]] and sp.bw[pods[s], pods[s - 1]] == sp.bw[pods[s], pods[s + 1]]
    w = V31.chan(S) * 4.5 * MiB
    P = V31.period(lam * c, dl, bw, sh, w)
    return (sp.M - 1) * P + c.sum() + 14 * dl.sum(), P


for pp, rs in sorted(L.groups.items()):
    out = []
    for lam in (0.0, 0.5, 0.75, 1.0, 1.25):
        e = np.array([rep0(r["spec"], lam)[0] / r["breakdown"]["fwd"] - 1 for r in rs])
        out.append(f"lam {lam}: {100*np.mean(abs(e)):4.1f}/{100*np.mean(e):+5.1f}")
    sens = np.mean([(rep0(r["spec"], 1.01)[1] - rep0(r["spec"], 0.99)[1]) / (0.02 * TH["f_layer"] * r["spec"].layers) for r in rs])
    print(f"PP{pp} F only n={len(rs)}: " + " | ".join(out) + f" | model dP/dc_mid mean {sens:.2f}")
