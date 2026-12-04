"""Scratch audit: (a) per-group pairs / regret v2 vs v3 under LOTO; (b) fit on 11-03 runs only, test on all 11-15 runs."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import cands2 as C2, harness as H
from scipy.stats import spearmanr
import itertools
V3 = C2.make("v3", hop="restv", dp="chain")
def group_stats(runs):
    g = {}
    for r in runs:
        if r["topology"] == "notc": continue
        g.setdefault(r.get("group", r["topology"]), []).append(r)
    out = {}
    for k, rs in sorted(g.items()):
        p = np.array([r["loo"] for r in rs]); m = np.array([r["measured"] for r in rs])
        a = t = 0
        for i, j in itertools.combinations(range(len(rs)), 2):
            if abs(m[i] - m[j]) / min(m[i], m[j]) < 0.01: continue
            t += 1; a += (p[i] < p[j]) == (m[i] < m[j])
        out[k] = (a, t, 100 * (m[int(np.argmin(p))] / m.min() - 1), 100 * np.mean(np.abs(p / m - 1)))
    return out
_, r2 = H.loto(H.V2, verbose=False); _, r3 = H.loto(V3, verbose=False)
g2, g3 = group_stats(r2), group_stats(r3)
print(f"{'group':16s} {'pairs v2':>9s} {'pairs v3':>9s} {'regret v2':>9s} {'v3':>6s} {'MAPE v2':>8s} {'v3':>6s}")
for k in g2:
    print(f"{k:16s} {g2[k][0]:3d}/{g2[k][1]:<5d} {g3[k][0]:3d}/{g3[k][1]:<5d} {g2[k][2]:9.2f} {g3[k][2]:6.2f} {g2[k][3]:8.1f} {g3[k][3]:6.1f}")
# (b) date split
train = [r for r in H.RUNS if "group" not in r]; test = [r for r in H.RUNS if "group" in r]
for name, c, ext in (("v2", H.V2, []), ("v3", V3, [0.5])):
    th = H.fit_two_stage(c, train, H.V1 + [0.9] + ext)
    rs = [dict(r, loo=c["pb"](th, r["spec"])["iter"]) for r in test]
    m = H.metrics(rs)
    print(H.fmt(f"{name} fit 11-03 -> test 11-15", m), " hop_lat" if ext else "", np.round(th[10:], 3) if ext else "")
m, _ = H.loto(V3, start="theta0", verbose=False); print(H.fmt("v3 LOTO start=theta0", m))
for lam in (0.3, 0.7, 1.0):
    m, _ = H.loto(C2.make("v3", hop="restv", dp="chain", lam0=lam, frozen=[10]), verbose=False); print(H.fmt(f"v3 hop_lat={lam} fixed", m))
