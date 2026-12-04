"""Scratch audit of candidate #26 (hop_lat scaled by S/4) vs v3: date split, fixed-start LOTO, per-group."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import cands2 as C2, harness as H
import audit as A   # prints v3 audit first (module-level code)
V3S = C2.make("v3s", hop="restv", dp="chain", sscale=1.0)
_, r3 = H.loto(A.V3, verbose=False); _, r4 = H.loto(V3S, verbose=False)
g3, g4 = A.group_stats(r3), A.group_stats(r4)
print(f"{'group':16s} {'pairs v3':>9s} {'v3s':>9s} {'regret v3':>9s} {'v3s':>6s} {'MAPE v3':>8s} {'v3s':>6s}")
for k in g3:
    print(f"{k:16s} {g3[k][0]:3d}/{g3[k][1]:<5d} {g4[k][0]:3d}/{g4[k][1]:<5d} {g3[k][2]:9.2f} {g4[k][2]:6.2f} {g3[k][3]:8.1f} {g4[k][3]:6.1f}")
train = [r for r in H.RUNS if "group" not in r]; test = [r for r in H.RUNS if "group" in r]
th = H.fit_two_stage(V3S, train, H.V1 + [0.9, 0.5])
print(H.fmt("v3s fit 11-03 -> test 11-15", H.metrics([dict(r, loo=V3S["pb"](th, r["spec"])["iter"]) for r in test])), round(th[10], 3))
m, _ = H.loto(V3S, start="theta0", verbose=False); print(H.fmt("v3s LOTO start=theta0", m))
# leave all PP8 runs out of the fit, predict them
tr = [r for r in H.RUNS if r["spec"].pp != 8]; te = [r for r in H.RUNS if r["spec"].pp == 8 and r["topology"] != "notc"]
for name, c, ext in (("v3", A.V3, [0.5]), ("v3s", V3S, [0.5])):
    th = H.fit_two_stage(c, tr, H.V1 + [0.9] + ext)
    e = [c["pb"](th, r["spec"])["iter"] / r["measured"] - 1 for r in te]
    print(f"{name} fit without any PP8 run -> PP8 MAPE {100*np.mean(np.abs(e)):.1f}% bias {100*np.mean(e):+.1f}% hop_lat {th[10]:.3f}")
