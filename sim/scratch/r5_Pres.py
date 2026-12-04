"""Round 5: measured per-phase period P_meas = (T_phase(r5_steps) - v3.1 fill) / (M - 1) vs v3.1's P (slowest replica),
grouped by the binding cycle and by the longest one-way delay on the slowest replica's path. Theta = v31_ph fit."""
import os, sys, io, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
from r5_resid import phase_rows
PH = json.load(open(os.path.join(R.ROOT, "sim", "scratch", "r5_phases.json")))
th = [0.0045, 0.0104, 0.0142, 0.0202, 0.0, 0.063, 13.5214, 0.0, 7.513, 0.9036, 0.0, 4.5, 14.0]
rows = []
for dd in R.DATA:
    sp = dd["spec"]
    if sp.delay is None or dd["tag"] not in PH or sp.pp < 4: continue
    pr = phase_rows(sp, th)
    for ph, key in (("F", "Tf"), ("B", "Tb")):
        rr = max((r for r in pr if r["ph"] == ph), key=lambda r: r["T"])
        Pm = (np.mean(PH[dd["tag"]][key]) - rr["fill"]) / (sp.M - 1)
        rows.append((dd["tag"], sp.pp, ph, rr["bind"].rstrip("0123456789_"), max(rr["dl"]), rr["P"], Pm))
import collections
g = collections.defaultdict(list)
for t, S, ph, b, dmax, P, Pm in rows:
    band = "<15" if dmax < 15 else "15-45" if dmax < 45 else ">=45"
    g[(S, b, band)].append(Pm / P - 1)
for k in sorted(g):
    v = np.array(g[k]); print(f"S{k[0]} bind {k[1]:5s} dmax {k[2]:6s} n {len(v):3d}  P_meas/P_v31 - 1: mean {100*v.mean():+6.1f}%  sd {100*v.std():5.1f}")
