# Scratch: v2 LOTO error per topology on the 11-03 runs (same procedure as sim/compare_versions.py, v2 variant only).
import json, os, sys
import numpy as np
ROOT = "/home/yeomjy/dist2026/distributed_system_2026_2_team07"
sys.path.insert(0, os.path.join(ROOT, "sim"))
import compare_versions as CV
import fit as FIT
import stepsim as SS
runs = FIT.load()
theta0 = list(json.load(open(os.path.join(ROOT, "adrs/dtfm_placement/output/sim_v1/theta.json"))).values())[:9]
params, eff = CV.VARIANTS["v2"]
SS.RunSpec.params = params
th_all = CV.fit(runs, theta0 + [0.9], eff)
topos = sorted({r["topology"] for r in runs} - {"notc"})
for t in topos:
    th = CV.fit([r for r in runs if r["topology"] != t], th_all, eff)
    for r in runs:
        if r["topology"] == t:
            r["loo"] = SS.predict(th, r["spec"])
old = [r for r in runs if r["topology"] != "notc" and "group" not in r]
print("11-03 runs (incl notc excluded):", len(old), "all runs:", len(runs))
per = {}
for r in old:
    per.setdefault(r["topology"], []).append(abs(r["loo"] / r["measured"] - 1))
for t, e in sorted(per.items()):
    print(t, len(e), round(100 * float(np.mean(e)), 1))
