"""Round 2: ranking stability at N32/N64 under the 17 LOTO fold thetas of v3 (r2_folds.json), same placement set as r2_rank."""
import json, os, sys
import numpy as np
from scipy.stats import kendalltau
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r2_rank as RR
folds = json.load(open(os.path.join(HERE, "r2_folds.json")))["folds"]
th3 = RR.VAR["v3"][1]
topos = [t for s in ("train", "heldout") for t in RR.T.topology_set(s)[0] if t["n"] >= 32]
taus, same, reg, sc = [], 0, [], []
for t in topos:
    P = RR.placements(t["name"]); keys = sorted(P)
    a = {k: RR.SS.predict(th3, RR.spec_of(t, P[k])) for k in keys}
    for f, th in folds.items():
        b = {k: RR.SS.predict(th, RR.spec_of(t, P[k])) for k in keys}
        taus.append(kendalltau([a[k] for k in keys], [b[k] for k in keys]).statistic)
        k3, kf = min(keys, key=a.get), min(keys, key=b.get)
        same += k3 == kf; reg.append(100 * (b[k3] / b[kf] - 1))
        sc.append(b["paper_ga"] / b["adaevolve/v3"] / (a["paper_ga"] / a["adaevolve/v3"]) - 1)
print(f"fold thetas x topologies = {len(taus)}: tau mean {np.mean(taus):.3f} min {np.min(taus):.3f}; top-1 same {same}/{len(taus)}; "
      f"regret mean {np.mean(reg):.2f}% max {np.max(reg):.2f}%; adaevolve per-topology score shift max |{100*np.max(np.abs(sc)):.2f}|%")
