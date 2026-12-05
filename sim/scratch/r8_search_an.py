"""Round 8: analysis of r8_search.json (local-search optima under v3.1 and the deployment rates).
For each rate: regret of the v3.1 optimum under the deployment variant (reference = best of all found optima under that
rate), and the character of the two optima (T_pipe, T_dp, regions per DP group, regions per pipeline)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r8_dep as D
S = json.load(open(os.path.join(D.HERE, "r8_search.json")))
for lab in [k for k in next(iter(S.values())) if k != "default"]:
    rate = float(lab[3:])
    print(f"== deployment rate {rate} (v3.1 {D.OPT:.2f})")
    for n in (16, 32, 64, 128):
        rows = []
        for tn, r in S.items():
            if not tn.startswith(f"N{n}_"):
                continue
            dep = {k: D.it(v["parts"], rate) for k, v in r.items()}
            ref = min(dep.values())
            a, b = r["default"], r[lab]
            rows.append((100 * (dep["default"] / ref - 1), 100 * (dep[lab] / ref - 1), tuple(a["rm"]) == tuple(b["rm"]),
                         a["parts"][0], b["parts"][0], a["parts"][1], b["parts"][1], a["loc"][0], b["loc"][0],
                         a["parts"][1] < D.OPT * a["parts"][2], 100 * (D.it(b["parts"], D.OPT) / D.it(a["parts"], D.OPT) - 1)))
        x = np.array(rows, float)
        print(f"  N{n:<3d} ({len(x)}): v3.1-optimum regret under deploy mean {x[:,0].mean():.3f}% max {x[:,0].max():.3f}% "
              f"(deploy's own search {x[:,1].mean():.3f}%); same placement {int(x[:,2].sum())}; "
              f"DP hidden at v3.1 optimum {int(x[:,9].sum())}\n"
              f"        T_pipe {x[:,3].mean():.1f} -> {x[:,4].mean():.1f} s, T_dp {x[:,5].mean():.2f} -> {x[:,6].mean():.2f} s, "
              f"regions per DP group {x[:,7].mean():.2f} -> {x[:,8].mean():.2f}; deploy optimum under v3.1 +{x[:,10].mean():.3f}% (max {x[:,10].max():.3f})")
