"""Sanity: v3.1 prediction vs a slower link (delay +20% or bw -20% on one symmetric pod pair), random placements."""
import os, sys, json, copy
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim")); sys.path.insert(0, os.path.join(ROOT, "adrs", "dtfm_placement"))
import stepsim as SS, topologies as T
th = list(json.load(open(os.path.join(ROOT, "sim", "theta.json"))).values())
rng = np.random.default_rng(0)
viol = viol_sh = tot = 0
for seed in range(3000, 3010):
    for n in (8, 16, 32, 64):
        t = T.make_topology(n, seed)
        for _ in range(10):
            rm = list(rng.permutation(n))
            sp = SS.RunSpec(t["delay_ms"], t["bandwidth_gbps"], rm, pp=t["pp"], dp=t["dp"], layers=t["layers"])
            base = SS.predict(th, sp)
            a, b = rng.choice(n, 2, replace=False)
            for kind in ("d", "b"):
                D = np.array(t["delay_ms"]); B = np.array(t["bandwidth_gbps"])
                if kind == "d": D[a, b] *= 1.2; D[b, a] *= 1.2
                else: B[a, b] *= 0.8; B[b, a] *= 0.8
                sp2 = SS.RunSpec(D, B, rm, pp=t["pp"], dp=t["dp"], layers=t["layers"])
                v = SS.predict(th, sp2); tot += 1
                if v < base - 1e-9:
                    viol += 1
                    # does the change break a shared netem class? (pair (a,b) equal to another entry of row a / b before)
                    row_a = [(t["delay_ms"][a][k], t["bandwidth_gbps"][a][k]) for k in range(n) if k not in (a, b)]
                    row_b = [(t["delay_ms"][b][k], t["bandwidth_gbps"][b][k]) for k in range(n) if k not in (a, b)]
                    viol_sh += (t["delay_ms"][a][b], t["bandwidth_gbps"][a][b]) in row_a or (t["delay_ms"][b][a], t["bandwidth_gbps"][b][a]) in row_b
print(f"{tot} perturbations: prediction decreased in {viol} (of which the link left a shared netem class: {viol_sh})")
