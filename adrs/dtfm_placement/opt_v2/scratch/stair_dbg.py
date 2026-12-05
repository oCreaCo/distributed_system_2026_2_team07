import sys, os, time, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
import exact_milp as E, topologies as T, optima
from hubsolver import make_solver
from cd_analysis import cd
TL = float(os.environ.get("TL", "5"))
opt = optima.load()
nm = sys.argv[1]
n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
obj = E.objective_fn(topo)
C0, D0, _, _ = cd(topo, opt[nm]["rank_map"]); print("opt C D", C0, D0, obj(C0, D0))
Cs = sorted({float(v) for v in pipe.flatten() if np.isfinite(v)})
Ds = sorted({float(v) for v in tdp.flatten() if np.isfinite(v)}, reverse=True)
best = math.inf; ci = 0
for D in Ds:
    while ci < len(Cs):
        if obj(Cs[ci], D) >= best: break
        Cx, Dx = Cs[ci] * (1 + 1e-12), D * (1 + 1e-12)
        Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
        Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
        st = {}
        g = make_solver(k, cnt, pp, dp, Pm, Am)(TL, None, st)
        print(f"ci={ci} C={Cs[ci]:.4f} D={D:.2f} obj={obj(Cs[ci],D):.2f}", "FOUND" if isinstance(g, list) else g, st, flush=True)
        if isinstance(g, list):
            best = min(best, obj(Cs[ci], D)); break
        ci += 1
    if ci >= len(Cs): break
