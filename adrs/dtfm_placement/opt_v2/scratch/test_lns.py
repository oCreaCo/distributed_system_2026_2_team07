import sys, os, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
from lns import make_lns
from feas_dfs5 import make_feas
import numpy as np
opt = optima.load()
N = int(sys.argv[1]); tl = float(sys.argv[2])
for sd in map(int, sys.argv[3:]):
    nm = f"N{N}_s{sd}"; topo = T.make_topology(N, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
    tw = [tdp[E.stage_class(s, pp)].tolist() for s in range(pp)]
    C, D, _, _ = cd(topo, opt[nm]["rank_map"])
    C *= 1 + 1e-12; D *= 1 + 1e-12
    feas = make_feas(k, cnt, pipe.tolist(), tw, pp, dp)
    # start: prog_c's grid on this topology (feasible at its own (C, D))
    import json
    rm = json.load(open(os.path.join(HERE, "rm_prog_c_%s.json" % nm)))
    Cp, Dbig, _, g0 = cd(topo, rm)
    if Cp > C * (1 + 1e-9):
        print(nm, "prog C differs", Cp, C); continue
    lns, masks = make_lns(k, cnt, pipe.tolist(), tw, pp, dp)
    rnd = random.Random(0); t = time.time()
    g, it = lns(g0, C, D, tl, rnd, rmax=int(os.environ.get("RMAX", "4")))
    print(nm, "k", k, "start D", round(Dbig, 2), "target", round(D, 2), "found" if g else "NOT", f"{time.time()-t:.2f}s it={it}", flush=True)
    if g:
        Pm, Nm, Am = masks(C, D)
        assert sorted(x for r in g for x in r) == sorted(r for r in range(k) for _ in range(cnt[r]))
        assert all(Pm[g[d][s]] >> g[d][s+1] & 1 for d in range(dp) for s in range(pp-1))
        assert all(Am[s][g[0][s]] >> g[d][s] & 1 for d in range(1, dp) for s in range(pp))
