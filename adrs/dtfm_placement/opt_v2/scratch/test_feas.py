import sys, os, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
import importlib; make_feas = importlib.import_module(os.environ.get("FEAS", "feas_dfs")).make_feas
opt = optima.load()
N = int(sys.argv[1]); seeds = range(int(sys.argv[2]), int(sys.argv[3]))
for sd in seeds:
    nm = f"N{N}_s{sd}"
    if nm not in opt: continue
    topo = T.make_topology(N, sd)
    k, cnt, members, pipe, tdp = E.tables(topo)
    pp, dp = topo["pp"], topo["dp"]
    tw = [tdp[E.stage_class(s, pp)].tolist() for s in range(pp)]
    feas = make_feas(k, cnt, pipe.tolist(), tw, pp, dp)
    C, D, _, _ = cd(topo, opt[nm]["rank_map"])
    t = time.time(); g, nodes = feas(C * (1 + 1e-12), D * (1 + 1e-12), tl=10)
    t1 = time.time() - t
    Dsm = max([v for v in tdp.flatten() if v < D * (1 - 1e-9)] or [0])
    t = time.time(); g2, n2 = feas(C * (1 + 1e-12), Dsm, tl=10); t2 = time.time() - t
    print(f"{nm} k={k} feas@opt: {'OK' if isinstance(g, list) else g} {t1:.2f}s nodes={nodes} | next-smaller-D: {'FEAS?!' if isinstance(g2, list) else g2} {t2:.2f}s nodes={n2}", flush=True)
