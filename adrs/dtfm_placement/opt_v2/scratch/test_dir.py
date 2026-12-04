import sys, os, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
from feas_dfs5 import make_feas
opt = optima.load()
N = int(sys.argv[1]); per = float(sys.argv[2]); mode = sys.argv[3]
for sd in map(int, sys.argv[4:]):
    nm = f"N{N}_s{sd}"; topo = T.make_topology(N, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
    tw = [tdp[E.stage_class(s, pp)].tolist() for s in range(pp)]
    f_fwd = make_feas(k, cnt, pipe.tolist(), tw, pp, dp)
    f_rev = make_feas(k, cnt, pipe.tolist(), tw[::-1], pp, dp)
    C, D, _, _ = cd(topo, opt[nm]["rank_map"])
    rng = random.Random(1); t = time.time(); tries = 0; ok = False
    while time.time() - t < 20:
        f = f_rev if (mode == "rev" or (mode == "alt" and tries % 2)) else f_fwd
        g, nodes = f(C*(1+1e-12), D*(1+1e-12), tl=per, rng=rng); tries += 1
        if isinstance(g, list): ok = True; break
    print(nm, mode, "k", k, "found" if ok else "NOT found", f"{time.time()-t:.2f}s tries={tries}", flush=True)
