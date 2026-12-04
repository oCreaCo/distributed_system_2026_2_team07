import sys, os, time, random, cProfile, pstats
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
import importlib
make_feas = importlib.import_module(os.environ.get("FEAS", "feas_dfs5")).make_feas
opt = optima.load()
N, sd = int(sys.argv[1]), int(sys.argv[2])
nm = f"N{N}_s{sd}"; topo = T.make_topology(N, sd)
k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
tw = [tdp[E.stage_class(s, pp)].tolist() for s in range(pp)]
feas = make_feas(k, cnt, pipe.tolist(), tw, pp, dp)
C, D, _, _ = cd(topo, opt[nm]["rank_map"])
cProfile.run("print(feas(C*(1+1e-12), D*(1+1e-12), tl=5)[1])", "/tmp/claude-1000/s/381567955826/scratchpad/prof.out")
pstats.Stats("/tmp/claude-1000/s/381567955826/scratchpad/prof.out").sort_stats("tottime").print_stats(8)
