import sys, os, cProfile, pstats
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
from hubsolver import make_solver
opt = optima.load(); nm = sys.argv[1]
n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
C, D, _, g = cd(topo, opt[nm]["rank_map"])
Ds = sorted({float(tdp[e][r][h]) for e in range(3) for r in range(k) for h in range(k) if tdp[e][r][h] < 1e300})
D = max([d for d in Ds if d < D * (1 - 1e-9)])
Cx, Dx = C * (1 + 1e-12), D * (1 + 1e-12)
Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
s = make_solver(k, cnt, pp, dp, Pm, Am)
st = {}
cProfile.run("r = s(60, None, st)", "/tmp/claude-1000/s/381567955826/scratchpad/prof.out")
print(r, st)
pstats.Stats("/tmp/claude-1000/s/381567955826/scratchpad/prof.out").sort_stats("tottime").print_stats(8)
