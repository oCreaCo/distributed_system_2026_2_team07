import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
from hubsolver import make_solver
import numpy as np
opt = optima.load(); nm = sys.argv[1]
n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
obj = E.objective_fn(topo)
C, D, _, g = cd(topo, opt[nm]["rank_map"]); print("milp", C, D, obj(C, D), opt[nm])
Cx, Dx = C*(1+1e-12), D*(1+1e-12)
Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
st = {}; r = make_solver(k, cnt, pp, dp, Pm, Am)(30, None, st); print("ours at milp (C,D):", "found" if isinstance(r, list) else r, st)
print("milp grid"); [print(row) for row in g]
# instrument: walk the MILP hub row prefixes
import hubsolver as HS
src = open(HS.__file__).read()
H = g[0]
rem = list(cnt)
for h in H: rem[h] -= 1
print("rem", rem, "cnt", cnt)
# verify grid validity under our masks
bad = [(d, s) for d in range(1, dp) for s in range(pp) if not Am[s][H[s]] >> g[d][s] & 1]
badp = [(d, s) for d in range(dp) for s in range(pp - 1) if not Pm[g[d][s]] >> g[d][s + 1] & 1]
print("violations", bad, badp)
HS.TRACE = list(H)
print(HS.make_solver(k, cnt, pp, dp, Pm, Am)(30, None, {}))
