import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
opt = optima.load()
for nm in sys.argv[1:]:
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
    C, D, Ds, g = cd(topo, opt[nm]["rank_map"]); C *= 1 + 1e-12; D *= 1 + 1e-12
    print(nm, "cnt", cnt)
    print("pipe<=C:"); [print(" ", a, "".join("x" if pipe[a][b] <= C else "." for b in range(k))) for a in range(k)]
    for e in range(3):
        print("grad<=D class", e, "(row=member, col=hub):"); [print(" ", r, "".join("x" if tdp[e][r][h] <= D else "." for h in range(k))) for r in range(k)]
    print("opt grid:"); [print(" ", row) for row in g]
