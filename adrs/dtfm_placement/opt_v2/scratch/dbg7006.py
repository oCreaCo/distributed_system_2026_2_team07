import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
import numpy as np
np.set_printoptions(precision=3, linewidth=200)
opt = optima.load()
N, sd = int(sys.argv[1]), int(sys.argv[2])
topo = T.make_topology(N, sd); k, cnt, members, pipe, tdp = E.tables(topo)
C, D, Ds, g = cd(topo, opt[f"N{N}_s{sd}"]["rank_map"])
print("cnt", cnt, "C", C, "D", D); print("pipe\n", pipe); print("tdp mid\n", tdp[0]); print("tdp first\n", tdp[1])
print("pipe<=C\n", (pipe <= C).astype(int)); 
for e in range(3): print("tdp<=D", e, "\n", (tdp[e] <= D).astype(int))
for row in g: print(row)
