import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
import numpy as np
np.set_printoptions(precision=2, linewidth=200, suppress=True)
opt = optima.load(); nm = sys.argv[1]
n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
k, cnt, members, pipe, tdp = E.tables(topo)
print("cnt", cnt); print("pipe*1000\n", pipe*1000); print("tdp mid\n", tdp[0])
for lab, rm in (("prog", json.load(open(os.path.join(HERE, "rm_prog_c_%s.json" % nm)))), ("opt", opt[nm]["rank_map"])):
    C, D, Ds, g = cd(topo, rm); print(lab, "C", round(C*1000,1), "D", round(D,2), [round(x,1) for x in Ds])
    for r in g: print("   ", r)
