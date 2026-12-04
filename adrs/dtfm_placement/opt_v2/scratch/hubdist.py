import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import topologies as T, optima
from cd_analysis import cd
opt = optima.load()
for nm in sys.argv[1:]:
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    a = cd(topo, json.load(open(os.path.join(HERE, "rm_prog_c_%s.json" % nm))))[3][0]
    b = cd(topo, opt[nm]["rank_map"])[3][0]
    rb = b[::-1]
    print(nm, "prog hub", a, "opt hub", b, "hamming", sum(x != y for x, y in zip(a, b)), "vs reversed opt", sum(x != y for x, y in zip(a, rb)))
