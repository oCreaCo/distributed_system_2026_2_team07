import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, reference as REF, optima
import generalization as G
from cd_analysis import cd
import importlib.util
opt = optima.load()
prog = sys.argv[1]
for nm in sys.argv[2:]:
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    spec = importlib.util.spec_from_file_location("p", prog); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    th = REF.load_theta()
    rm = mod.schedule(topo["delay_ms"], topo["bandwidth_gbps"], topo["pp"], topo["dp"], lambda r: REF.predict(th, topo, r), 2000)
    obj = E.objective_fn(topo)
    a = cd(topo, rm); b = cd(topo, opt[nm]["rank_map"])
    print(nm, "prog sim %.3f C %.5f D %.3f model %.3f" % (REF.predict(th, topo, rm), a[0], a[1], obj(a[0], a[1])))
    print(nm, "opt  sim %.3f C %.5f D %.3f model %.3f" % (opt[nm]["opt"], b[0], b[1], obj(b[0], b[1])))
