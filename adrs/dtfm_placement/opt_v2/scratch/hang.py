import sys, os, faulthandler, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE))
import generalization, topologies as T, reference as REF
faulthandler.dump_traceback_later(float(sys.argv[3]), exit=True)
nm = sys.argv[2]; n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
spec = importlib.util.spec_from_file_location("p", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
th = REF.load_theta()
rm = mod.schedule(topo["delay_ms"], topo["bandwidth_gbps"], topo["pp"], topo["dp"], lambda r: REF.predict(th, topo, r), 2000)
print("ok", REF.predict(th, topo, rm))
