import sys, os, time, importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import topologies as T, reference as REF, optima
T.PARALLELISM.setdefault(128, (8, 16))
opt = optima.load(); th = REF.load_theta()
prog = sys.argv[1]
spec = importlib.util.spec_from_file_location("p", prog); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for nm in sys.argv[2:]:
    n = int(nm[1:].split("_")[0]); s = int(nm.split("_s")[1]); topo = T.make_topology(n, s)
    calls = [0]
    def cf(r):
        calls[0] += 1; assert calls[0] <= 2000
        return REF.predict(th, topo, r)
    t = time.time(); rm = mod.schedule(topo["delay_ms"], topo["bandwidth_gbps"], topo["pp"], topo["dp"], cf, 2000)
    import json; json.dump(rm, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rm_%s_%s.json" % (os.path.basename(prog)[:-3], nm)), "w"))
    print(nm, "ratio %.4f" % (REF.predict(th, topo, rm) / opt[nm]["opt"]), "time %.1f" % (time.time() - t), "calls", calls[0], getattr(mod, "DEBUG", ""), flush=True)
