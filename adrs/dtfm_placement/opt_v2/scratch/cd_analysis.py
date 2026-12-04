"""For a program's tuning results, compare (C, D) of its placement with the optimum's. Needs rank maps -> rerun."""
import json, os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.dirname(HERE))
import exact_milp as E, topologies as T, reference as REF, optima
import numpy as np

def cd(topo, rm):
    k, cnt, members, pipe, tdp = E.tables(topo)
    names = sorted(set(topo["regions"]))
    lab = [names.index(r) for r in topo["regions"]]
    pp, dp = topo["pp"], topo["dp"]
    g = [[0]*pp for _ in range(dp)]
    for gpu, r in enumerate(rm):
        g[r//pp][r%pp] = lab[gpu]
    C = max(pipe[g[d][s], g[d][s+1]] for d in range(dp) for s in range(pp-1))
    Ds = [max([tdp[E.stage_class(s,pp), g[d][s], g[0][s]] for d in range(1,dp)] or [0]) for s in range(pp)]
    return C, max(Ds), Ds, g

if __name__ == "__main__":
    import generalization as G
    prog = sys.argv[1]; names = sys.argv[2:]
    opt = optima.load()
    for nm in names:
        n = int(nm[1:].split("_")[0]); s = int(nm.split("_s")[1])
        topo = T.make_topology(n, s)
        # capture program rank map
        import importlib.util
        spec = importlib.util.spec_from_file_location("p", prog); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        th = REF.load_theta()
        rm = mod.schedule(topo["delay_ms"], topo["bandwidth_gbps"], topo["pp"], topo["dp"], lambda r: REF.predict(th, topo, r), 2000)
        a = cd(topo, rm); b = cd(topo, opt[nm]["rank_map"])
        print(nm, "prog T=%.2f C=%.4f D=%.2f" % (REF.predict(th, topo, rm), a[0], a[1]), "Ds", [round(x,1) for x in a[2]])
        print(" "*len(nm), "opt  T=%.2f C=%.4f D=%.2f" % (opt[nm]["opt"], b[0], b[1]), "Ds", [round(x,1) for x in b[2]])
