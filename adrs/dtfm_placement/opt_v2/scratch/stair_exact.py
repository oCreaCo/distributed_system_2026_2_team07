"""Pure-Python exact staircase (hubsolver) with the true tables vs the MILP optima (tuning set)."""
import sys, os, time, json, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from concurrent.futures import ProcessPoolExecutor
TL = float(os.environ.get("TL", "10"))

def one(nm):
    import numpy as np
    import exact_milp as E, topologies as T, reference as REF
    from hubsolver import make_solver
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
    obj = E.objective_fn(topo)
    Cs = sorted({float(v) for v in pipe.flatten() if np.isfinite(v)})
    Ds = sorted({float(v) for v in tdp.flatten() if np.isfinite(v)}, reverse=True)
    t0 = time.time(); best = (math.inf, None); ci = 0; tos = 0; checks = 0; tmax = 0
    for D in Ds:
        while ci < len(Cs):
            if obj(Cs[ci], D) >= best[0]:
                break
            Cx, Dx = Cs[ci] * (1 + 1e-12), D * (1 + 1e-12)
            Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
            Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
            t1 = time.time()
            g = make_solver(k, cnt, pp, dp, Pm, Am)(TL)
            tmax = max(tmax, time.time() - t1); checks += 1
            if g == "TO":
                tos += 1; g = None
            if g is not None:
                v = obj(Cs[ci], D)
                if v < best[0]:
                    best = (v, g)
                break
            ci += 1
        if ci >= len(Cs):
            break
    g = best[1]
    pools = [list(m) for m in members]; rm = [0] * topo["n"]
    for d in range(dp):
        for s in range(pp):
            rm[pools[g[d][s]].pop()] = d * pp + s
    sim = REF.predict(REF.load_theta(), topo, rm)
    return nm, dict(sim=sim, tos=tos, checks=checks, t=round(time.time() - t0, 1), tmax=round(tmax, 2))

if __name__ == "__main__":
    import optima
    opt = optima.load()
    names = [a for a in sys.argv[1:]]
    out = {}
    with ProcessPoolExecutor(8) as ex:
        for nm, r in ex.map(one, names):
            o = opt.get(nm)
            ratio = r["sim"] / o["opt"] if o else float("nan")
            out[nm] = r
            print(nm, f"ratio {ratio:.5f}", "milpTO", o and o["timeouts"], r, flush=True)
