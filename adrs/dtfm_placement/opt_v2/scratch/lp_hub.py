"""Offline study (scipy): does the LP relaxation of the feasibility MILP at (C*, D*) point to a good hub row?
Hub row = best walk under sum log x[0,s,h] (DP), then the hub-fixed inner DFS (hubsearch.inner) decides."""
import sys, os, time, random, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
from hubsearch import inner
opt = optima.load()

def build(k, cnt, pipe, tdp, pp, dp, C, D):
    nv = dp * pp * k
    idx = lambda d, s, r: (d * pp + s) * k + r
    A = lil_matrix((dp * pp + k + dp * (pp - 1) * k + pp * (dp - 1) * k, nv)); lo, hi = [], []; ri = 0
    for d in range(dp):
        for s in range(pp):
            for r in range(k): A[ri, idx(d, s, r)] = 1
            lo.append(1); hi.append(1); ri += 1
    for r in range(k):
        for d in range(dp):
            for s in range(pp): A[ri, idx(d, s, r)] = 1
        lo.append(cnt[r]); hi.append(cnt[r]); ri += 1
    for d in range(dp):
        for s in range(pp - 1):
            for a in range(k):
                bad = [b for b in range(k) if pipe[a, b] > C]
                if not bad: continue
                A[ri, idx(d, s, a)] = 1
                for b in bad: A[ri, idx(d, s + 1, b)] = 1
                lo.append(0); hi.append(1); ri += 1
    for s in range(pp):
        e = E.stage_class(s, pp)
        for d in range(1, dp):
            for h in range(k):
                bad = [r for r in range(k) if tdp[e, r, h] > D]
                if not bad: continue
                A[ri, idx(0, s, h)] = 1
                for r in bad: A[ri, idx(d, s, r)] = 1
                lo.append(0); hi.append(1); ri += 1
    return A[:ri].tocsr(), lo, hi, nv

for nm in sys.argv[1:]:
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]; R = dp - 1
    C, D, _, g = cd(topo, opt[nm]["rank_map"]); C *= 1 + 1e-12; D *= 1 + 1e-12
    A, lo, hi, nv = build(k, cnt, pipe, tdp, pp, dp, C, D)
    Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
    Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= D) for h in range(k)] for s in range(pp)]
    rng = np.random.default_rng(0); rnd = random.Random(0); t = time.time(); found = None
    for trial in range(10):
        res = milp(rng.normal(size=nv), constraints=LinearConstraint(A, lo, hi), bounds=Bounds(0, 1))
        x = res.x.reshape(dp, pp, k)
        # DP for the best hub walk under sum log x[0,s,h]
        w = np.log(np.maximum(x[0], 1e-6))
        best = [{h: (w[0, h], [h]) for h in range(k)}]
        for s in range(1, pp):
            nb = {}
            for h in range(k):
                c = [(v + w[s, h], p + [h]) for a, (v, p) in best[-1].items() if pipe[a, h] <= C]
                if c: nb[h] = max(c)
            best.append(nb)
        H = max(best[-1].values())[1]
        ok, depth = inner(k, pp, R, Pm, Am, cnt, H, 1.0, rnd)
        if ok:
            found = (trial, H); break
    print(nm, "LP-hub found" if found else "NOT", f"{time.time()-t:.1f}s", found, "opt hub", g[0], flush=True)
