"""Where does the optimum's hub row rank under a simple coverage score (beam search over hub walks)?"""
import sys, os, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
opt = optima.load()
for nm in sys.argv[1:]:
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
    C, D, Ds, g = cd(topo, opt[nm]["rank_map"])
    C *= 1 + 1e-12; D *= 1 + 1e-12
    A = [[[r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= D] for h in range(k)] for s in range(pp)]
    sc = [[math.log(1 + sum(cnt[r] for r in A[s][h])) for h in range(k)] for s in range(pp)]
    beam = [((sc[0][h],), (h,)) for h in range(k)]
    for s in range(1, pp):
        nb = []
        for v, w in beam:
            for h in range(k):
                if pipe[w[-1]][h] <= C and w.count(h) < cnt[h]:
                    nb.append(((v[0] + sc[s][h],), w + (h,)))
        nb.sort(reverse=True)
        beam = nb[:2000]
    hub = tuple(g[0])
    rank = [w for _, w in beam].index(hub) if hub in [w for _, w in beam] else None
    print(nm, "opt hub", hub, "rank in beam(2000):", rank, "score", round(sum(sc[s][hub[s]] for s in range(pp)), 2), "top score", round(beam[0][0][0], 2))
