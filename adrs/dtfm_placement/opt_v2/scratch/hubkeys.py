import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
opt = optima.load()
for nm in sys.argv[1:]:
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
    C, D, _, g = cd(topo, opt[nm]["rank_map"]); C *= 1 + 1e-12; D *= 1 + 1e-12
    Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
    Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= D) for h in range(k)] for s in range(pp)]
    walks=[]; used=[0]*k; w=[]
    def rec(s):
        if s==pp: walks.append(tuple(w)); return
        for h in (range(k) if s==0 else [b for b in range(k) if Pm[w[-1]]>>b&1]):
            if used[h]<cnt[h]:
                used[h]+=1; w.append(h); rec(s+1); w.pop(); used[h]-=1
    rec(0)
    ms=set(tuple(Am[s][W[s]] for s in range(pp)) for W in walks)
    keys=set((tuple(Am[s][W[s]] for s in range(pp)), tuple(sorted(W))) for W in walks)
    print(nm, "walks", len(walks), "mask seqs", len(ms), "mask+usage", len(keys), "distinct masks per col", [len(set(Am[s])) for s in range(pp)])
