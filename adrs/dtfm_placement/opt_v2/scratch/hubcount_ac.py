"""How many hub rows (walks in G_C) pass a transportation (Hall) check of the other cells at (C*, D*)?"""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
opt = optima.load()
for nm in sys.argv[1:]:
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]; R = dp - 1
    C, D, _, g = cd(topo, opt[nm]["rank_map"]); C *= 1 + 1e-12; D *= 1 + 1e-12
    P = [[b for b in range(k) if pipe[a][b] <= C] for a in range(k)]
    Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= D) for h in range(k)] for s in range(pp)]
    NF = 1 << k
    t = time.time(); walks = 0; passed = 0; opt_pass = None
    used = [0] * k; w = []
    Pmask = [sum(1 << b for b in P[a]) for a in range(k)]
    def check():
        rem = [cnt[r] - used[r] for r in range(k)]
        masks = [Am[s][w[s]] & sum(1 << r for r in range(k) if rem[r] > 0) for s in range(pp)]
        # arc consistency along the rows: class r stays in column s only if it has an allowed pipeline
        # neighbour in the adjacent columns
        changed = True
        while changed:
            changed = False
            for s in range(pp):
                m = masks[s]
                for r in range(k):
                    if m >> r & 1:
                        if (s > 0 and not Pmask[r] & masks[s - 1]) or (s < pp - 1 and not Pmask[r] & masks[s + 1]):
                            m &= ~(1 << r)
                if m != masks[s]:
                    masks[s] = m; changed = True
            if any(m == 0 for m in masks):
                return False
        for m in range(1, NF):
            need = sum(rem[r] for r in range(k) if m >> r & 1)
            if need == 0: continue
            cap = R * sum(1 for s in range(pp) if masks[s] & m)
            if need > cap: return False
        return True
    def rec(s):
        global walks, passed, opt_pass
        if s == pp:
            walks += 1
            ok = check()
            passed += ok
            if tuple(w) == tuple(g[0]): opt_pass = ok
            return
        for h in (range(k) if s == 0 else P[w[-1]]):
            if used[h] < cnt[h]:
                used[h] += 1; w.append(h); rec(s + 1); w.pop(); used[h] -= 1
    rec(0)
    print(nm, "walks", walks, "pass transport check", passed, "opt hub passes", opt_pass, f"{time.time()-t:.1f}s", flush=True)
