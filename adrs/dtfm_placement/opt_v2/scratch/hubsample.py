"""Fraction of transport-check-passing hub rows for which the inner DFS (hub fixed) finds a grid at (C*, D*)."""
import sys, os, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
from lns import make_lns, _solve_sub_for_test
opt = optima.load()
nm = sys.argv[1]; ns = int(sys.argv[2]); tl = float(sys.argv[3])
n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]; R = dp - 1
tw = [tdp[E.stage_class(s, pp)].tolist() for s in range(pp)]
C, D, _, g = cd(topo, opt[nm]["rank_map"]); C *= 1 + 1e-12; D *= 1 + 1e-12
P = [[b for b in range(k) if pipe[a][b] <= C] for a in range(k)]
lns, masks = make_lns(k, cnt, pipe.tolist(), tw, pp, dp); Pm, Nm, Am = masks(C, D)
NF = 1 << k
hubs = []; used = [0] * k; w = []
def check():
    rem = [cnt[r] - used[r] for r in range(k)]
    ms = [Am[s][w[s]] for s in range(pp)]
    for m in range(1, NF):
        need = sum(rem[r] for r in range(k) if m >> r & 1)
        if need and need > R * sum(1 for s in range(pp) if ms[s] & m): return False
    return True
def rec(s):
    if s == pp:
        if check(): hubs.append(tuple(w))
        return
    for h in (range(k) if s == 0 else P[w[-1]]):
        if used[h] < cnt[h]:
            used[h] += 1; w.append(h); rec(s + 1); w.pop(); used[h] -= 1
rec(0)
rnd = random.Random(0); sample = rnd.sample(hubs, min(ns, len(hubs)))
ok = 0; t = time.time()
for H in sample:
    seq = [r for r in range(k) for _ in range(cnt[r])]
    for h in H: seq.remove(h)
    g0 = [list(H)] + [seq[i*pp:(i+1)*pp] for i in range(dp-1)]
    ok += _solve_sub_for_test(k, cnt, pipe.tolist(), tw, pp, dp, g0, list(range(1, dp)), False, Pm, Nm, Am, tl, rnd) is not None
print(nm, "passing hubs", len(hubs), "sampled", len(sample), "feasible found", ok, f"{time.time()-t:.1f}s")
