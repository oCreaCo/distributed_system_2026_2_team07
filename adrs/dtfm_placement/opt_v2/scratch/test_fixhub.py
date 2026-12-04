"""If the hub row were known (the optimum's), how fast does the column-count DFS find a grid at (C*, D*)?"""
import sys, os, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
from lns import make_lns
opt = optima.load()
for nm in sys.argv[1:]:
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
    tw = [tdp[E.stage_class(s, pp)].tolist() for s in range(pp)]
    C, D, _, g = cd(topo, opt[nm]["rank_map"]); C *= 1 + 1e-12; D *= 1 + 1e-12
    lns, masks = make_lns(k, cnt, pipe.tolist(), tw, pp, dp)
    # reuse the LNS sub-solver: free every non-hub row, keep the hub row fixed
    import lns as L
    Pm, Nm, Am = masks(C, D)
    # get solve_sub via closure trick: rebuild with hub fixed = optimum's hub row and random other rows
    seq = [r for r in range(k) for _ in range(cnt[r])]
    for h in g[0]: seq.remove(h)
    random.Random(0).shuffle(seq)
    g0 = [list(g[0])] + [seq[i*pp:(i+1)*pp] for i in range(dp-1)]
    t = time.time(); found = None; tries = 0
    rnd = random.Random(1)
    while time.time() - t < 10 and found is None:
        tries += 1
        found = L._solve_sub_for_test(k, cnt, pipe.tolist(), tw, pp, dp, g0, list(range(1, dp)), False, Pm, Nm, Am, 1.0, rnd)
    print(nm, "fixed opt hub row:", "found" if found else "NOT", f"{time.time()-t:.2f}s tries={tries}", flush=True)
