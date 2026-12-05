"""For a hard (C, D) check, collect the hub rows of leaves whose exact multiset sum failed/timed out and ask the
MILP (hub row fixed) whether they are feasible."""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
import exact_milp as E, topologies as T
import hubsolver as HS
from scipy.optimize import milp, LinearConstraint, Bounds
nm = sys.argv[1]; Ct, Dt = float(sys.argv[2]), float(sys.argv[3])
n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
Cs = sorted({float(v) for v in pipe.flatten() if np.isfinite(v)}); Ds = sorted({float(v) for v in tdp.flatten() if np.isfinite(v)})
C = min(Cs, key=lambda v: abs(v - Ct)); D = min(Ds, key=lambda v: abs(v - Dt))
Cx, Dx = C * (1 + 1e-12), D * (1 + 1e-12)
Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
leaves = []
src = open(HS.__file__).read()
# monkeypatch: record hubs at failing leaves via TRACE-like hook: wrap exact_leaf through make_solver closure is hard;
# instead re-run the tree and log hub rows by patching time budget per leaf to 1 s and printing.
st = {}
r = HS.make_solver(k, cnt, pp, dp, Pm, Am)(float(sys.argv[4]) if len(sys.argv) > 4 else 5, None, st)
print("C", C, "D", D, "result", r if not isinstance(r, list) else "grid", st)
HS.LEAF_LOG = []
r = HS.make_solver(k, cnt, pp, dp, Pm, Am)(5, None, {})
def milp_hub(H):
    nv = dp * pp * k; idx = lambda d, s, r: (d * pp + s) * k + r
    from scipy.sparse import lil_matrix
    rows = []; A = lil_matrix((dp*pp + k + dp*(pp-1)*k + pp*(dp-1) + pp, nv)); lo = []; hi = []; ri = 0
    for d in range(dp):
        for s in range(pp):
            for a in range(k): A[ri, idx(d, s, a)] = 1
            lo.append(1); hi.append(1); ri += 1
    for a in range(k):
        for d in range(dp):
            for s in range(pp): A[ri, idx(d, s, a)] = 1
        lo.append(cnt[a]); hi.append(cnt[a]); ri += 1
    for d in range(dp):
        for s in range(pp - 1):
            for a in range(k):
                bad = [b for b in range(k) if not Pm[a] >> b & 1]
                if not bad: continue
                A[ri, idx(d, s, a)] = 1
                for b in bad: A[ri, idx(d, s + 1, b)] = 1
                lo.append(0); hi.append(1); ri += 1
    ub = np.ones(nv)
    for s in range(pp):
        for a in range(k):
            if a != H[s]: ub[idx(0, s, a)] = 0
        for d in range(1, dp):
            for a in range(k):
                if not Am[s][H[s]] >> a & 1: ub[idx(d, s, a)] = 0
    A = A[:ri].tocsr()
    res = milp(np.zeros(nv), constraints=LinearConstraint(A, lo, hi), integrality=np.ones(nv), bounds=Bounds(0, ub), options={"time_limit": 30})
    return {0: "FEAS", 2: "INFEAS", 1: "TO"}.get(res.status, res.status)
for H, rem, rr in HS.LEAF_LOG[:12]:
    print(H, rr, milp_hub(H))
