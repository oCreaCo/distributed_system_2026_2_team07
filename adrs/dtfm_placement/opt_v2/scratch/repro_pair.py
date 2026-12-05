import sys, os, random, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
import exact_milp as E, topologies as T
from hubsolver import make_solver
n, sd, idx = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
topo = T.make_topology(n, sd)
k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
Cs = sorted({float(v) for v in pipe.flatten() if np.isfinite(v)})
Ds = sorted({float(v) for v in tdp.flatten() if np.isfinite(v)})
rnd = random.Random(sd * 1000 + n)
for i in range(idx + 1):
    C = rnd.choice(Cs); D = rnd.choice(Ds)
Cx, Dx = C * (1 + 1e-12), D * (1 + 1e-12)
Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
print("k", k, "cnt", cnt, "pp dp", pp, dp, "C idx", Cs.index(C), len(Cs), "D idx", Ds.index(D), len(Ds))
print("Pm", [bin(x) for x in Pm]); print("Am", Am)
st = {}; r = make_solver(k, cnt, pp, dp, Pm, Am)(float(os.environ.get("TL", "5")), None, st); print(r if not isinstance(r, list) else "found", st)
