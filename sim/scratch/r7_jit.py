import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import numpy as np, io, contextlib
import r7_ev_sens as E
def run(a):
    jit, seed = a
    kw = dict(E.KW); kw.update(jit=jit, seed=seed)
    return a, E.rows(kw)
if __name__ == "__main__":
    jobs = [(j, s) for j in (0.1, 0.3, 0.6) for s in range(3)]
    with Pool(3) as p:
        res = p.map(run, jobs)
    for j in (0.1, 0.3, 0.6):
        rs = [r for (jj, s), r in res if jj == j]
        avg = []
        for k in range(len(rs[0])):
            x = dict(rs[0][k]); x["Pev"] = np.mean([r[k]["Pev"] for r in rs]); x["Tev"] = np.mean([r[k]["Tev"] for r in rs]); avg.append(x)
        E.report(avg, f"jit {j} (mean of 3 seeds)")
