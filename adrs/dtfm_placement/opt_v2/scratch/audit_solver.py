"""Adversarial audit: hubsolver verdicts vs exact_milp.feasible on random (C, D) pairs (tuning seeds)."""
import sys, os, random, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from concurrent.futures import ProcessPoolExecutor

def one(args):
    n, sd, npairs = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    import exact_milp as E, topologies as T
    from hubsolver import make_solver
    topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
    Cs = sorted({float(v) for v in pipe.flatten() if np.isfinite(v)})
    Ds = sorted({float(v) for v in tdp.flatten() if np.isfinite(v)})
    rnd = random.Random(sd * 1000 + n)
    out = []
    for _ in range(npairs):
        C = rnd.choice(Cs); D = rnd.choice(Ds)
        Cx, Dx = C * (1 + 1e-12), D * (1 + 1e-12)
        Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
        Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
        t = time.time(); r = make_solver(k, cnt, pp, dp, Pm, Am)(5.0); ts = time.time() - t
        ours = "F" if isinstance(r, list) else ("I" if r is None else "TO")
        if ours == "F":
            g = r
            ok = all(pipe[g[d][s]][g[d][s + 1]] <= Cx for d in range(dp) for s in range(pp - 1)) and \
                all(tdp[E.stage_class(s, pp)][g[d][s]][g[0][s]] <= Dx for d in range(1, dp) for s in range(pp)) and \
                sorted(x for row in g for x in row) == sorted(a for a in range(k) for _ in range(cnt[a]))
            if not ok:
                ours = "BADGRID"
        m = E.feasible(k, cnt, pipe, tdp, pp, dp, C, D, tl=20)
        milp = "TO" if m == "timeout" else ("I" if m is None else "F")
        out.append((ours, milp, round(ts, 2)))
    return f"N{n}_s{sd}", out

if __name__ == "__main__":
    jobs = [(n, s, int(sys.argv[1])) for n in (16, 32, 64, 128) for s in range(7000, 7000 + int(sys.argv[2]))]
    from collections import Counter
    tot = Counter(); bad = []
    with ProcessPoolExecutor(8) as ex:
        for nm, out in ex.map(one, jobs):
            for o, m, ts in out:
                tot[(nm.split("_")[0], o, m)] += 1
                if (o == "I" and m == "F") or o == "BADGRID" or (o == "F" and m == "I"):
                    bad.append((nm, o, m))
            print(nm, out, flush=True)
    print("SUMMARY", sorted(tot.items()))
    print("MISMATCHES", bad)
