"""Scratch: offline strong reference under simulator v3.1 (unlimited cost, direct model, multi-start SA).

  python ref_sa.py <n> <seed_lo> <seed_hi> <seconds_per_topology> [workers] [restarts]

Moves: swap two slots of different regions (incremental: 2 replicas + 2 DP stages), swap two replicas (DP order only).
Objective for SA: true time + 1e-3 * (mean replica phase sums + mean DP) to break plateaus of the max; the stored value
is the true time (re-checked with stepsim.predict). Results merged (min) into output/opt_v31/ref/ref_N<n>.json.
"""
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F  # noqa: E402

VARIANT = {"ptail": 0.3}
OUT = os.path.join(F.DT, "output", "opt_v31", "ref")


def sa_run(m, regions, rng, seconds, init=None):
    S, D, n = m.S, m.D, m.n
    if init is None:
        pods = list(range(n))
        rng.shuffle(pods)
        grid = [pods[d * S:(d + 1) * S] for d in range(D)]
    else:
        grid = [row[:] for row in init]
    fw, bw = [0.0] * D, [0.0] * D
    for d in range(D):
        fw[d], bw[d] = m.replica(grid[d])
    dps = [m.dp([grid[d][s] for d in range(D)], s) for s in range(S)]
    eps = 1e-3

    def obj(fw, bw, dps):
        return m.combine(fw, bw, dps) + eps * ((sum(fw) + sum(bw)) * F.G / D + sum(dps) / S)

    cur = obj(fw, bw, dps)
    best_true = m.combine(fw, bw, dps)
    best_grid = [r[:] for r in grid]
    t_end = time.time() + seconds
    T0, T1 = 3.0, 0.003
    it = 0
    t_start = time.time()
    while True:
        it += 1
        if it % 512 == 0:
            now = time.time()
            if now > t_end:
                break
            frac = (now - t_start) / seconds
            T = T0 * (T1 / T0) ** frac
        elif it < 512:
            T = T0
        r = rng.random()
        if D > 1 and r < 0.1:
            d1, d2 = rng.sample(range(D), 2)
            grid[d1], grid[d2] = grid[d2], grid[d1]
            fw[d1], fw[d2] = fw[d2], fw[d1]
            bw[d1], bw[d2] = bw[d2], bw[d1]
            nd = [m.dp([grid[d][s] for d in range(D)], s) for s in range(S)]
            new = obj(fw, bw, nd)
            if new <= cur or rng.random() < math.exp((cur - new) / T):
                cur, dps = new, nd
            else:
                grid[d1], grid[d2] = grid[d2], grid[d1]
                fw[d1], fw[d2] = fw[d2], fw[d1]
                bw[d1], bw[d2] = bw[d2], bw[d1]
                continue
        else:
            d1, s1 = rng.randrange(D), rng.randrange(S)
            d2, s2 = rng.randrange(D), rng.randrange(S)
            a, b = grid[d1][s1], grid[d2][s2]
            if regions[a] == regions[b]:
                continue
            grid[d1][s1], grid[d2][s2] = b, a
            ofw = (fw[d1], fw[d2]); obw = (bw[d1], bw[d2]); ods = (dps[s1], dps[s2])
            fw[d1], bw[d1] = m.replica(grid[d1])
            if d2 != d1:
                fw[d2], bw[d2] = m.replica(grid[d2])
            dps[s1] = m.dp([grid[d][s1] for d in range(D)], s1)
            if s2 != s1:
                dps[s2] = m.dp([grid[d][s2] for d in range(D)], s2)
            new = obj(fw, bw, dps)
            if new <= cur or rng.random() < math.exp((cur - new) / T):
                cur = new
            else:
                grid[d1][s1], grid[d2][s2] = a, b
                fw[d1], fw[d2] = ofw; bw[d1], bw[d2] = obw
                dps[s1], dps[s2] = ods
                continue
        tv = m.combine(fw, bw, dps)
        if tv < best_true - 1e-12:
            best_true, best_grid = tv, [r[:] for r in grid]
    return best_true, best_grid, it


def run_topo(args):
    n, seed, seconds, restarts = args
    import topologies as T
    topo = T.make_topology(n, seed)
    m = F.Model(topo)
    regions = topo["regions"]
    rng = random.Random(seed * 7919 + n)
    best = (float("inf"), None)
    vals = []
    per = seconds / restarts
    import sa_var, sa_prog
    for r in range(restarts):
        if r % 3 == 0:
            v, g = sa_var.sa(m, regions, rng, per, VARIANT)
        else:
            init = sa_prog.chunk_init(m, regions, rng, 3, by_column=(r % 3 == 2))[1]
            v, g = sa_var.sa(m, regions, rng, per, sa_var.VARS["c01p"], init=init)
        vals.append(v)
        if v < best[0]:
            best = (v, g)
    rm = m.rank_map(best[1])
    return topo["name"], {"sim_s": best[0], "rank_map": rm, "restart_vals": vals, "seconds": seconds}


def merge(n, results):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"ref_N{n}.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    for name, r in results:
        if name not in old or r["sim_s"] < old[name]["sim_s"]:
            r["history"] = old.get(name, {}).get("history", []) + [r["sim_s"]]
            old[name] = r
        else:
            old[name]["history"] = old[name].get("history", []) + [r["sim_s"]]
    json.dump(old, open(path, "w"), indent=0)


if __name__ == "__main__":
    n, lo, hi, sec = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 9
    restarts = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    jobs = [(n, s, sec, restarts) for s in range(lo, hi + 1)]
    with Pool(workers) as p:
        res = p.map(run_topo, jobs)
    for name, r in res:
        print(name, f"{r['sim_s']:.4f}", " ".join(f"{v:.3f}" for v in r["restart_vals"]))
    merge(n, res)
