"""Scratch: how differently do simulator v3.1 (sim/theta.json) and v3.2 (sim/theta_v32.json) judge placements?

  skydiscover/.venv/bin/python sim/scratch/cmp_v31_v32.py [workers]  -> table + output/cmp_v31_v32.json

Per topology (train, held-out, dev 6000-6004 at N16/32/64):
  ratio     mean v3.2/v3.1 predicted time over all candidates (absolute shift)
  tau_rand  Kendall tau between versions on 300 random placements
  tau_near  Kendall tau on 300 placements 1-3 swaps away from a good placement (where search decides)
  regret    each version's best placement (N8 exhaustive, else best of 10 pooled hill climbs), judged by the other
            version against its own best in the same pool (cross regret, %)
"""
import json, os, random, sys
from multiprocessing import Pool
import numpy as np
from scipy.stats import kendalltau
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TASK = os.path.join(ROOT, "adrs", "dtfm_placement")
sys.path.insert(0, TASK)
import reference as REF  # noqa: E402
import topologies as T  # noqa: E402
TH = {"v31": list(json.load(open(os.path.join(ROOT, "sim", "theta.json"))).values()),
      "v32": list(json.load(open(os.path.join(ROOT, "sim", "theta_v32.json"))).values())}


def climb(topo, ver, start, evals, rng):
    f = lambda rm: REF.predict(TH[ver], topo, rm)  # noqa: E731
    best, bc = list(start), f(start)
    n = len(best)
    for _ in range(evals):
        i, j = rng.sample(range(n), 2)
        c = list(best); c[i], c[j] = c[j], c[i]
        v = f(c)
        if v < bc:
            best, bc = c, v
    return best


def one(args):
    split, n, seed = args
    topo = T.make_topology(n, seed)
    rng = random.Random(seed * 7 + n)
    # candidate optima: N8 exhaustive; else 5 restarts of a swap hill climb per version, pooled. Each version's
    # optimum is its best placement in the pool; regret = how the other version rates that pick vs its own best.
    if n <= 8:
        import itertools
        pool = [list(q) for q in itertools.permutations(range(n))]
    else:
        pool = []
        for ver in TH:
            for _ in range(5):
                s0 = list(range(n)); rng.shuffle(s0)
                pool.append(climb(topo, ver, s0, 4000, rng))
    val = {v: [REF.predict(TH[v], topo, rm) for rm in pool] for v in TH}
    i31, i32 = int(np.argmin(val["v31"])), int(np.argmin(val["v32"]))
    b31 = pool[i31]
    rand = [rng.sample(range(n), n) for _ in range(300)]
    near = []
    for _ in range(300):
        c = list(b31)
        for _ in range(rng.randint(1, 3)):
            i, j = rng.sample(range(n), 2); c[i], c[j] = c[j], c[i]
        near.append(c)
    P = {v: {k: [REF.predict(TH[v], topo, rm) for rm in s] for k, s in (("rand", rand), ("near", near))} for v in TH}
    p = lambda v, rm: REF.predict(TH[v], topo, rm)  # noqa: E731
    return dict(topo=topo["name"], split=split, n=n,
                ratio=float(np.mean(np.array(P["v32"]["rand"] + P["v32"]["near"]) / np.array(P["v31"]["rand"] + P["v31"]["near"]))),
                tau_rand=float(kendalltau(P["v31"]["rand"], P["v32"]["rand"]).statistic),
                tau_near=float(kendalltau(P["v31"]["near"], P["v32"]["near"]).statistic),
                regret_v31_opt_in_v32=100 * (val["v32"][i31] / val["v32"][i32] - 1),
                regret_v32_opt_in_v31=100 * (val["v31"][i32] / val["v31"][i31] - 1), same_opt=i31 == i32)


if __name__ == "__main__":
    jobs = [("train", n, s) for n in T.SCORED_N for s in T.TRAIN_SEEDS] + [("heldout", n, s) for n in T.SCORED_N for s in T.HELDOUT_SEEDS]
    jobs += [("dev", n, s) for n in (16, 32, 64) for s in range(6000, 6005)]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as pool:
        rows = pool.map(one, jobs)
    json.dump(rows, open(os.path.join(TASK, "output", "cmp_v31_v32.json"), "w"), indent=1)
    print(f"{'topology':12s} {'split':7s} {'v32/v31':>7s} {'tau_rand':>8s} {'tau_near':>8s} {'reg31in32':>9s} {'reg32in31':>9s}")
    for r in rows:
        print(f"{r['topo']:12s} {r['split']:7s} {r['ratio']:7.3f} {r['tau_rand']:8.3f} {r['tau_near']:8.3f} {r['regret_v31_opt_in_v32']:8.2f}% {r['regret_v32_opt_in_v31']:8.2f}%")
    for n in sorted({r["n"] for r in rows}):
        rs = [r for r in rows if r["n"] == n]
        m = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
        print(f"N{n:<3d} mean: ratio {m('ratio'):.3f} tau_rand {m('tau_rand'):.3f} tau_near {m('tau_near'):.3f} "
              f"regret 3.1-opt in 3.2 {m('regret_v31_opt_in_v32'):.2f}% (max {max(r['regret_v31_opt_in_v32'] for r in rs):.2f}) "
              f"3.2-opt in 3.1 {m('regret_v32_opt_in_v31'):.2f}% (max {max(r['regret_v32_opt_in_v31'] for r in rs):.2f})")
