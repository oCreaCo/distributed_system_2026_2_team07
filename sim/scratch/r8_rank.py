"""Round 8: ranking v3.1 (default) vs the deployment variant (optimizer at the uncontended rate).
  python r8_rank.py collect     -> r8_parts.npz: (T_pipe, T_dp, Gparam) per placement for
                                   A = the 218 big-N placements (r2_rank.placements, N32/N64 train + heldout) and
                                   B = fresh topologies N16/32/64/128 seeds 1000-4999 (r4_data.fresh_placements: 12 random +
                                       12 region-sorted, half replica-major = pipeline-local, half stage-major = DP-local)
  python r8_rank.py search      -> r8_search.json: swap local search (2000 calls) under default / each deployment rate,
                                   N16/32/64/128 seeds 1000-1099
  python r8_rank.py report RATE [RATE ...]"""
import io, json, os, sys, contextlib, zlib
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import kendalltau
import r8_dep as D
import r4_data as RD
HERE = D.HERE
NS = (16, 32, 64, 128)
SEEDS = range(1000, 5000)
RATES_SEARCH = (2.10, 3.81)


def dp_local(topo, rm):
    """number of distinct regions per DP group (stage), mean over stages; and per pipeline replica."""
    pp, dp, reg = topo["pp"], topo["dp"], topo["regions"]
    pod = {r: p for p, r in enumerate(rm)}
    st = np.mean([len({reg[pod[d * pp + s]] for d in range(dp)}) for s in range(pp)])
    rp = np.mean([len({reg[pod[d * pp + s]] for s in range(pp)}) for d in range(dp)])
    return st, rp


def job_fresh(args):
    n, seed = args
    t = D.T.make_topology(n, seed)
    P = RD.fresh_placements(t, seed=zlib.crc32(t["name"].encode()))
    rows = []
    for k, rm in P.items():
        p = D.parts(D.spec_of(t, rm))
        rows.append((*p, *dp_local(t, rm), (1 + int(k[3:]) % 2) if k.startswith("reg") else 0))  # kind 0 rand, 1 pipe-local, 2 DP-local
    return n, seed, rows


def collect():
    with contextlib.redirect_stdout(io.StringIO()):
        import r2_rank as R2
    A = []
    topos = [t for s in ("train", "heldout") for t in D.T.topology_set(s)[0] if t["n"] >= 32]
    for ti, t in enumerate(topos):
        for k, rm in R2.placements(t["name"]).items():
            A.append((ti, *D.parts(D.spec_of(t, rm)), *dp_local(t, rm)))
    print("A:", len(A), "placements on", len(topos), "topologies")
    with Pool(3) as pool:
        res = pool.map(job_fresh, [(n, s) for n in NS for s in SEEDS], chunksize=20)
    B = np.array([(n, s, *r) for n, s, rows in res for r in rows])
    np.savez(os.path.join(HERE, "r8_parts.npz"), A=np.array(A), B=B)
    print("B:", B.shape)


def search_one(args):
    n, seed = args
    t = D.T.make_topology(n, seed)
    P = RD.fresh_placements(t, seed=zlib.crc32(t["name"].encode()))
    out = {}
    for label, rate in [("default", D.OPT)] + [(f"dep{r:.2f}", r) for r in RATES_SEARCH]:
        rng = np.random.default_rng(seed)
        cache = {}
        def f(rm):
            key = tuple(rm)
            if key not in cache:
                cache[key] = D.parts(D.spec_of(t, rm))
            return D.it(cache[key], rate)
        cur = min(P.values(), key=f); cur = list(cur); fc = f(cur); calls = len(P)
        while calls < 2000:
            i, j = rng.choice(n, 2, replace=False)
            nb = list(cur); nb[i], nb[j] = nb[j], nb[i]
            fn = f(nb); calls += 1
            if fn < fc:
                cur, fc = nb, fn
        out[label] = cur
    # evaluate every found optimum under every model
    res = {lab: {"rm": rm, "parts": D.parts(D.spec_of(t, rm)), "loc": dp_local(t, rm)} for lab, rm in out.items()}
    return t["name"], res


def search():
    with Pool(3) as pool:
        res = dict(pool.map(search_one, [(n, s) for n in NS for s in range(1000, 1100)], chunksize=4))
    json.dump(res, open(os.path.join(HERE, "r8_search.json"), "w"))
    print("search:", len(res), "topologies")


def rank_stats(groups, rate):
    """groups: list of arrays rows (pipe, dp, g). tau, top-1 agreement, regret (deploy time of default's pick)."""
    taus, same, reg = [], 0, []
    for g in groups:
        a = g[:, 0] + np.maximum(D.OPT * g[:, 2], g[:, 1]) + D.BETA * np.minimum(D.OPT * g[:, 2], g[:, 1])
        b = g[:, 0] + np.maximum(rate * g[:, 2], g[:, 1]) + D.BETA * np.minimum(rate * g[:, 2], g[:, 1])
        taus.append(kendalltau(a, b).statistic)
        ia, ib = int(np.argmin(a)), int(np.argmin(b))
        same += ia == ib
        reg.append(100 * (b[ia] / b[ib] - 1))
    return np.nanmean(taus), np.nanmin(taus), same, len(groups), np.mean(reg), np.max(reg)


def report(rates):
    Z = np.load(os.path.join(HERE, "r8_parts.npz"))
    A, B = Z["A"], Z["B"]
    gA = [A[A[:, 0] == ti][:, 1:4] for ti in np.unique(A[:, 0])]
    print(f"default opt_per_gparam {D.OPT:.2f}, beta {D.BETA:.4f}")
    for rate in rates:
        r = rank_stats(gA, rate)
        print(f"A (218 big-N), rate {rate:.2f}: tau mean {r[0]:.3f} min {r[1]:.3f}  top-1 {r[2]}/{r[3]}  regret mean {r[4]:.2f}% max {r[5]:.2f}%")
        for n in NS:
            Bn = B[B[:, 0] == n]
            g = [Bn[Bn[:, 1] == s][:, 2:5] for s in SEEDS]
            r = rank_stats(g, rate)
            print(f"   fresh N{n:<3d} rate {rate:.2f}: tau mean {r[0]:.3f} min {r[1]:.3f}  top-1 {r[2]}/{r[3]}  regret mean {r[4]:.2f}% max {r[5]:.2f}%")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "collect":
        collect()
    elif cmd == "search":
        search()
    else:
        report([float(x) for x in sys.argv[2:]])
