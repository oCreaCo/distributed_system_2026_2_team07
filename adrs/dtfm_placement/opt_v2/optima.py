"""Exact simulator optima (exact_milp) for the tuning set, cached in output/opt_v2/optima.json.

  skydiscover/.venv/bin/python adrs/dtfm_placement/opt_v2/optima.py --n 64 --seeds 7000-7029 [--workers 8]

Tuning set = seeds 7000-7999 (free to use offline). Each entry: {opt, k, timeouts, rank_map}; timeouts > 0 means
the value is an upper bound on the optimum (a MILP feasibility check hit its time limit).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
CACHE = os.path.join(os.path.dirname(HERE), "output", "opt_v2", "optima.json")


def one(args):
    n, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import exact_milp as E
    return f"N{n}_s{seed}", E.solve(seed, n)


def load():
    return json.load(open(CACHE)) if os.path.exists(CACHE) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    assert 7000 <= lo <= hi <= 7999, "tuning seeds only"
    cache = load()
    todo = [(n, s) for n in a.n for s in range(lo, hi + 1) if f"N{n}_s{s}" not in cache]
    with ProcessPoolExecutor(a.workers) as ex:
        for name, r in ex.map(one, todo):
            cache = load()
            cache[name] = r
            json.dump(cache, open(CACHE, "w"), indent=0, default=lambda o: o.item() if hasattr(o, "item") else o)
            print(name, round(r["opt"], 3), "k", r["k"], "TO", r["timeouts"], flush=True)


if __name__ == "__main__":
    main()
