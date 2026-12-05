"""Behaviour-equivalence check of two programs under a deterministic fake clock.

  skydiscover/.venv/bin/python adrs/dtfm_placement/opt_v2/scratch/equiv.py A.py B.py [--n 16 32] [--seeds 7000-7004]

The programs' time.time() / time.process_time() return a counter that advances DT seconds per call, so a run is a
deterministic function of the code path. Two programs with the same sequence of clock and RNG calls return the
same rank_map. Prints per topology: same / DIFF, calls, sim values.
"""
import argparse
import importlib.util
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
DT = float(os.environ.get("FAKE_DT", "5e-4"))


class FakeTime:
    def __init__(self):
        self.t = 1000.0

    def time(self):
        self.t += DT
        return self.t

    process_time = time

    def perf_counter(self):
        return self.time()


def run(args):
    path, n, seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import reference as REF
    import topologies as T
    import exact_milp  # noqa: F401  (adds N128 to PARALLELISM)
    topo = T.make_topology(n, seed)
    theta = REF.load_theta()
    spec = importlib.util.spec_from_file_location("prog", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.time = FakeTime()
    calls = [0]

    def cost_fn(rm):
        calls[0] += 1
        assert calls[0] <= REF.BUDGET
        return REF.predict(theta, topo, list(rm))
    rm = mod.schedule(topo["delay_ms"], topo["bandwidth_gbps"], topo["pp"], topo["dp"], cost_fn, REF.BUDGET)
    return f"N{n}_s{seed}", [int(x) for x in rm], calls[0], REF.predict(theta, topo, rm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--seeds", default="7000-7004")
    ap.add_argument("--workers", type=int, default=6)
    x = ap.parse_args()
    lo, hi = map(int, x.seeds.split("-"))
    jobs = [(n, s) for n in x.n for s in range(lo, hi + 1)]
    with ProcessPoolExecutor(x.workers) as ex:
        ra = list(ex.map(run, [(os.path.abspath(x.a), n, s) for n, s in jobs]))
        rb = list(ex.map(run, [(os.path.abspath(x.b), n, s) for n, s in jobs]))
    diff = 0
    for (nm, rma, ca, sa), (_, rmb, cb, sb) in zip(ra, rb):
        same = rma == rmb and ca == cb
        diff += not same
        print(f"{nm:12s} {'same' if same else 'DIFF'} calls {ca}/{cb} sim {sa:.4f}/{sb:.4f}", flush=True)
    print(f"{len(jobs)} topologies, {diff} different")


if __name__ == "__main__":
    main()
