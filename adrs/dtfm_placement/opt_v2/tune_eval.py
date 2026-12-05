"""Score programs on the tuning set (seeds 7000-7999) against cached exact optima (see optima.py).

  skydiscover/.venv/bin/python adrs/dtfm_placement/opt_v2/tune_eval.py prog.py [prog2.py ...] --n 16 32 64 128 \
      --seeds 7000-7019 [--workers 8] [--detail]

Prints, per program and N, geomean sim(program) / sim(optimum) (1.0 = optimal) and the number of topologies off the
optimum by > 0.05%. Results are cached per program content hash in output/opt_v2/tune_runs.json (agent_cc is just
another program path). Same contract as the official evaluator: 2000 cost_fn calls, 30 s per topology.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import generalization as G  # noqa: E402
import optima  # noqa: E402
import reference as REF  # noqa: E402
import topologies as T  # noqa: E402

RUNS = os.path.join(os.path.dirname(HERE), "output", "opt_v2", "tune_runs.json")


class _CpuClock:
    """time-module shim: time() = process CPU time (lower run-to-run noise under shared load)."""
    def __init__(self, real):
        self._real = real

    def time(self):
        return self._real.process_time()

    def __getattr__(self, a):
        return getattr(self._real, a)


def one(args):
    path, n, seed, cpu = args
    os.environ["OMP_NUM_THREADS"] = "1"
    if cpu and not getattr(_CpuClock, "installed", False):
        _CpuClock.installed = True
        import importlib.machinery
        import time as _t
        orig_exec = importlib.machinery.SourceFileLoader.exec_module

        def exec_patched(self, mod):
            orig_exec(self, mod)
            if mod.__name__ == "prog":
                mod.time = _CpuClock(_t)
        importlib.machinery.SourceFileLoader.exec_module = exec_patched
    return f"N{n}_s{seed}", G.run_program(path, T.make_topology(n, seed), REF.load_theta(), 30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--n", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--seeds", default="7000-7019")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="program's time.time() = process CPU time (cached separately)")
    ap.add_argument("--rerun", action="store_true", help="ignore cached runs (wall-clock sensitive programs)")
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    assert 7000 <= lo <= hi <= 7999, "tuning seeds only"
    opt = optima.load()
    names = [f"N{n}_s{s}" for n in a.n for s in range(lo, hi + 1) if f"N{n}_s{s}" in opt]
    runs = json.load(open(RUNS)) if os.path.exists(RUNS) else {}
    table = {}
    for p in a.programs:
        h = hashlib.sha1(open(p, "rb").read()).hexdigest()[:12] + ("_cpu" if a.cpu else "")
        got = {} if a.rerun else runs.get(h, {})
        todo = [nm for nm in names if nm not in got]
        with ProcessPoolExecutor(a.workers) as ex:
            for nm, r in ex.map(one, [(os.path.abspath(p), int(nm[1:].split("_")[0]), int(nm.split("_s")[1]), a.cpu) for nm in todo]):
                got[nm] = r
        runs = json.load(open(RUNS)) if os.path.exists(RUNS) else {}
        runs.setdefault(h, {}).update(got)
        runs[h]["_path"] = p
        json.dump(runs, open(RUNS, "w"), indent=0)
        table[p] = got
    for p in a.programs:
        got = table[p]
        line = []
        for n in a.n:
            rs = [(nm, (got[nm]["sim_s"] or 1e9) / opt[nm]["opt"]) for nm in names if nm.startswith(f"N{n}_")]
            if not rs:
                continue
            gm = math.exp(sum(math.log(r) for _, r in rs) / len(rs))
            off = sum(r > 1.0005 for _, r in rs)
            tmax = max(got[nm]["time_s"] for nm, _ in rs)
            line.append(f"N{n}: {gm:.4f} ({off}/{len(rs)} off, max {tmax:.1f}s)")
            if a.detail:
                for nm, r in rs:
                    if r > 1.0005 or got[nm]["error"]:
                        print(f"   {nm:12s} {r:.4f} k={opt[nm]['k']} TO={opt[nm]['timeouts']} t={got[nm]['time_s']} "
                              f"calls={got[nm]['calls']} err={got[nm]['error']}")
        print(f"{os.path.relpath(p):60s} " + "  ".join(line), flush=True)


if __name__ == "__main__":
    main()
