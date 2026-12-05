"""Round-3 fresh test: seeds 9000-9019, N8/16/32/64/128 (touch once).

  skydiscover/.venv/bin/python adrs/dtfm_placement/opt_v2/test_r3.py optima      # exact optima (MILP)
  skydiscover/.venv/bin/python adrs/dtfm_placement/opt_v2/test_r3.py run name=path [name=path ...]
  skydiscover/.venv/bin/python adrs/dtfm_placement/opt_v2/test_r3.py report

Optima: exact_milp.solve (MILP timeouts make the value an upper bound; marked). Programs are run with the
official contract (2000 cost_fn calls, 30 s, wall clock), 8 workers, one program after another (same load).
Outputs in output/opt_v2/test_r3/.
"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "output", "opt_v2", "test_r3")
SEEDS = range(9000, 9020)
SIZES = (8, 16, 32, 64, 128)
NAMES = [f"N{n}_s{s}" for n in SIZES for s in SEEDS]


def _opt(nm):
    os.environ["OMP_NUM_THREADS"] = "1"
    import exact_milp as E
    n = int(nm[1:].split("_")[0]); s = int(nm.split("_s")[1])
    return nm, E.solve(s, n)


def _run(args):
    path, nm = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import generalization as G
    import reference as REF
    import topologies as T
    n = int(nm[1:].split("_")[0]); s = int(nm.split("_s")[1])
    return nm, G.run_program(path, T.make_topology(n, s), REF.load_theta(), 30)


def load(name):
    p = os.path.join(OUT, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else {}


def save(name, d):
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(os.path.join(OUT, name + ".json"), "w"), indent=0,
              default=lambda o: o.item() if hasattr(o, "item") else o)


def main():
    cmd = sys.argv[1]
    if cmd == "optima":
        opt = load("optima")
        todo = [nm for nm in NAMES if nm not in opt]
        with ProcessPoolExecutor(int(os.environ.get("OPT_WORKERS", "8"))) as ex:
            for nm, r in ex.map(_opt, todo):
                opt[nm] = r
                save("optima", opt)
                print(nm, round(r["opt"], 3), "k", r["k"], "TO", r["timeouts"], flush=True)
    elif cmd == "run":
        for spec in sys.argv[2:]:
            name, path = spec.split("=", 1)
            res = {}
            with ProcessPoolExecutor(8) as ex:
                for nm, r in ex.map(_run, [(os.path.abspath(path), nm) for nm in NAMES]):
                    res[nm] = r
            res["_path"] = path
            save("run_" + name, res)
            print("done", name, flush=True)
    elif cmd == "report":
        opt = load("optima")
        runs = {f[4:-5]: json.load(open(os.path.join(OUT, f))) for f in sorted(os.listdir(OUT)) if f.startswith("run_")}
        print("geomean sim / exact optimum (MILP upper bounds where it timed out)")
        print(f"{'program':12s} " + " ".join(f"{'N' + str(n):>16s}" for n in SIZES))
        for name, res in runs.items():
            cells = []
            for n in SIZES:
                rs = [(res[nm]["sim_s"] or 1e9) / opt[nm]["opt"] for nm in NAMES if nm.startswith(f"N{n}_")]
                gm = math.exp(sum(math.log(r) for r in rs) / len(rs))
                off = sum(r > 1.0005 for r in rs)
                tmax = max(res[nm]["time_s"] for nm in NAMES if nm.startswith(f"N{n}_"))
                cells.append(f"{gm:.4f} {off}/{len(rs)} {tmax:4.1f}s")
            errs = sum(1 for nm in NAMES if res[nm]["error"])
            print(f"{name:12s} " + " ".join(f"{c:>16s}" for c in cells) + f"  errors {errs}")
        print("per topology (ratio):")
        for nm in NAMES:
            print(f"  {nm:11s} k={opt[nm]['k']} TO={opt[nm]['timeouts']} " +
                  " ".join(f"{name}={(res[nm]['sim_s'] or 1e9) / opt[nm]['opt']:.4f}" for name, res in runs.items()))


if __name__ == "__main__":
    main()
