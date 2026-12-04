"""SkyDiscover evaluator for opt_v2 evolution: closeness to the exact simulator optimum on a fixed tuning subset.

  combined_score = geomean over the subset of sim(optimum) / sim(candidate)   (1.0 = optimal; failure counts as 0.1)

The optima come from exact_milp (cache output/opt_v2/optima.json, tuning seeds 7000-7999 only; N128 entries with MILP
timeouts are upper bounds, so a ratio there can exceed 1). Same contract checks as the official evaluator: 2000 cost_fn
calls and 30 s per topology, valid permutations on N = 2, 4 (else the score is multiplied by 0.1), and no access to the
simulator or task modules from the program source.
  python evo_evaluator.py <program.py>
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
sys.path.insert(0, TASK)

FORBIDDEN = re.compile(r"\bstepsim\b|theta\.json|optima\.json|\bopen\s*\(|\b(import|from)\s+(reference|baselines|evaluator|"
                       r"_run_candidate|topologies|exact_milp|optima|generalization|scipy|numpy)\b")
# default subset (round 1 AdaEvolve run): 28 topologies
SUBSET = ([(16, s) for s in range(7004, 7008)] + [(32, s) for s in range(7040, 7048)]
          + [(64, s) for s in range(7040, 7052)] + [(128, s) for s in range(7000, 7004)])
if os.environ.get("EVO_SUBSET") == "hard":
    # every tuning topology with >= 7 regions (where the remaining gap is): 43 topologies
    _opt = json.load(open(os.path.join(TASK, "output", "opt_v2", "optima.json")))
    SUBSET = sorted(((int(nm[1:].split("_")[0]), int(nm.split("_s")[1])) for nm, v in _opt.items()
                     if v["k"] >= 7 and 7000 <= int(nm.split("_s")[1]) <= 7059))
CHECKS = [(2, 7000), (4, 7000)]
WORKERS = int(os.environ.get("EVO_WORKERS", "6"))

RUNNER = r'''
import importlib.util, json, signal, sys, time, os
from multiprocessing import Pool
sys.path.insert(0, %(task)r)
os.environ["OMP_NUM_THREADS"] = "1"
import reference as REF, topologies as T
T.PARALLELISM.setdefault(128, (8, 16)); T.PARALLELISM.setdefault(2, (2, 1)); T.PARALLELISM.setdefault(4, (2, 2))
def one(args):
    path, n, seed = args
    topo = T.make_topology(n, seed); theta = REF.load_theta()
    spec = importlib.util.spec_from_file_location("cand", path); mod = importlib.util.module_from_spec(spec)
    calls = [0]
    def cost_fn(rm):
        calls[0] += 1
        if calls[0] > REF.BUDGET: raise RuntimeError("cost_fn called more than budget times")
        if sorted(rm) != list(range(topo["n"])): raise ValueError("cost_fn got an invalid rank_map")
        return REF.predict(theta, topo, list(rm))
    def alarm(*_): raise TimeoutError("schedule() exceeded 30s")
    signal.signal(signal.SIGALRM, alarm); signal.alarm(30); t0 = time.perf_counter()
    try:
        spec.loader.exec_module(mod)
        rm = [int(x) for x in mod.schedule([r[:] for r in topo["delay_ms"]], [r[:] for r in topo["bandwidth_gbps"]], topo["pp"], topo["dp"], cost_fn, REF.BUDGET)]
        err = None if sorted(rm) == list(range(topo["n"])) else "not a permutation"
    except Exception as e:
        rm, err = None, type(e).__name__ + ": " + str(e)[:200]
    finally:
        signal.alarm(0)
    dt = time.perf_counter() - t0
    sim = REF.predict(theta, topo, rm) if rm and not err else None
    return "N%%d_s%%d" %% (n, seed), dict(sim_s=sim, time_s=dt, calls=calls[0], error=err)
if __name__ == "__main__":
    jobs = json.loads(sys.argv[2])
    with Pool(%(workers)d) as p:
        res = dict(p.map(one, [(sys.argv[1], n, s) for n, s in jobs], chunksize=1))
    json.dump(res, open(sys.argv[3], "w"))
'''


def evaluate(program_path):
    src = open(program_path).read()
    if FORBIDDEN.search(src):
        return {"combined_score": 0.0, "artifacts": {"feedback": "Use only the Python standard library and the cost_fn "
                                                                 "argument; do not import task modules or read files."}}
    opt = json.load(open(os.path.join(TASK, "output", "opt_v2", "optima.json")))
    with tempfile.TemporaryDirectory() as td:
        runner = os.path.join(td, "runner.py")
        open(runner, "w").write(RUNNER % {"task": TASK, "workers": WORKERS})
        out = os.path.join(td, "out.json")
        try:
            p = subprocess.run([sys.executable, runner, os.path.abspath(program_path), json.dumps(SUBSET + CHECKS), out],
                               capture_output=True, text=True, timeout=900, cwd=td)
            res = json.load(open(out))
        except Exception as e:  # noqa: BLE001
            return {"combined_score": 0.0, "artifacts": {"feedback": f"evaluation failed: {e}"}}
    lines, ratios, by_n = [], [], {}
    for n, s in CHECKS:
        r = res[f"N{n}_s{s}"]
        if r["error"]:
            lines.append(f"N{n}: INVALID ({r['error']})")
    for n, s in SUBSET:
        nm = f"N{n}_s{s}"
        r = res[nm]
        if r["error"] or r["sim_s"] is None:
            ratio = 0.1
            lines.append(f"{nm}: FAILED ({r['error']})")
        else:
            ratio = opt[nm]["opt"] / r["sim_s"]
            lines.append(f"{nm}: {r['sim_s']:.2f}s, optimum {opt[nm]['opt']:.2f}s (ratio {ratio:.4f}), "
                         f"calls={r['calls']}, time={r['time_s']:.1f}s")
        ratios.append(ratio)
        by_n.setdefault(n, []).append(ratio)
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))  # noqa: E731
    score = gm(ratios) * (0.1 if any("INVALID" in x for x in lines) else 1.0)
    m = {"combined_score": score, "max_time_s": max(r["time_s"] for r in res.values())}
    for n, rs in sorted(by_n.items()):
        m[f"opt_ratio_N{n}"] = gm(rs)
    m["artifacts"] = {"feedback": "Per topology (seconds per iteration, lower is better; ratio = optimum / yours):\n"
                                  + "\n".join(lines)}
    return m


if __name__ == "__main__":
    m = evaluate(sys.argv[1])
    print(m.pop("artifacts")["feedback"])
    print(json.dumps(m, indent=1))
