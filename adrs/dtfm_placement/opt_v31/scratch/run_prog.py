"""Scratch: run a program (official cost_fn, budget, 30 s alarm via _run_candidate.run_one) on generated topologies and
compare with the offline reference.

  python run_prog.py <program.py> <ns comma> <seed_lo> <seed_hi> [workers] [tag]

Prints per topology sim, ref, ratio; per-N geomean of sim/ref. Results cached in output/opt_v31/runs/<tag>.json.
"""
import json
import math
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F  # noqa: E402

ORIG = os.getcwd()
os.chdir(F.DT)
import _run_candidate as RC  # noqa: E402
import reference as REF  # noqa: E402
import topologies as T  # noqa: E402

REFDIR = os.path.join(F.DT, "output", "opt_v31", "ref")
RUNS = os.path.join(F.DT, "output", "opt_v31", "runs")


def job(args):
    prog, n, seed = args
    topo = T.make_topology(n, seed)
    name, r = RC.run_one(prog, topo)
    theta = REF.load_theta()
    r["sim_s"] = REF.predict(theta, topo, r["rank_map"]) if r["rank_map"] and not r["error"] else None
    return name, r


def load_ref(n):
    p = os.path.join(REFDIR, f"ref_N{n}.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def main(prog, ns, lo, hi, workers=9, tag=None):
    prog = os.path.abspath(os.path.join(ORIG, prog))
    ns = [int(x) for x in ns.split(",")]
    jobs = [(prog, n, s) for n in ns for s in range(int(lo), int(hi) + 1)]
    with Pool(int(workers)) as p:
        res = dict(p.map(job, jobs))
    out = {}
    for n in ns:
        ref = load_ref(n)
        logs = []
        for s in range(int(lo), int(hi) + 1):
            name = f"N{n}_s{s}"
            r = res[name]
            rv = ref.get(name, {}).get("sim_s")
            ratio = r["sim_s"] / rv if (rv and r["sim_s"]) else None
            if ratio:
                logs.append(math.log(ratio))
            print(f"{name:12s} sim {r['sim_s']}  ref {rv}  ratio {ratio if ratio is None else round(ratio, 5)}  "
                  f"calls {r['calls']} t {r['time_s']:.1f} {r['error'] or ''}")
        if logs:
            print(f"N{n}: geomean sim/ref {math.exp(sum(logs) / len(logs)):.5f}  "
                  f"off(>0.05%) {sum(l > 5e-4 for l in logs)}/{len(logs)}  max {math.exp(max(logs)):.4f}")
    if tag:
        os.makedirs(RUNS, exist_ok=True)
        json.dump(res, open(os.path.join(RUNS, f"{tag}.json"), "w"))


if __name__ == "__main__":
    main(*sys.argv[1:])
