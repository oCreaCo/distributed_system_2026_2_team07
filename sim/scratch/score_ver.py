"""Scratch: score a program under simulator v2 or v3 with the evaluator's own code, keeping the rank maps.

  python sim/scratch/score_ver.py <program.py> <train|heldout> <v2|v3|v31|v31_deploy|v32> [workers] [out.json]

v2 = output/sim_v2/{theta,reference,baselines}.json (backup of the committed v2 caches), v3 = output/sim_v3/ (backup of
the v3 caches, round 4), v31 = output/sim_v31/ (v3.1 caches, default until 12-05 evening),
v31_deploy = output/sim_v31_deploy/ (round 8 deployment variant: optimizer at the uncontended rate, r8_build_dep.py), v32 = sim/theta.json + reference.json / baselines.json (current default; backup output/sim_v32/). Same as `evaluator.py <prog> <split>` except that the candidate runs in
a Pool of `workers` processes (default: one per topology, as _run_candidate.py) - each topology still has its own 30 s
alarm, so with workers = cores no topology is starved of CPU.
"""
import json
import os
import sys
import tempfile
from multiprocessing import Pool

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "adrs", "dtfm_placement")
sys.path.insert(0, HERE)
ORIG = os.getcwd()
os.chdir(HERE)
import _run_candidate as RC  # noqa: E402
import baselines as BL  # noqa: E402
import evaluator as E  # noqa: E402
import reference as REF  # noqa: E402
import topologies as T  # noqa: E402


def main(prog, split, ver, workers=None, out=None):
    prog = os.path.abspath(os.path.join(ORIG, prog))
    if out:
        out = os.path.abspath(os.path.join(ORIG, out))
    if ver != "v32":
        d = os.path.join(HERE, "output", f"sim_{ver}")
        th = list(json.load(open(os.path.join(d, "theta.json"))).values())
        REF.load_theta = lambda: list(th)
        REF.CACHE = os.path.join(d, "reference.json")
        BL.CACHE = os.path.join(d, "baselines.json")
    scored, checks = T.topology_set(split)
    topos = scored + checks
    with Pool(int(workers) if workers else len(topos)) as pool:
        results = dict(pool.starmap(RC.run_one, [(os.path.abspath(prog), t) for t in topos]))
    E.run_candidate = lambda p, s: (results, None)
    m = E.evaluate(prog, split)
    fb = m.pop("artifacts")["feedback"]
    timeouts = [k for k, v in results.items() if v["error"]]
    print(fb)
    print(json.dumps(m, indent=1))
    print("errors:", {k: results[k]["error"] for k in timeouts})
    if out:
        json.dump({"metrics": m, "results": results, "version": ver, "split": split, "program": prog}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
