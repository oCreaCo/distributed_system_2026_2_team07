"""Scratch: per-N geomean sim/ref (current reference) of saved runs. python compare_runs.py tag1 tag2 ..."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F
RUNS = os.path.join(F.DT, "output", "opt_v31", "runs"); REFDIR = os.path.join(F.DT, "output", "opt_v31", "ref")
ref = {}
for f in os.listdir(REFDIR):
    if f.startswith("ref_N"):
        ref.update(json.load(open(os.path.join(REFDIR, f))))
for tag in sys.argv[1:]:
    res = json.load(open(os.path.join(RUNS, tag + ".json")))
    byn = {}
    for name, r in res.items():
        if name in ref and r.get("sim_s"):
            byn.setdefault(int(name.split("_")[0][1:]), []).append(r["sim_s"] / ref[name]["sim_s"])
    print(f"{tag:14s}", "  ".join(f"N{n} {math.exp(sum(map(math.log, v))/len(v)):.5f} off {sum(x > 1.0005 for x in v):2d}/{len(v)} max {max(v):.4f}"
                                   for n, v in sorted(byn.items())))
