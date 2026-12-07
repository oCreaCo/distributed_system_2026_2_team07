"""Scratch: fold program run results (output/opt_v31/runs/*.json) into the reference files (best-known = min).
python merge_runs.py run1.json [run2.json ...]"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F
REFDIR = os.path.join(F.DT, "output", "opt_v31", "ref")
for path in sys.argv[1:]:
    res = json.load(open(path))
    byn = {}
    for name, r in res.items():
        if r.get("sim_s"):
            byn.setdefault(int(name.split("_")[0][1:]), []).append((name, r))
    for n, items in byn.items():
        p = os.path.join(REFDIR, f"ref_N{n}.json")
        ref = json.load(open(p)) if os.path.exists(p) else {}
        c = 0
        for name, r in items:
            if name not in ref or r["sim_s"] < ref[name]["sim_s"] - 1e-9:
                ref[name] = {"sim_s": r["sim_s"], "rank_map": r["rank_map"], "source": os.path.basename(path),
                             "history": ref.get(name, {}).get("history", [])}
                c += 1
        json.dump(ref, open(p, "w"), indent=0)
        print(path, f"N{n}", "improved", c)
