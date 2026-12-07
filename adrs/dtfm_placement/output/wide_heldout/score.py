"""Scratch: score programs on the wide held-out set -> scores.json (speedup over DT-FM per network)."""
import json, math, os, sys
from collections import defaultdict
from multiprocessing import Pool
import topos as W
import reference as REF
import evaluator as E
import _run_candidate as RC

HERE = os.path.dirname(os.path.abspath(__file__))
O = W.P + "/output"
PROGS = {"ada_1114": f"{O}/main_adaevolve_100/best/best_program.py",
         "ada_1205": f"{O}/v32_adaevolve_100/best/best_program.py",
         "ada_1207_100": f"{O}/v32_diverse_adaevolve_100/best/best_program.py",
         "ada_1207_200": f"{O}/v32_diverse_adaevolve_200/best/best_program.py",
         "opt_v31_fit": f"{W.P}/opt_v31_fit/best_program.py"}
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))

if __name__ == "__main__":
    refs = json.load(open(f"{HERE}/refs.json"))
    topos = sorted([t for t in W.topologies() if "error" not in refs.get(t["name"], {"error": 1})], key=lambda t: -t["n"])
    theta = REF.load_theta()
    out = {}
    with Pool(int(sys.argv[1])) as pool:
        for label, path in PROGS.items():
            res = dict(pool.starmap(RC.run_one, [(path, t) for t in topos], chunksize=1))
            out[label] = {}
            for t in topos:
                r = res[t["name"]]
                ok = not r["error"] and E.is_permutation(r["rank_map"], t["n"])
                if not ok: print(label, t["name"], "FAILED", r["error"], flush=True)
                out[label][t["name"]] = (refs[t["name"]]["paper_ga"]["sim_s"] / REF.predict(theta, t, r["rank_map"])) if ok else 0.1
            json.dump(out, open(f"{HERE}/scores.json", "w"), indent=1)
            g = defaultdict(list)
            for t in topos: g[t["group"]].append(out[label][t["name"]]); g["all"].append(out[label][t["name"]])
            print(label, {k: (round(gm(v), 3), len(v)) for k, v in g.items()}, flush=True)
