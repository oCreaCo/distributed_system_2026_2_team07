"""Round 8: score of the v3.1-searched placements (r4_scores/*_v31.json) when re-evaluated under the deployment variant
(no re-search): geomean over topologies of paper_ga / program, vs_ga_sim with the v3.1 ga_sim placement."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r8_dep as D
ADRS = os.path.join(D.ROOT, "adrs", "dtfm_placement")
ref = json.load(open(os.path.join(ADRS, "reference.json"))); bl = json.load(open(os.path.join(ADRS, "baselines.json")))
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
rates = [D.OPT] + [float(x) for x in sys.argv[1:]]
for f in sorted(os.listdir(os.path.join(D.HERE, "r4_scores"))):
    if not f.endswith("_v31.json"):
        continue
    o = json.load(open(os.path.join(D.HERE, "r4_scores", f)))
    scored, _ = D.T.topology_set(o["split"])
    row = []
    for r in rates:
        s, g = [], []
        for t in scored:
            p = lambda rm: D.it(D.parts(D.spec_of(t, rm)), r)
            x = p(o["results"][t["name"]]["rank_map"])
            s.append(p(ref[t["name"]]["paper_ga"]["rank_map"]) / x); g.append(p(bl[t["name"]]["ga_sim"]["rank_map"]) / x)
        row.append(f"{gm(s):.4f} ({gm(g):.4f})")
    print(f"{f:32s}", "  ".join(row))
print("columns: rate", rates)
