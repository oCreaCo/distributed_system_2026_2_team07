"""Round 2 robustness: ranking of distinct placements at N = 32 / 64 under plausible model variants.
Placement set per topology: paper_ga, random-best (v2 / v3 search), ga_sim (v2 / v3), greedy, the three programs'
placements (searched under v2 and under v3, from r2_scores/*.json), and the agent_cc placements re-searched under every
variant (r2_reopt.json). For every variant: Kendall tau vs v3 over the set, whether v3's best of the set is the variant's
best (and its regret under the variant), and the programs' per-topology score (paper_ga / program) under the variant.
  python r2_rank.py   (after r2_score_all.sh)"""
import glob, json, math, os, sys
import numpy as np
from scipy.stats import kendalltau
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_variants as RV
H = RV.H
SS = H.SS
ADRS = os.path.join(H.ROOT, "adrs", "dtfm_placement")
sys.path.insert(0, ADRS)
import topologies as T  # noqa
VAR = RV.variants()
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))  # noqa


def spec_of(topo, rm):
    return SS.RunSpec(topo["delay_ms"], topo["bandwidth_gbps"], list(rm), pp=topo["pp"], dp=topo["dp"],
                      micro_batches=64, ga_steps=2, layers=topo["layers"])


def placements(tn):
    P = {}
    for ver, d in (("v2", os.path.join(ADRS, "output", "sim_v2")), ("v3", os.path.join(ADRS, "output", "sim_v3"))):
        ref = json.load(open(os.path.join(d, "reference.json")))[tn]
        bl = json.load(open(os.path.join(d, "baselines.json")))[tn]
        P["paper_ga"] = ref["paper_ga"]["rank_map"]
        P[f"random/{ver}"] = ref["random"]["rank_map"]
        P[f"ga_sim/{ver}"] = bl["ga_sim"]["rank_map"]
        P["greedy"] = bl["greedy"]["rank_map"]
    for f in glob.glob(os.path.join(HERE, "r2_scores", "*_v[23].json")):
        o = json.load(open(f))
        r = o["results"].get(tn)
        if r and r["rank_map"]:
            P[f"{os.path.basename(f).split('_')[0] if 'agent_cc' not in f else 'agent_cc'}/{o['version']}"] = r["rank_map"]
    ro = os.path.join(HERE, "r2_reopt.json")
    if os.path.exists(ro):
        for v, rm in json.load(open(ro))["found"].get(tn, {}).items():
            if v != "v3":
                P[f"agent_cc@{v}"] = rm
    # drop duplicates
    out, seen = {}, set()
    for k, rm in P.items():
        if tuple(rm) not in seen:
            seen.add(tuple(rm)); out[k] = rm
    return out


if __name__ == "__main__":
    topos = [t for s in ("train", "heldout") for t in T.topology_set(s)[0] if t["n"] >= 32]
    progs = ["agent_cc/v3", "evox/v3", "adaevolve/v3"]
    res = {}
    for t in topos:
        P = placements(t["name"])
        res[t["name"]] = {v: {k: f(th, spec_of(t, rm)) for k, rm in P.items()} for v, (f, th) in VAR.items()}
    print(f"{'variant':22s} {'tau vs v3 (mean/min)':>21s} {'top1 same':>9s} {'v3-top1 regret mean/max %':>26s}   "
          + "   ".join(f"{p.split('/')[0]} N32/N64 score" for p in progs))
    for v in VAR:
        taus, same, reg = [], 0, []
        sc = {p: {32: [], 64: []} for p in progs}
        for t in topos:
            a, b = res[t["name"]]["v3"], res[t["name"]][v]
            keys = sorted(a)
            taus.append(kendalltau([a[k] for k in keys], [b[k] for k in keys]).statistic)
            k3 = min(keys, key=a.get); kv = min(keys, key=b.get)
            same += k3 == kv
            reg.append(100 * (b[k3] / b[kv] - 1))
            for p in progs:
                if p in b:
                    sc[p][t["n"]].append(b["paper_ga"] / b[p])
        print(f"{v:22s} {np.mean(taus):10.3f} / {np.min(taus):6.3f} {same:5d}/{len(topos)} {np.mean(reg):14.2f} / {np.max(reg):6.2f}   "
              + "   ".join(f"{gm(sc[p][32]):.3f}/{gm(sc[p][64]):.3f}" if sc[p][32] and sc[p][64] else "-" for p in progs))
    json.dump(res, open(os.path.join(HERE, "r2_rank.json"), "w"), indent=1)
    n = len(placements(topos[0]["name"]))
    print(f"\n{len(topos)} topologies (N32, N64 train + heldout), about {n} distinct placements each")
