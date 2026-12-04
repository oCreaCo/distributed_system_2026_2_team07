"""Round 2 robustness: does the placement chosen under v3 stay good if a plausible variant were the truth?
For every variant and N >= 16 topology (train + heldout), run agent_cc's schedule() with the variant as cost_fn (same
2000-call budget, its own 22 s wall-clock cap), then cross-evaluate:
  regret_under_variant = variant(placement found under v3) / variant(placement found under the variant) - 1
  score shift          = paper_ga / placement ratio under each variant (the evaluator's per-topology score)
  python r2_reopt.py [workers]   -> r2_reopt.json"""
import importlib.util, json, os, sys
from multiprocessing import Pool
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r2_variants as RV
H = RV.H
SS = H.SS
ADRS = os.path.join(H.ROOT, "adrs", "dtfm_placement")
sys.path.insert(0, ADRS)
import topologies as T  # noqa
PROG = os.path.join(ADRS, "output", "agent_cc", "best_program.py")
VAR = RV.variants()


def spec_of(topo, rm):
    return SS.RunSpec(topo["delay_ms"], topo["bandwidth_gbps"], list(rm), pp=topo["pp"], dp=topo["dp"],
                      micro_batches=64, ga_steps=2, layers=topo["layers"])


def job(args):
    vname, topo = args
    f, th = VAR[vname]
    spec = importlib.util.spec_from_file_location("cand", PROG)
    prog = importlib.util.module_from_spec(spec); spec.loader.exec_module(prog)
    rm = prog.schedule([r[:] for r in topo["delay_ms"]], [r[:] for r in topo["bandwidth_gbps"]], topo["pp"], topo["dp"],
                       lambda rm_: f(th, spec_of(topo, rm_)), 2000)
    return vname, topo["name"], [int(x) for x in rm]


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    topos = [t for s in ("train", "heldout") for t in T.topology_set(s)[0] if t["n"] >= 16]
    ref = json.load(open(os.path.join(ADRS, "reference.json")))
    jobs = [(v, t) for v in VAR for t in topos]
    with Pool(workers) as pool:
        res = pool.map(job, jobs, chunksize=1)
    found = {}
    for v, tn, rm in res:
        found.setdefault(tn, {})[v] = rm
    out = {"found": found, "eval": {}}
    for t in topos:
        tn = t["name"]; ev = {}
        for v, (f, th) in VAR.items():   # every found placement + paper_ga evaluated under every variant
            ev[v] = {src: f(th, spec_of(t, rm)) for src, rm in list(found[tn].items()) + [("paper_ga", ref[tn]["paper_ga"]["rank_map"])]}
        out["eval"][tn] = ev
    json.dump(out, open(os.path.join(HERE, "r2_reopt.json"), "w"), indent=1)
    import math
    gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))  # noqa
    print(f"{'variant (truth)':22s} {'regret of v3 choice (mean/max %)':>34s} {'score v3-choice':>16s} {'score own-choice':>17s}  per N (v3-choice score)")
    for v in VAR:
        reg, s_v3, s_own, byn = [], [], [], {}
        for t in topos:
            e = out["eval"][t["name"]][v]
            reg.append(100 * (e["v3"] / e[v] - 1))
            s_v3.append(e["paper_ga"] / e["v3"]); s_own.append(e["paper_ga"] / e[v])
            byn.setdefault(t["n"], []).append(e["paper_ga"] / e["v3"])
        print(f"{v:22s} {sum(reg) / len(reg):16.2f} / {max(reg):6.2f} {gm(s_v3):16.3f} {gm(s_own):17.3f}  "
              + " ".join(f"N{n}:{gm(x):.3f}" for n, x in sorted(byn.items())))
    print("\nper topology regret of the v3 choice under each variant (%):")
    print(f"{'topo':10s} " + " ".join(f"{v[:12]:>12s}" for v in VAR))
    for t in topos:
        e = out["eval"][t["name"]]
        print(f"{t['name']:10s} " + " ".join(f"{100 * (e[v]['v3'] / e[v][v] - 1):12.2f}" for v in VAR))
