"""Round 8: theta file and evaluator caches of the deployment variant (v3.1 with opt_per_gparam = uncontended rate).
  python r8_build_dep.py RATE   -> sim/theta_v31_deploy.json, adrs/dtfm_placement/output/sim_v31_deploy/{theta,
                                   reference,baselines}.json. Same code as reference.py / baselines.py (paper_ga re-run,
                                   random-best, N8 optimum, ga_sim, greedy) with load_theta and CACHE redirected; the
                                   v3.1 caches in adrs/dtfm_placement/ are not touched (checked by hash before / after)."""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ADRS = os.path.join(ROOT, "adrs", "dtfm_placement")
sys.path.insert(0, ADRS)
os.chdir(ADRS)
import reference as REF  # noqa
import baselines as BL  # noqa

rate = float(sys.argv[1])
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
before = {f: h(os.path.join(ADRS, f)) for f in ("reference.json", "baselines.json")} | {"theta": h(os.path.join(ROOT, "sim", "theta.json"))}
th = json.load(open(os.path.join(ROOT, "sim", "theta.json")))
th["opt_per_gparam"] = rate
out = os.path.join(ADRS, "output", "sim_v31_deploy")
os.makedirs(out, exist_ok=True)
for p in (os.path.join(ROOT, "sim", "theta_v31_deploy.json"), os.path.join(out, "theta.json")):
    json.dump(th, open(p, "w"), indent=1)
TH = list(th.values())
REF.load_theta = lambda: list(TH)
REF.CACHE = os.path.join(out, "reference.json")
BL.CACHE = os.path.join(out, "baselines.json")
if "--baselines-only" not in sys.argv:
    REF.build()
BL.build()
after = {f: h(os.path.join(ADRS, f)) for f in ("reference.json", "baselines.json")} | {"theta": h(os.path.join(ROOT, "sim", "theta.json"))}
print("v3.1 caches unchanged:", before == after, before)
