"""Round 10: evaluator caches under v3.2 without touching the default (as r8_build_dep.py):
  python r10_build_v32.py -> adrs/dtfm_placement/output/sim_v32/{theta,reference,baselines}.json from sim/theta_v32.json.
The v3.1 caches in adrs/dtfm_placement/ and sim/theta.json are hash-checked unchanged."""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ADRS = os.path.join(ROOT, "adrs", "dtfm_placement")
sys.path.insert(0, ADRS)
os.chdir(ADRS)
import reference as REF  # noqa
import baselines as BL  # noqa

h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
files = lambda: {f: h(os.path.join(ADRS, f)) for f in ("reference.json", "baselines.json")} | {"theta": h(os.path.join(ROOT, "sim", "theta.json"))}
before = files()
th = json.load(open(os.path.join(ROOT, "sim", "theta_v32.json")))
out = os.path.join(ADRS, "output", "sim_v32")
os.makedirs(out, exist_ok=True)
json.dump(th, open(os.path.join(out, "theta.json"), "w"), indent=1)
TH = list(th.values())
REF.load_theta = lambda: list(TH)
REF.CACHE = os.path.join(out, "reference.json")
BL.CACHE = os.path.join(out, "baselines.json")
REF.build()
BL.build()
print("v3.1 caches unchanged:", before == files(), before)
