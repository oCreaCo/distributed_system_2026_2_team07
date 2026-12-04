"""Round 3 data loader: per run, per replica hop list (one-way delay s, nominal bw B/s) and per-rank phases."""
import json, os, sys, io, contextlib
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
with contextlib.redirect_stdout(io.StringIO()):
    import fit as FIT, stepsim as SS
SUMM = json.load(open(os.path.join(ROOT, "A100_results", "summary.json")))
TH = json.load(open(os.path.join(ROOT, "sim", "theta_v3.json")))
RUNS = FIT.load()

def hops(sp, d):
    out = []
    for s in range(sp.pp - 1):
        a, b = sp.pod[(s, d)], sp.pod[(s + 1, d)]
        if sp.delay is None:
            out.append((0.0, 10e9 / 8))
        else:
            out.append((sp.delay[a, b] / 1e3, sp.bw[a, b] * 1e9 / 8))
    return out

def ranks(tag):
    r = SUMM.get(tag, {}).get("ranks", {})
    return {int(k): v for k, v in r.items()}

DATA = []
for r in RUNS:
    sp = r["spec"]
    DATA.append(dict(tag=r["tag"], topo=r["topology"], group=r.get("group", r["topology"] + f"/pp{sp.pp}dp{sp.dp}"),
                     S=sp.pp, D=sp.dp, M=sp.M, G=sp.G, L=sp.layers, spec=sp, meas=r["measured"],
                     reps=[hops(sp, d) for d in range(sp.dp)], ranks=ranks(r["tag"])))
