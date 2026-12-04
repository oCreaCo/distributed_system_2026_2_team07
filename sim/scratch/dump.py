"""Scratch: per-run pipeline-hop details vs measured phase times (v2 theta)."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import fit as FIT, stepsim as SS
th = list(json.load(open(os.path.join(ROOT, "sim", "theta.json"))).values())
summ = json.load(open(os.path.join(ROOT, "A100_results", "summary.json")))
runs = FIT.load()
sel = sys.argv[1] if len(sys.argv) > 1 else ""
for r in runs:
    if sel not in r["tag"] and sel not in r["topology"]: continue
    sp = r["spec"]; S = sp.pp
    if sp.delay is None: continue
    pr = SS.predict_breakdown(th, sp)
    slots = sp.M + S - 1
    bd = r["breakdown"]
    hops = []
    for d in range(sp.dp):
        h = []
        for s in range(S - 1):
            a, b = sp.pod[(s, d)], sp.pod[(s + 1, d)]
            h.append(f"{sp.delay[a,b]:.0f}/{sp.bw[a,b]:.2f}")
        hops.append(" ".join(h))
    m = r["measured"]
    print(f"{r['tag']:26s} pp{S}dp{sp.dp} meas {m:6.1f} v2 {pr['iter']:6.1f} ({100*(pr['iter']/m-1):+5.1f}%) "
          f"fwd/slot m {bd.get('fwd',0)/slots:.3f} p {pr['fwd']/slots:.3f} bwd/slot m {bd.get('bwd',0)/slots:.3f} p {pr['bwd']/slots:.3f} "
          f"opt m {bd.get('opt') or 0:5.1f} p {pr['opt']:5.1f} | " + " || ".join(hops))
