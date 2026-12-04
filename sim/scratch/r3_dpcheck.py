"""Which part drives the v3 vs event disagreement at N32 / N64? Pipeline-only and DP-only timing comparison."""
import json, os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import kendalltau
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import r2_rank as RR
SS = RR.SS; T = RR.T
ev = json.load(open("r3_bigN.json"))
TH = list(json.load(open(os.path.join(RR.H.ROOT, "sim", "theta_v3.json"))).values())
topos = [t for s in ("train", "heldout") for t in T.topology_set(s)[0] if t["n"] >= 32]
share = []; taus = []
for t in topos:
    P = RR.placements(t["name"])
    ks = [k for k in P if k in ev[t["name"]]]
    bd = {k: SS.predict_breakdown(TH, RR.spec_of(t, P[k])) for k in ks}
    pipe = [2 * (bd[k]["fwd"] + bd[k]["bwd"]) for k in ks]; opt = [bd[k]["opt"] for k in ks]
    share.append(np.mean(opt) / np.mean([bd[k]["iter"] for k in ks]))
    taus.append((kendalltau([bd[k]["iter"] for k in ks], [ev[t["name"]][k] for k in ks]).statistic,
                 kendalltau(pipe, [ev[t["name"]][k] for k in ks]).statistic, kendalltau(opt, [ev[t["name"]][k] for k in ks]).statistic,
                 np.std(np.log(pipe)), np.std(np.log(opt))))
for t, s, x in zip(topos, share, taus):
    print(f"{t['name']:9s} v3 opt share {s:.2f}  tau(v3 total, ev) {x[0]:.2f}  tau(v3 pipe only, ev) {x[1]:.2f}  tau(v3 opt only, ev) {x[2]:.2f}  sd log pipe {x[3]:.2f} opt {x[4]:.2f}")
