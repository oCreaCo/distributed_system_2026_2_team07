"""Round 5: exact decomposition of v3.1's in-sample iteration error per run into forward phase, backward phase and the
rank-0 optimizer step (rank-0 iter = G (Tf + Tb) + opt0, Tf = last rank's forward, Tb = rank-0 bwd - (Tf - fwd0)).
Also the optimizer-step stagger: opt of the last pipeline rank - opt of rank 0 (= how much earlier stage S-1 finished bwd)."""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
from r5_resid import TH
import json
SS = R.SS
PH = json.load(open(os.path.join(R.ROOT, "sim", "scratch", "r5_phases.json")))
if os.environ.get("THETA_PH"):      # v3.1 refitted on the r5_steps phase targets (r5_cand v31_ph theta_all)
    TH = [0.0045, 0.0104, 0.0142, 0.0202, 0.0, 0.063, 13.5214, 0.0, 7.513, 0.9036, 0.0, 4.5, 14.0]
sel = sys.argv[1:] or None
print(f"{'tag':28s} S D  iter_err% = fwd + bwd + opt  | opt0 meas/pred  stagger(opt_last-opt0)")
agg = {}
for dd in R.DATA:
    sp = dd["spec"]; rk = dd["ranks"]; S = sp.pp
    if not rk or len(rk) < sp.pp * sp.dp: continue
    if sel and not any(s in dd["tag"] for s in sel): continue
    if dd["tag"] not in PH: continue
    Tf = float(np.mean(PH[dd["tag"]]["Tf"])); Tb = float(np.mean(PH[dd["tag"]]["Tb"]))
    it = sp.G * (Tf + Tb) + rk[0]["opt"]
    bd = SS.predict_breakdown(TH, sp)
    ef = 100 * sp.G * (bd["fwd"] - Tf) / it; eb = 100 * sp.G * (bd["bwd"] - Tb) / it; eo = 100 * (bd["opt"] - rk[0]["opt"]) / it
    stag = PH[dd["tag"]]["stagger"]
    print(f"{dd['tag']:28s} {S} {sp.dp}  {ef+eb+eo:+6.1f} = {ef:+5.1f} {eb:+5.1f} {eo:+5.1f} | {rk[0]['opt']:5.2f} {bd['opt']:5.2f}  {stag:+5.2f}")
    agg.setdefault((S, dd["topo"] == "notc"), []).append((ef, eb, eo))
for k, v in sorted(agg.items()):
    v = np.array(v); print("S", k[0], "notc" if k[1] else "tc", "mean fwd/bwd/opt err %", v.mean(0).round(2), "n", len(v))
