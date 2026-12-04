"""Round 5: measured forward vs backward phase per run (from per-rank logs) vs v3.1.
Tf = fwd of the last pipeline rank of replica 0 (forward ends there); Tb = rank 0 bwd - (Tf_last - Tf_0) (rank 0's logged
bwd includes the wait for the last stage's forward). Prints Tf, Tb measured / v3.1 and the compute-only reference."""
import json, os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
from r5_resid import phase_rows, TH
SS = R.SS
rows = []
for dd in R.DATA:
    sp = dd["spec"]; rk = dd["ranks"]; S = sp.pp
    if not rk or len(rk) < S: continue
    Tf = max(rk[r]["fwd"] for r in range(S)); Tb = rk[0]["bwd"] - (Tf - rk[0]["fwd"])
    bd = SS.predict_breakdown(TH, sp)
    if sp.delay is None:
        prs = None
    else:
        prs = phase_rows(sp, TH)
    f_layer, b_layer, f_emb, b_emb = TH[:4]
    cf = f_layer * sp.layers; cb = b_layer * sp.layers
    rows.append((dd["tag"], dd["group"], S, sp.dp, Tf, Tb, bd["fwd"], bd["bwd"], sp.M * cf, sp.M * cb,
                 prs[0]["bind"] + "/" + prs[1]["bind"] if prs else "notc", rk[0]["opt"], bd["opt"]))
print(f"{'tag':34s} S D | Tf meas pred | Tb meas pred | Tb-Tf meas pred | M*cf M*cb | opt meas pred | bind")
for r in sorted(rows, key=lambda r: (r[2], r[1])):
    t, g, S, D, tf, tb, pf, pb, mcf, mcb, bind, om, op = r
    print(f"{t:34s} {S} {D} | {tf:6.2f} {pf:6.2f} | {tb:6.2f} {pb:6.2f} | {tb-tf:6.2f} {pb-pf:6.2f} | {mcf:5.2f} {mcb:5.2f} | {om:5.2f} {op:5.2f} | {bind}")
