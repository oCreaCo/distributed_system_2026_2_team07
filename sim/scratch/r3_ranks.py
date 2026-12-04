"""Per-rank phase targets (item 2): measured per-rank fwd / bwd (tidy_profiling: GPU-complete; bwd includes the barrier
wait after the slowest forward) vs the event model (b4.5, cached) and v3 (rank-independent (M+S-1)*P)."""
import json, os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
SS = R.SS
ev = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r3_iter_b4.5.json")))
TH = list(R.TH.values())
rows = {"fwd": {"ev": [], "v3": []}, "bwd": {"ev": [], "v3": []}, "spread": {"ev": [], "meas": []}}
byS = {}
for d in R.DATA:
    if d["tag"] not in ev or not d["ranks"]: continue
    S, D = d["S"], d["D"]
    e = ev[d["tag"]]; Tf = e["Tf"]
    bd = SS.predict_breakdown(TH, d["spec"])
    for rk, v in d["ranks"].items():
        rep, s = rk // S, rk % S
        if rep >= D: continue
        pf = e["finF"][rep][s]; pb = (Tf - pf) + e["finB"][rep][s]
        for k, p, q in (("fwd", pf, bd["fwd"]), ("bwd", pb, bd["bwd"])):
            rows[k]["ev"].append(p / v[k] - 1); rows[k]["v3"].append(q / v[k] - 1)
            byS.setdefault((k, S), {"ev": [], "v3": []}); byS[(k, S)]["ev"].append(abs(p / v[k] - 1)); byS[(k, S)]["v3"].append(abs(q / v[k] - 1))
    # spread of fwd end across ranks of the slowest replica (last - first) relative to the phase
    meas_f = [d["ranks"][r]["fwd"] for r in range(S) if r in d["ranks"]]
    if len(meas_f) == S and S >= 4:
        rows["spread"]["meas"].append((meas_f[-1] - meas_f[0]) / meas_f[-1])
        rows["spread"]["ev"].append((e["finF"][0][-1] - e["finF"][0][0]) / e["finF"][0][-1])
for k in ("fwd", "bwd"):
    print(f"{k}: per-rank MAPE event {100*np.mean(np.abs(rows[k]['ev'])):.1f}% (bias {100*np.mean(rows[k]['ev']):+.1f}) | "
          f"v3 {100*np.mean(np.abs(rows[k]['v3'])):.1f}% (bias {100*np.mean(rows[k]['v3']):+.1f})  n={len(rows[k]['ev'])}")
    for S in (2, 4, 8):
        if (k, S) in byS: print(f"    PP{S}: event {100*np.mean(byS[(k,S)]['ev']):.1f}  v3 {100*np.mean(byS[(k,S)]['v3']):.1f}")
print("fwd end spread first->last stage / phase (replica 0, S>=4): measured median %.3f, event median %.3f, corr %.2f" % (
    np.median(rows["spread"]["meas"]), np.median(rows["spread"]["ev"]), np.corrcoef(rows["spread"]["meas"], rows["spread"]["ev"])[0, 1]))
