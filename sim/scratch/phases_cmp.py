"""Scratch: per-run phase comparison (theta fitted on all runs) for v2 and a candidate.
measured: F = max over ranks fwd, B = max over ranks bwd (per GA step), O = iter - 2(F+B)? and rank0 opt."""
import sys, json, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import cands2 as C2, harness as H
summ = json.load(open(os.path.join(H.ROOT, "A100_results", "summary.json")))
c = eval(sys.argv[1]); sel = sys.argv[2] if len(sys.argv) > 2 else ""
th_v2 = H.fit_two_stage(H.V2, H.RUNS, H.V1 + [0.9])
th_c = H.fit_two_stage(c, H.RUNS, H.V1 + [0.9] + [e[1] for e in c["extra"]])
for r in H.RUNS:
    if sel not in r["tag"] or r["topology"] == "notc": continue
    rk = summ.get(r["tag"], {}).get("ranks", {})
    F = max(v["fwd"] for v in rk.values()); B = max(v["bwd"] for v in rk.values()); O = rk["0"]["opt"]
    a = H.SS.predict_breakdown(th_v2, r["spec"]); b = c["pb"](th_c, r["spec"])
    print(f"{r['tag']:26s} iter {r['measured']:6.1f} v2 {a['iter']:6.1f} c {b['iter']:6.1f} | F {F:5.1f} v2 {a['fwd']:5.1f} c {b['fwd']:5.1f} | B {B:5.1f} v2 {a['bwd']:5.1f} c {b['bwd']:5.1f} | O {O:5.1f} v2 {a['opt']:5.1f} c {b['opt']:5.1f}")
