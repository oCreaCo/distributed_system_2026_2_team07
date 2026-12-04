"""Round 6: start-point band of the big-N ranking vs the event model (218 placements), v3.1 with rank0 / phase targets.
Fits with stepsim.fit_two_stage (as fit.py) from the r5_cand.band start points."""
import os, sys, io, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ["b4.5"]
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import r4_rank as RK
    import r4_rank_fresh as RF
    import harness as H
SS = RK.SS
for targets in ("rank0", "phase"):
    with contextlib.redirect_stdout(io.StringIO()):
        runs = H.FIT.load(targets)
    cands = {}
    for W, e, beta in ((4.0, 0.9, 0.1), (8.0, 0.9, 0.1), (12.0, 0.9, 0.1), (8.0, 0.7, 0.1), (8.0, 0.9, 0.5)):
        th0 = list(H.V1); th0[8], th0[5] = W, beta
        th = SS.fit_two_stage([r["spec"] for r in runs], [r["measured"] for r in runs], [r["breakdown"] for r in runs],
                              [r["topology"] == "notc" for r in runs], theta0=th0 + [e, 0.0, 4.5, 14.0])
        cands[f"v3.1 {targets} W{W} e{e} b{beta}"] = lambda sp, th=th: SS.predict(th, sp)
    for k, f in cands.items():
        RK.compare(f, k)
    RF.evaluate("fresh2000_2009_n8_16", cands)
