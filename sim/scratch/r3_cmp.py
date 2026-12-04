"""Per-run LOTO errors: v3 vs event model (b4.5): single-long-hop runs (open c), direction pairs (open b), PP8."""
import sys, os, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
import harness as H, r3_iter as RI
SS = H.SS
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    v3 = dict(name="v3", pb=SS.predict_breakdown, extra=[("hop_lat", 0.5, 0, 3)])
    m3, r3 = H.loto(v3, verbose=False)
    mev, rev = RI.loto(RI.make(sys.argv[1] if len(sys.argv) > 1 else "b4.5"))
E3 = {r["tag"]: r["loo"] / r["measured"] - 1 for r in r3 if "loo" in r}
EE = {r["tag"]: r["loo"] / r["measured"] - 1 for r in rev if "loo" in r}
meas = {r["tag"]: r["measured"] for r in r3}
json.dump({"v3": E3, "ev": EE}, open(os.path.join(RI.HERE, "r3_cmp.json"), "w"))
single = ["T4_identity", "T4_paper", "T4_sim", "T5_paper", "T5_identity", "adrs_N8_s100_dtfm", "adrs_N8_s102_dtfm",
          "adrs_N8_s101_adaevolve", "adrs_N8_s101_evox", "p4d2_c2s323_median", "T1_simbest", "T1_dplocal", "p4d2_c2s305_worst"]
print("single long-latency hop runs (implied lambda 1.7-3 under v3): LOTO error v3 / event")
for t in single:
    if t in E3: print(f"  {t:24s} {100*E3[t]:+6.1f} {100*EE[t]:+6.1f}")
print("mean |err| v3 %.1f event %.1f; mean err v3 %+.1f event %+.1f" % tuple(100 * x for x in (
    np.mean([abs(E3[t]) for t in single if t in E3]), np.mean([abs(EE[t]) for t in single if t in E3]),
    np.mean([E3[t] for t in single if t in E3]), np.mean([EE[t] for t in single if t in E3]))))
print("direction pairs: measured rev/best vs predicted (LOTO)")
for g in ("p4d2_c2s305", "p4d2_c2s323", "p8_c2s305", "p8_c2s323", "p2d4_c2s305", "p2d4_c2s323"):
    b, r = g + "_best", g + "_bestrev"
    mr = meas[r] / meas[b]
    p3 = (1 + E3[r]) * meas[r] / ((1 + E3[b]) * meas[b]); pe = (1 + EE[r]) * meas[r] / ((1 + EE[b]) * meas[b])
    print(f"  {g:14s} meas {mr:.3f} v3 {p3:.3f} event {pe:.3f}")
print("PP8 runs: LOTO error v3 / event")
for t in sorted(E3):
    if t.startswith("p8"): print(f"  {t:24s} {100*E3[t]:+6.1f} {100*EE[t]:+6.1f}")
