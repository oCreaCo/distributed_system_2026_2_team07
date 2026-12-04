"""v3.1 vs event model at big N (218 placements, r3_bigN.json) and on fresh topologies (r4_rep_*). Pipeline-only
comparison (same DP/opt as the event: TH_EV) and full v3.1 with its own theta."""
import os, sys, io, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ["b4.5"]
with contextlib.redirect_stderr(io.StringIO()):
    import r4_cand as C
import r4_rank as RK
import r4_rank_fresh as RF
H = C.H; SS = H.SS
TH3 = list(RK.TH.values())
c31 = C.make31()
with contextlib.redirect_stderr(io.StringIO()):
    th31 = H.fit_two_stage(c31, [dict(r) for r in H.RUNS], H.V1 + [0.9, 4.5, 14.0])
print("v3.1 theta_all", np.round(th31, 4).tolist())
TE = RK.RB.TH_EV


def pipe_only(sp):
    th = list(th31); th[5], th[6], th[7], th[8], th[9] = TE[5], TE[6], TE[7], TE[8], TE[9]
    return c31["pb"](th, sp)["iter"]


full = lambda sp: c31["pb"](th31, sp)["iter"]
v3 = lambda sp: SS.predict(TH3, sp)
for lab, f in (("v3", v3), ("v3.1 pipeline (event DP/opt)", pipe_only), ("v3.1 full (own theta)", full)):
    RK.compare(f, lab)
for nm in (ARGS or ["fresh1000_1009", "fresh1000_1009_n8_16"]):
    RF.evaluate(nm, {"v3": v3, "v3.1 pipeline": pipe_only, "v3.1 full": full})
