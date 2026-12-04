"""Round 6: big-N ranking vs the event model (218 placements of r3_bigN + fresh sets) for the stored theta files
(rank0 = before, phase = fit.py --targets phase), and Kendall tau of each against uncorrected v3.1 (sim/theta.json at HEAD).
  python r6_rank.py [fresh set names...]"""
import os, sys, io, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import kendalltau
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ["b4.5"]
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import r4_rank as RK
    import r4_rank_fresh as RF
SS = RK.SS
SIM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = {"v3.1 rank0": "theta_v31_rank0.json", "v3.1 phase": "theta_v31_phase.json", "v3 rank0": "theta_v3.json",
         "v3 phase": "theta_v3_phase.json", "v2 rank0": "../adrs/dtfm_placement/output/sim_v2/theta.json",
         "v2 phase": "theta_v2_phase.json"}
if not os.path.exists(os.path.join(SIM, FILES["v3.1 rank0"])):
    FILES["v3.1 rank0"] = "theta.json"
TH = {k: list(json.load(open(os.path.join(SIM, f))).values()) for k, f in FILES.items()}
CANDS = {k: (lambda sp, th=th: SS.predict(th, sp)) for k, th in TH.items()}


def tau_vs(a, b):
    taus = []
    for t in RK.topos:
        P = RK.RR.placements(t["name"]); keys = sorted(set(P) & set(RK.ev[t["name"]]))
        taus.append(kendalltau([CANDS[a](RK.RR.spec_of(t, P[k])) for k in keys],
                               [CANDS[b](RK.RR.spec_of(t, P[k])) for k in keys]).statistic)
    return np.mean(taus), np.min(taus)


if __name__ == "__main__":
    print({k: FILES[k] for k in FILES})
    for k, f in CANDS.items():
        RK.compare(f, k)
    for k in CANDS:
        if k != "v3.1 rank0":
            print("tau(%s, v3.1 rank0) on the 218 set: mean %.3f min %.3f" % ((k,) + tau_vs(k, "v3.1 rank0")))
    for nm in (ARGS or ["fresh1000_1009", "fresh1000_1009_n8_16", "fresh2000_2009", "fresh2000_2009_n8_16"]):
        RF.evaluate(nm, CANDS)
