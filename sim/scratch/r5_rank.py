"""Round 5: big-N ranking of candidates vs the event model (218 placements r3_bigN + fresh sets), full models with own theta
(fit_two_stage on all 120 runs, target mode as in r5_cand). Also tau between each candidate and v3.1.
  python r5_rank.py [fresh set names...]"""
import os, sys, io, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import kendalltau
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ["b4.5"]
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import r5_cand as RC
    import r4_rank as RK
    import r4_rank_fresh as RF
H = RC.H; C = RC.C


def fitted(cand, mode):
    RC.retarget(mode)
    th0 = H.V1 + [0.9] + [e[1] for e in cand.get("extra", [])]
    with contextlib.redirect_stderr(io.StringIO()):
        th = H.fit_two_stage(cand, [dict(r) for r in H.RUNS], th0)
    RC.retarget("orig")
    return lambda sp, th=th, cand=cand: cand["pb"](th, sp)["iter"]


CANDS = {"v3.1": fitted(C.make31(), "orig"), "v3.1 ph": fitted(C.make31(), "ph"), "kc free ph": fitted(RC.F.kc(), "ph")}
for extra in os.environ.get("R5_EXTRA", "").split(","):
    if extra:
        CANDS[extra] = fitted(RC.VARIANTS[extra](), "ph")


def tau_vs(name_a, name_b):
    taus = []
    for t in RK.topos:
        P = RK.RR.placements(t["name"]); keys = sorted(set(P) & set(RK.ev[t["name"]]))
        a = [CANDS[name_a](RK.RR.spec_of(t, P[k])) for k in keys]; b = [CANDS[name_b](RK.RR.spec_of(t, P[k])) for k in keys]
        taus.append(kendalltau(a, b).statistic)
    return np.mean(taus), np.min(taus)


if __name__ == "__main__":
    for k, f in CANDS.items():
        RK.compare(f, k)
    for k in CANDS:
        if k != "v3.1":
            print("tau(%s, v3.1) on the 218 set: mean %.3f min %.3f" % ((k,) + tau_vs(k, "v3.1")))
    for nm in (ARGS or ["fresh2000_2009", "fresh2000_2009_n8_16"]):
        RF.evaluate(nm, CANDS)
