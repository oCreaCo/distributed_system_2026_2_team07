"""Ranking vs the event model on fresh generated topologies (r4_rep_<name>.json): event iteration = G (max_d T_F + max_d T_B)
+ DP/opt (v3 DP chain, event fit theta). Candidates: v3 (theta.json, its own DP/opt) and a pipeline model + same DP/opt."""
import os, sys, json, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import kendalltau
import r4_an as R
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1] + ['b4.5']
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import r4_rank as RK
SS = RK.SS; RR = RK.RR


def load(name):
    D = json.load(open(os.path.join(R.HERE, f"r4_rep_{name}.json")))
    out = {}
    for tn, P in D["res"].items():
        t = D["topos"][tn]
        for k, reps in P.items():
            rm = None
            sp = None
            Tf = max(max(v["finF"]) for v in reps.values()); Tb = max(max(v["finB"]) for v in reps.values())
            out.setdefault(tn, {})[k] = (t, Tf, Tb)
    return D, out


def placements_of(D, tn):
    import r4_data as RD
    return RD.fresh_placements(D["topos"][tn], seed=hash(tn) % 1000)


def evaluate(name, cands):
    D, out = load(name)
    res = {c: dict(tau=[], same=0, reg=[], mape=[]) for c in cands}
    for tn, P in out.items():
        t = D["topos"][tn]
        PL = {}
        for k, reps in D["res"][tn].items():      # rank map from the stored per-replica pods
            rm = [0] * t["n"]
            for d, v in reps.items():
                for s_, pod in enumerate(v["pods"]):
                    rm[pod] = int(d) * t["pp"] + s_
            PL[k] = rm
        keys = sorted(P)
        specs = {k: RR.spec_of(t, PL[k]) for k in keys}
        ev = {k: specs[k].G * (P[k][1] + P[k][2]) + RK.dpopt(specs[k], RK.RB.TH_EV) for k in keys}
        ke = min(keys, key=ev.get)
        for c, f in cands.items():
            p = {k: f(specs[k]) for k in keys}
            res[c]["tau"].append(kendalltau([p[k] for k in keys], [ev[k] for k in keys]).statistic)
            kp = min(keys, key=p.get); res[c]["same"] += kp == ke
            res[c]["reg"].append(100 * (ev[kp] / ev[ke] - 1)); res[c]["mape"] += [abs(p[k] / ev[k] - 1) for k in keys]
    n = len(out)
    for c, r in res.items():
        print(f"{name}: {c:30s} tau mean {np.mean(r['tau']):.3f} min {np.min(r['tau']):.3f} top-1 {r['same']}/{n} regret mean {np.mean(r['reg']):.2f} max {np.max(r['reg']):.2f} MAPE {100*np.mean(r['mape']):.1f}")
    return res


if __name__ == "__main__":
    TH3 = list(R.TH.values())
    evaluate(ARGS[0], {"v3": lambda sp: SS.predict(TH3, sp), "local": RK.cand_iter})
