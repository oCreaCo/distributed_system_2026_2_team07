"""Scratch LOTO harness: same procedure as sim/compare_versions.py (fit_two_stage on all -> start point, then per held-out
topology refit from it) for candidate models with extra parameters. A candidate = dict(name, pb=predict_breakdown(theta, spec),
extra=[(name, init, lo, hi)], compute_extra=[...indices into extra that belong to stage 1 (notc)])."""
import itertools, json, os, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import fit as FIT, stepsim as SS  # noqa

BASE_LO = [0, 0, 0, 0, 0, 0, 0, 0, 0.5, 0.3]
BASE_HI = [1, 1, 1, 1, 1, 3, 100, 5, 1000, 1.0]
V1 = list(json.load(open(os.path.join(ROOT, "adrs", "dtfm_placement", "output", "sim_v1", "theta.json"))).values())[:9]
RUNS = FIT.load()


def residual_terms(pb, th, spec, m, bd, wbd=0.5):
    pr = pb(th, spec)
    out = [(pr["iter"] - m) / m]
    for k in ("fwd", "bwd", "opt"):
        if bd.get(k):
            out.append(wbd * (pr[k] - bd[k]) / bd[k])
    return out


def fit_two_stage(cand, runs, theta0):
    pb = cand["pb"]; ne = len(cand.get("extra", []))
    lo = BASE_LO + [e[2] for e in cand.get("extra", [])]
    hi = BASE_HI + [e[3] for e in cand.get("extra", [])]
    theta = list(theta0)
    cidx = list(SS.COMPUTE_IDX) + [10 + i for i in cand.get("compute_extra", [])]
    nidx = [i for i in cand.get("net_idx", SS.NET_IDX) if i < 10] + [10 + i for i in range(ne) if i not in cand.get("compute_extra", [])]
    nidx = [i for i in nidx if i not in cand.get("frozen", [])]
    wbd = cand.get("wbd", 0.5)

    def sub_fit(idxs, rs):
        def r(x):
            th = list(theta)
            for i, v in zip(idxs, x):
                th[i] = v
            return [v for q in rs for v in residual_terms(pb, th, q["spec"], q["measured"], q["breakdown"], wbd)]
        x0 = np.clip([theta[i] for i in idxs], [lo[i] for i in idxs], [hi[i] for i in idxs])
        res = least_squares(r, x0, bounds=([lo[i] for i in idxs], [hi[i] for i in idxs]), x_scale="jac")
        for i, v in zip(idxs, res.x):
            theta[i] = float(v)
    sub_fit(cidx, [q for q in runs if q["topology"] == "notc"])
    sub_fit(nidx, runs)
    return theta


def metrics(runs, key="loo"):
    ev = [r for r in runs if r["topology"] != "notc"]
    mape = lambda f: 100 * float(np.mean([abs(r[key] / r["measured"] - 1) for r in ev if f(r)]))  # noqa
    groups = {}
    for r in ev:
        groups.setdefault(r.get("group", r["topology"]), []).append(r)
    agree = tot = 0; regrets, rhos, misses = [], [], {}
    for g, rs in groups.items():
        if len(rs) < 3:
            continue
        p = np.array([r[key] for r in rs]); m = np.array([r["measured"] for r in rs])
        rhos.append(spearmanr(p, m).statistic)
        regrets.append(m[int(np.argmin(p))] / m.min() - 1)
        if regrets[-1] > 0.02:
            misses[g] = round(100 * regrets[-1], 1)
        for i, j in itertools.combinations(range(len(rs)), 2):
            if abs(m[i] - m[j]) / min(m[i], m[j]) < 0.01:
                continue
            tot += 1; agree += (p[i] < p[j]) == (m[i] < m[j])
    return dict(mape_all=mape(lambda r: True), mape_1103=mape(lambda r: "group" not in r),
                mape_1115=mape(lambda r: "group" in r), mape_pp8=mape(lambda r: r["spec"].pp == 8),
                mape_pp4=mape(lambda r: r["spec"].pp == 4), mape_pp2=mape(lambda r: r["spec"].pp == 2),
                pairs=agree, pairs_tot=tot, spearman=float(np.mean(rhos)), regret_mean=100 * float(np.mean(regrets)),
                regret_max=100 * float(np.max(regrets)), misses=misses)


def loto(cand, start="all", verbose=True):
    runs = [dict(r) for r in RUNS]
    th0 = V1 + [0.9] + [e[1] for e in cand.get("extra", [])]
    th_all = fit_two_stage(cand, runs, th0)
    for t in sorted({r["topology"] for r in runs} - {"notc"}):
        th = fit_two_stage(cand, [r for r in runs if r["topology"] != t], th_all if start == "all" else th0)
        for r in runs:
            if r["topology"] == t:
                r["loo"] = cand["pb"](th, r["spec"])["iter"]
    m = metrics(runs)
    m["theta_all"] = th_all
    if verbose:
        print(fmt(cand["name"], m))
    return m, runs


def fmt(name, o):
    return (f"{name:28s} MAPE {o['mape_all']:4.1f} (03 {o['mape_1103']:4.1f}, 15 {o['mape_1115']:4.1f}, PP8 {o['mape_pp8']:4.1f}, "
            f"PP4 {o['mape_pp4']:4.1f}, PP2 {o['mape_pp2']:4.1f}) pairs {o['pairs']}/{o['pairs_tot']} rho {o['spearman']:.3f} "
            f"regret {o['regret_mean']:.2f}/{o['regret_max']:.2f} {o['misses']}")


V2 = dict(name="v2", pb=SS.predict_breakdown)

if __name__ == "__main__":
    loto(V2)
