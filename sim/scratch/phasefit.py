"""Scratch: fit candidate per-micro-batch pipeline-period formulas to measured forward phase (last stage rank,
slowest replica) per run. Reports MAPE by PP degree. Purely diagnostic (in-sample)."""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import fit as FIT, stepsim as SS
summ = json.load(open(os.path.join(ROOT, "A100_results", "summary.json")))
runs = FIT.load()
ACT = SS.ACT_BYTES
data = []
for r in runs:
    sp = r["spec"]; S = sp.pp
    if sp.delay is None or r["tag"] not in summ: continue
    ranks = summ[r["tag"]]["ranks"]
    reps = []
    for d in range(sp.dp):
        f = ranks.get(str(d * S + S - 1), {}).get("fwd")
        b = ranks.get(str(d * S), {}).get("bwd")
        hops = [(sp.delay[sp.pod[(s, d)], sp.pod[(s + 1, d)]] / 1e3, ACT / (sp.bw[sp.pod[(s, d)], sp.pod[(s + 1, d)]] * 1e9 / 8))
                for s in range(S - 1)]
        reps.append((f, b, np.array(hops)))
    if any(x[0] is None for x in reps): continue
    data.append(dict(tag=r["tag"], S=S, dp=sp.dp, M=sp.M, layers=sp.layers, reps=reps,
                     f=max(x[0] for x in reps) / (sp.M + S - 1)))

def per(form, th, d):
    out = []
    for f, b, h in d["reps"]:
        l, x = h[:, 0], h[:, 1]
        out.append(form(th, l, x, d))
    return max(out)

FORMS = {
 "max(l+x)+c": (lambda th, l, x, d: np.max(th[0] * l + x) + th[1], [1, 0.01]),
 "max(al+x)+c": (lambda th, l, x, d: np.max(th[0] * l + x) + th[1], [2, 0.01]),
 "max(al+x)+k*sum_l+c": (lambda th, l, x, d: np.max(th[0] * l + x) + th[1] * l.sum() + th[2], [1, 0.1, 0.01]),
 "stage max+k*min": (lambda th, l, x, d: max(
     [max(a, b) + th[1] * min(a, b) for a, b in zip(np.r_[0, th[0] * l + x], np.r_[th[0] * l + x, 0])]) + th[2], [1, 0.5, 0.01]),
 "max(al+x)+k*(sum(al+x)-max)+c": (lambda th, l, x, d: np.max(th[0] * l + x) + th[1] * (np.sum(th[0] * l + x) - np.max(th[0] * l + x)) + th[2], [1, 0.1, 0.01]),
 "max(al+x)+k*(S-1)*max l": (lambda th, l, x, d: np.max(th[0] * l + x) + th[1] * (len(l)) * l.max() + th[2], [1, 0.1, 0.01]),
}
which = sys.argv[1:] or list(FORMS)
for name in which:
    form, th0 = FORMS[name]
    fixed_a1 = name == "max(l+x)+c"
    def res(th):
        t = ([1.0] + list(th[1:])) if fixed_a1 else th
        return [(per(form, t, d) - d["f"]) / d["f"] for d in data]
    sol = least_squares(res, th0, bounds=([0] * len(th0), [10] * len(th0)))
    e = np.abs(np.array(res(sol.x)))
    byS = {S: 100 * e[[d["S"] == S for d in data]].mean() for S in (2, 4, 8)}
    print(f"{name:34s} th={np.round(sol.x, 4)} MAPE {100*e.mean():.1f}%  PP2 {byS[2]:.1f} PP4 {byS[4]:.1f} PP8 {byS[8]:.1f}")
    if os.environ.get("V"):
        t = ([1.0] + list(sol.x[1:])) if fixed_a1 else sol.x
        for d in data:
            p = per(form, t, d)
            print(f"   {d['tag']:28s} meas {d['f']:.3f} pred {p:.3f} {100*(p/d['f']-1):+.0f}%")
