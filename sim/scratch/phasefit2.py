"""Scratch: phase-level fits (forward per-slot, slowest replica) with compute and TCP window.
th layout per form. Diagnostic only (in-sample)."""
import json, os, sys
import numpy as np
from scipy.optimize import least_squares
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import fit as FIT, stepsim as SS
TH = json.load(open(os.path.join(ROOT, "sim", "theta.json")))
summ = json.load(open(os.path.join(ROOT, "A100_results", "summary.json")))
runs = FIT.load()
ACT = SS.ACT_BYTES
PH = os.environ.get("PH", "f")
data = []
for r in runs:
    sp = r["spec"]; S = sp.pp
    if sp.delay is None or r["tag"] not in summ: continue
    ranks = summ[r["tag"]]["ranks"]
    reps = []
    for d in range(sp.dp):
        f = ranks.get(str(d * S + S - 1), {}).get("fwd")
        b = ranks.get(str(d * S), {}).get("bwd")
        hops = np.array([(sp.delay[sp.pod[(s, d)], sp.pod[(s + 1, d)]] / 1e3, sp.bw[sp.pod[(s, d)], sp.pod[(s + 1, d)]] * 1e9 / 8)
                for s in range(S - 1)])
        reps.append((f, b, hops))
    if any(x[0] is None for x in reps): continue
    L = sp.layers
    cf = TH["f_layer"] * L + TH["f_emb"]; cb = TH["b_layer"] * L + TH["b_emb"]
    meas = max(x[0] for x in reps) if PH == "f" else max(x[0] + x[1] for x in reps)
    data.append(dict(tag=r["tag"], S=S, dp=sp.dp, reps=reps, c=cf if PH == "f" else cf + cb,
                     m=meas / (sp.M + S - 1)))

def xeff(l, bw, W):
    return ACT / np.minimum(bw, W * 1e6 / (2 * l + 1e-9))

def F_v2(th, l, bw, c):          # W, c0
    return max(c, np.max(l + xeff(l, bw, th[0]))) + th[1]
def F_hopsum(th, l, bw, c):      # W, lam_max, lam_rest, c0
    x = xeff(l, bw, th[0]); i = np.argmax(x + l)
    return max(c, x[i]) + th[1] * l[i] + th[2] * (l.sum() - l[i]) + th[3]
def F_hopsum1(th, l, bw, c):     # W, lam, c0 : max(c, xmax) + lam*sum l
    return max(c, np.max(xeff(l, bw, th[0]))) + th[1] * l.sum() + th[2]
def F_hopsum2(th, l, bw, c):     # W, a, lam, c0 : max(c, max(a l + x)) + lam*sum l
    return max(c, np.max(th[1] * l + xeff(l, bw, th[0]))) + th[2] * l.sum() + th[3]
def F_stage(th, l, bw, c):       # W, a, k, c0: stage max(in,out)+k min(in,out)
    t = th[1] * l + xeff(l, bw, th[0])
    a = np.r_[0, t]; b = np.r_[t, 0]
    return max(c, np.max(np.maximum(a, b) + th[2] * np.minimum(a, b))) + th[3]
def F_sumall(th, l, bw, c):      # W, a, k, c0: max link + k*sum of other link times
    t = th[1] * l + xeff(l, bw, th[0])
    return max(c, t.max()) + th[2] * (t.sum() - t.max()) + th[3]

FORMS = {"v2": (F_v2, [10, 0.0]), "hopsum": (F_hopsum, [10, 1, 0.3, 0.0]), "hopsum1": (F_hopsum1, [10, 0.5, 0.0]),
         "hopsum2": (F_hopsum2, [10, 1, 0.3, 0.0]), "stage": (F_stage, [10, 1, 0.3, 0.0]), "sumall": (F_sumall, [10, 1, 0.1, 0.0])}

def pred(F, th, d):
    return max(F(th, h[:, 0], h[:, 1], d["c"]) for f, b, h in d["reps"])

for name in (sys.argv[1:] or FORMS):
    F, th0 = FORMS[name]
    res = lambda th: [(pred(F, th, d) - d["m"]) / d["m"] for d in data]
    sol = least_squares(res, th0, bounds=([0.5] + [0] * (len(th0) - 2) + [-0.1], [1000] + [10] * (len(th0) - 2) + [0.1]))
    e = np.abs(np.array(res(sol.x)))
    byS = {S: 100 * e[[d["S"] == S for d in data]].mean() for S in (2, 4, 8)}
    print(f"{PH} {name:8s} th={np.round(sol.x, 4)} MAPE {100*e.mean():.1f}%  PP2 {byS[2]:.1f} PP4 {byS[4]:.1f} PP8 {byS[8]:.1f}")
    if os.environ.get("V"):
        for d in sorted(data, key=lambda d: pred(F, sol.x, d) / d["m"]):
            p = pred(F, sol.x, d)
            print(f"   {d['tag']:28s} meas {d['m']:.3f} pred {p:.3f} {100*(p/d['m']-1):+.0f}%")
