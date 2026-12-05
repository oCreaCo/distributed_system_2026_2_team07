"""Round 8: uncontended (one pod per host) optimizer rate from the round-7 processor-sharing (PS) fit, with uncertainty.
PS model (r7_opt.py): rank r needs w * P_r s of solo work; with n optimizers active each runs at rate min(1, k / n).
A pod alone on its host therefore needs w / min(1, k) s per Gparam (= w_solo). Only w / k is identified when k <= 1.
Outputs: profile over k (fit rms, w_solo), run-bootstrap of the (w, k) fit -> w_solo percentiles, r8_opt_rate.json."""
import os, sys, io, json, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize, minimize_scalar
with contextlib.redirect_stdout(io.StringIO()):
    import r7_opt as O          # runs the round-7 printout once (silenced); reuses its data / ps / pred
data, pred = O.data, O.pred
tags = sorted(set(d["tag"] for d in data))
y_of = lambda ds: np.array([d["opt"][0] for d in ds])


def fit_w(ds, k):
    y = y_of(ds)
    f = lambda w: np.mean((np.array([pred(d, w, k) for d in ds]) - y) ** 2)
    r = minimize_scalar(f, bounds=(0.1, 30), method="bounded")
    return r.x, np.sqrt(r.fun)


def fit_wk(ds):
    y = y_of(ds)
    best = None
    for k0 in (0.8, 1.5, 3.0):        # w/k degenerate below k = 1: several starts
        f = lambda x: np.mean((np.array([pred(d, x[0], x[1]) for d in ds]) - y) ** 2)
        r = minimize(f, [2.0 * max(1, k0), k0], bounds=[(0.1, 30), (0.3, 8)], method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    w, k = best.x
    return w, k, w / min(1.0, k)


out = {"profile": [], "boot": []}
print("profile over k: k, w, w_solo = w / min(1, k), rms (s), leave-one-run-out run-mean rms (s)")
for k in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    w, rms = fit_w(data, k)
    errs = []
    for t in tags:
        wt, _ = fit_w([d for d in data if d["tag"] != t], k)
        te = [d for d in data if d["tag"] == t]
        errs.append(np.mean([pred(d, wt, k) for d in te]) - np.mean(y_of(te)))
    lo = float(np.sqrt(np.mean(np.square(errs))))
    print(f"  k {k:3.1f}  w {w:5.2f}  w_solo {w / min(1, k):5.2f}  rms {rms:.3f}  LORO {lo:.3f}")
    out["profile"].append(dict(k=k, w=w, w_solo=w / min(1, k), rms=rms, loro=lo))
w, k, ws = fit_wk(data)
print(f"free (w, k): w {w:.2f} k {k:.2f} w_solo {ws:.2f}")
out["free"] = dict(w=w, k=k, w_solo=ws)
rng = np.random.default_rng(0)
B = int(os.environ.get("NBOOT", 200))
for b in range(B):
    pick = rng.choice(tags, len(tags), replace=True)
    ds = [d for t in pick for d in data if d["tag"] == t]
    out["boot"].append(fit_wk(ds))
bs = np.array(out["boot"])
for name, col in (("w", 0), ("k", 1), ("w_solo", 2)):
    q = np.percentile(bs[:, col], [5, 16, 50, 84, 95])
    print(f"bootstrap over runs ({B}): {name:6s} 5/16/50/84/95% = " + " / ".join(f"{v:.2f}" for v in q))
print("fraction of bootstrap fits with k > 1: %.2f" % np.mean(bs[:, 1] > 1))
json.dump(out, open(os.path.join(O.__file__.rsplit("/", 1)[0], "r8_opt_rate.json"), "w"), indent=1)
