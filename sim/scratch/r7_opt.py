"""Round 7: PP8 (DP 1) optimizer step vs host contention. Absolute per-rank times from the logs (all ranks leave the
iteration-start barrier together; 'optimizer step' = CPU-offload Adam + cuda sync + final barrier, so every rank's
iteration ends at the same T_end). Per iteration i >= 1 and rank r: Be_r = backward end, T_end common.
Models for T_end - Be_0 (= rank 0's logged opt):
  solo:  T_end = max_r (Be_r + w * P_r)                 (no contention; w s per Gparam)
  PS-k:  processor sharing: rank r needs w * P_r s of solo work; with n optimizers active each progresses at rate
         min(1, k / n) (k = effective parallel capacity of the shared host resource, in optimizer-equivalents)."""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize_scalar
import r5_steps as R5
ROOT = R5.ROOT
sys.path.insert(0, os.path.join(ROOT, "sim"))
with contextlib.redirect_stdout(io.StringIO()):
    import fit as FIT

data = []
for r in FIT.load():
    sp = r["spec"]
    if sp.pp != 8 or sp.dp != 1:
        continue
    per = R5.parse(r["tag"])
    S, G = 8, 2
    P = np.array([sp.params(s) / 1e9 for s in range(S)])
    n = min(len(per[q]) for q in range(S))
    for i in range(n):
        Be = np.array([sum(per[q][i][(k, g)] for g in range(G) for k in ("f", "b")) for q in range(S)])
        it = np.array([per[q][i]["iter"] for q in range(S)])
        opt = np.array([per[q][i]["opt"] for q in range(S)])
        data.append(dict(tag=r["tag"], i=i, Be=Be, Tend=float(np.mean(it)), itspread=float(it.max() - it.min()), opt=opt, P=P))
print("params per stage (Gparam):", np.round(data[0]["P"], 4), " iteration-end spread over ranks max %.3f s" % max(d["itspread"] for d in data))


def ps(Be, work, k):
    """Processor sharing: returns finish times."""
    t = Be.min(); rem = work.astype(float).copy(); fin = np.full(len(Be), np.nan); started = Be <= t
    events = sorted(set(Be))
    while np.isnan(fin).any():
        act = [q for q in range(len(Be)) if Be[q] <= t + 1e-12 and np.isnan(fin[q])]
        nxt_start = min([b for b in Be if b > t + 1e-12], default=np.inf)
        if not act:
            t = nxt_start; continue
        rate = min(1.0, k / len(act))
        tf = t + min(rem[q] for q in act) / rate
        tn = min(tf, nxt_start)
        for q in act:
            rem[q] -= (tn - t) * rate
            if rem[q] <= 1e-12:
                fin[q] = tn
        t = tn
    return fin


def pred(d, w, k):
    work = w * d["P"]
    fin = d["Be"] + work if k is None else ps(d["Be"], work, k)
    return fin.max() - d["Be"][0]


y = np.array([d["opt"][0] for d in data])
for name, k in (("solo", None), ("PS k=1", 1.0), ("PS k=2", 2.0), ("PS k=3", 3.0), ("PS k=4", 4.0), ("PS k=6", 6.0)):
    f = lambda w: np.mean((np.array([pred(d, w, k) for d in data]) - y) ** 2)
    w = minimize_scalar(f, bounds=(0.1, 30), method="bounded").x
    p = np.array([pred(d, w, k) for d in data])
    print(f"{name:8s} w {w:6.2f} s/Gparam  rms {np.sqrt(np.mean((p-y)**2)):.3f} s  MAE {np.mean(abs(p-y)):.3f}  corr {np.corrcoef(p, y)[0,1]:+.3f}")
    if k in (None, 2.0):
        by = {}
        for d, pp in zip(data, p):
            by.setdefault(d["tag"], []).append((d["opt"][0], pp, d["Be"][0] - d["Be"].min(), d["Be"][0] - d["Be"][7]))
        for t, v in by.items():
            v = np.array(v)
            print(f"   {t:20s} opt0 meas {v[:,0].mean():5.2f} pred {v[:,1].mean():5.2f}  spread(Be) {v[:,2].mean():5.2f}  stagger(0-7) {v[:,3].mean():5.2f}")
# overlap count: how many other ranks' backward ended within the solo window of rank 0

# 2-parameter fits (w, k) and (w, offset) with leave-one-run-out validation
from scipy.optimize import minimize
tags = sorted(set(d["tag"] for d in data))


def fitpred(model, train, test):
    def p(x, d):
        if model == "solo+c":
            return pred(d, x[0], None) + x[1]
        return pred(d, x[0], x[1])
    x0 = [3.0, 0.1] if model == "solo+c" else [3.0, 1.5]
    bnds = [(0.1, 30), (-2, 2)] if model == "solo+c" else [(0.1, 30), (0.5, 8)]
    f = lambda x: np.mean([(p(x, d) - d["opt"][0]) ** 2 for d in train])
    x = minimize(f, x0, bounds=bnds, method="L-BFGS-B").x
    return x, [p(x, d) for d in test]


for model in ("solo+c", "PS w,k"):
    x, _ = fitpred(model, data, data)
    errs = []
    for t in tags:
        _, pt = fitpred(model, [d for d in data if d["tag"] != t], [d for d in data if d["tag"] == t])
        mt = np.mean([d["opt"][0] for d in data if d["tag"] == t])
        errs.append(np.mean(pt) - mt)
    print(f"{model:7s} all-fit params {np.round(x, 3)}  leave-one-run-out run-mean error rms {np.sqrt(np.mean(np.square(errs))):.3f} s, max {np.max(np.abs(errs)):.3f}")

# overlap of the optimizer windows: under the fitted PS model, how many other ranks' optimizers are still running when
# rank 0 starts its own (= at Be_0), and how long rank 0 runs alone
x, _ = fitpred("PS w,k", data, data)
print("\nper run (PS fit w %.2f k %.2f): ranks still optimizing when rank 0 starts / mean opt0 / backward-end spread" % tuple(x))
by = {}
for d in data:
    fin = ps(d["Be"], x[0] * d["P"], x[1])
    nact = int(sum(1 for q in range(1, 8) if fin[q] > d["Be"][0]))
    by.setdefault(d["tag"], []).append((nact, d["opt"][0], d["Be"][0] - d["Be"].min()))
rows = sorted(((np.mean([v[0] for v in vs]), np.mean([v[1] for v in vs]), np.mean([v[2] for v in vs]), t) for t, vs in by.items()))
for n, o, s, t in rows:
    print(f"   {t:20s} active others {n:3.1f}  opt0 {o:5.2f} s  spread {s:5.2f} s")
from scipy.stats import spearmanr
print("Spearman(active others, opt0) = %.3f" % spearmanr([r[0] for r in rows], [r[1] for r in rows]).statistic)
