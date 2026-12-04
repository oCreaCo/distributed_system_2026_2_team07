import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R
rs = R.rows("bigN")
print(len(rs))
A = R.A; w = 4.5 * R.MiB; NF = R.MiB
def stat(name, pred, key="per"):
    y = np.array([r[key] for r in rs]); p = np.array([pred(r) for r in rs])
    e = p / y - 1
    print(f"{name:40s} MAPE {100*np.mean(abs(e)):5.1f} bias {100*np.mean(e):+5.1f} corr {np.corrcoef(p, y)[0,1]:.3f}")
# summary of the target
per = np.array([r["per"] for r in rs]); fill = np.array([r["fill"] for r in rs]); T = np.array([r["T"] for r in rs])
print("per ms median %.1f [%.1f..%.1f], fill/T median %.2f" % (1e3*np.median(per), 1e3*per.min(), 1e3*per.max(), np.median(fill/T)))
x = lambda r: A / r["bw"]
stat("max c + max x", lambda r: r["c"].max() + x(r).max())
stat("max_s c_s + x_in + x_out", lambda r: max(r["c"][s] + (x(r)[s-1] if s else 0) + (x(r)[s] if s < r["S"]-1 else 0) for s in range(r["S"])))
def g_send(r): return 2 * r["dl"] + (A - w) / r["bw"]
def g_recv(r): return 2 * r["dl"] + (A - w - NF) / r["bw"]
stat("local: max_s c + g_recv(in) + g_send(out)", lambda r: max(r["c"][s] + (g_recv(r)[s-1] if s else 0) + (g_send(r)[s] if s < r["S"]-1 else 0) for s in range(r["S"])))
stat("v3-like: max(c, x) + 0.83 * (sum d - d_b)", lambda r: max(max(r["c"]), x(r).max()) + 0.83 * (r["dl"].sum() - r["dl"][np.argmax(x(r))]))
stat("sum all: sum c/S? + sum 2d", lambda r: r["c"].max() + 2 * r["dl"].sum() + x(r).max())
def loc(r, nf=NF, ww=w, k=2.0):
    gs = k * r["dl"] + np.maximum(0, A - ww) / r["bw"]; gr = k * r["dl"] + np.maximum(0, A - ww - nf) / r["bw"]
    S = r["S"]
    return np.array([r["c"][s] + (gr[s-1] if s else 0) + (gs[s] if s < S-1 else 0) for s in range(S)])
e = np.array([loc(r).max() / r["per"] - 1 for r in rs])
print("residual pct quantiles", np.round(100*np.quantile(e, [0, .05, .25, .5, .75, .95, 1]), 1))
for i in np.argsort(e)[:4].tolist() + np.argsort(e)[-4:].tolist():
    r = rs[i]
    print(r["topo"], r["key"], r["ph"], "per %.1f pred %.1f" % (1e3*r["per"], 1e3*loc(r).max()), "d", np.round(1e3*r["dl"],1), "bwGb", np.round(r["bw"]*8/1e9,2), "sh", r["sh"].astype(int), "argmax", np.argmax(loc(r)))
# fill
fill = np.array([r["fill"] for r in rs])
def fillpred(r):
    gs = 2*r["dl"] + np.maximum(0, A-w)/r["bw"]
    return r["c"].sum() + (r["dl"] + gs).sum()
stat("fill: sum c + sum(3d + (A-w)/B)", fillpred, key="fill")
