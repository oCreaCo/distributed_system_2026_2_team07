import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R, r4_model as Mo
rs = [r for r in R.rows(sys.argv[1]) if r["S"] == 4 and r["dl"].max() > 0]
A = R.A; w = 9 * R.MiB
print(len(rs))
xw = lambda r: A * np.maximum(1 / r["bw"], 2 * r["dl"] / w)
def stat(name, f, key="per"):
    y = np.array([r[key] for r in rs]); p = np.array([f(r) for r in rs]); e = p / y - 1
    print(f"{name:50s} MAPE {100*np.mean(abs(e)):5.1f} bias {100*np.mean(e):+5.1f} q05 {100*np.quantile(e,.05):+5.1f} q95 {100*np.quantile(e,.95):+5.1f}")
    return e
base = lambda r: max(r["c"].max(), xw(r).max())
e = stat("max(max c, max xw)", base)
for i in np.argsort(e)[:12]:
    r = rs[i]
    print(r["topo"], r["key"], r["ph"], "per %.1f base %.1f" % (1e3*r["per"], 1e3*base(r)), "c", np.round(1e3*r["c"]).astype(int), "d", np.round(1e3*r["dl"],1), "bw", np.round(r["bw"]*8/1e9,2), "xw", np.round(1e3*xw(r)).astype(int), "sh", r["sh"].astype(int))
