import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R, r4_model as Mo
rs = [r for r in R.rows("meas") if r["S"] == 4 and r["dl"].max() > 0]
A = R.A; w = 9 * R.MiB
print(len(rs))
x = lambda r: A / r["bw"]
xw = lambda r: A * np.maximum(1 / r["bw"], 2 * r["dl"] / w)
def stat(name, f):
    y = np.array([r["per"] for r in rs]); p = np.array([f(r) for r in rs]); e = p / y - 1
    print(f"{name:50s} MAPE {100*np.mean(abs(e)):5.1f} bias {100*np.mean(e):+5.1f} corr {np.corrcoef(p,y)[0,1]:.3f}")
    return e
stat("max(max c, max xw)", lambda r: max(r["c"].max(), xw(r).max()))
stat("max_s c_s + xw_in? ", lambda r: max(r["c"][s] + (xw(r)[s-1] if s else 0) for s in range(4)))
stat("max(c,xw) + 0.3 (sum d - d_b)", lambda r: max(r["c"].max(), xw(r).max()) + 0.3*(r["dl"].sum() - r["dl"][np.argmax(xw(r))]))
e = stat("local model", lambda r: Mo.phase_time(r["c"], r["dl"], r["bw"], r["sh"], 64, ret_parts=True)[1])
for r in rs[:40:2]:
    print(r["topo"][:22], r["ph"], "per %.1f" % (1e3*r["per"]), "fill %.0f" % (1e3*r["fill"]), "c", np.round(1e3*r["c"]).astype(int), "d", np.round(1e3*r["dl"],1), "bw", np.round(r["bw"]*8/1e9,2), "xw", np.round(1e3*xw(r)).astype(int), "sh", r["sh"].astype(int))
