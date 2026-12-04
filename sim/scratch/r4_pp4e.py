import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R
A = R.A; MiB = R.MiB; w = 9 * MiB
def P(r, K1=13.2, K2=14.0, cm="h", three=True, two=True, parts=False):
    c, dl, bw, sh = r["c"], r["dl"], r["bw"], r["sh"]
    S = len(c)
    xw = A * np.maximum(1 / bw, 2 * dl / w)
    cyc = {"c": c.max(), "xw": xw.max()}
    if three:
        cc = {"h": c[:-1], "h1": c[1:], "max": np.maximum(c[:-1], c[1:]), "min": np.minimum(c[:-1], c[1:])}[cm]
        cyc["3tok"] = ((4 * dl + cc + K1 * MiB / bw) / 3).max()
    if two:
        v = [(2 * dl[s] + c[s] + K2 * MiB / bw[s]) / 2 for s in range(1, S - 1) if sh[s]]
        cyc["2tok"] = max(v) if v else 0
    return cyc if parts else max(cyc.values())
for nm in sys.argv[1:]:
    rs = [r for r in R.rows(nm) if r["S"] == 4 and r["dl"].max() > 0]
    def stat(name, f):
        y = np.array([r["per"] for r in rs]); p = np.array([f(r) for r in rs]); e = p / y - 1
        print(f"{nm[:14]} {name:40s} MAPE {100*np.mean(abs(e)):5.2f} bias {100*np.mean(e):+5.1f} q05 {100*np.quantile(e,.05):+5.1f} q95 {100*np.quantile(e,.95):+5.1f}")
        return e
    stat("c, xw only", lambda r: P(r, three=False, two=False))
    for cm in ("h", "h1", "max", "min"):
        stat(f"+3tok c={cm} +2tok", lambda r: P(r, cm=cm))
    stat("+3tok(h) only", lambda r: P(r, two=False))
    stat("+2tok only", lambda r: P(r, three=False))
    e = stat("both h", lambda r: P(r))
    for i in np.argsort(e)[:6].tolist() + np.argsort(e)[-6:].tolist():
        r = rs[i]
        print("  ", r["topo"][:20], r["key"], r["ph"], "per %.1f" % (1e3*r["per"]), {k: round(1e3*v, 1) for k, v in P(r, parts=True).items()}, "c", np.round(1e3*r["c"]).astype(int), "d", np.round(1e3*r["dl"],1), "bw", np.round(r["bw"]*8/1e9,2), "sh", r["sh"].astype(int))
