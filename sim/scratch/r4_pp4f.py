import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R
A = R.A; MiB = R.MiB; w = 9 * MiB
def P(r, a=6.6, K1=13.2, K2=14.0, three=True, parts=False):
    c, dl, bw, sh = r["c"], r["dl"], r["bw"], r["sh"]
    S = len(c)
    xw = A * np.maximum(1 / bw, 2 * dl / w)
    cyc = {"c": c.max(), "xw": xw.max(), "3tok": 0.0, "2tok": 0.0}
    for s in range(1, S - 1):
        if sh[s]:
            cyc["2tok"] = max(cyc["2tok"], (2 * dl[s] + c[s] + K2 * MiB / bw[s]) / 2)
        if three:
            cyc["3tok"] = max(cyc["3tok"], (2 * dl[s - 1] + 2 * dl[s] + c[s] + a * MiB / bw[s - 1] + (K1 - a) * MiB / bw[s]) / 3)
    return cyc if parts else max(cyc.values())
for nm in sys.argv[1:]:
    rs = [r for r in R.rows(nm) if r["S"] == 4 and r["dl"].max() > 0]
    def stat(name, f):
        y = np.array([r["per"] for r in rs]); p = np.array([f(r) for r in rs]); e = p / y - 1
        print(f"{nm[:14]} {name:40s} MAPE {100*np.mean(abs(e)):5.2f} bias {100*np.mean(e):+5.1f} q05 {100*np.quantile(e,.05):+5.1f} q95 {100*np.quantile(e,.95):+5.1f}")
        return e
    stat("2tok only", lambda r: P(r, three=False))
    for a in (0, 3.3, 6.6, 9.9, 13.2):
        e = stat(f"2tok + 3tok(stage) a={a}", lambda r: P(r, a=a))
    e = stat(f"2tok + 3tok(stage) a=6.6", lambda r: P(r, a=6.6))
    for i in np.argsort(e)[:5].tolist() + np.argsort(e)[-5:].tolist():
        r = rs[i]
        print("  ", r["topo"][:20], r["key"], r["ph"], "per %.1f" % (1e3*r["per"]), {k: round(1e3*v, 1) for k, v in P(r, parts=True).items()}, "c", np.round(1e3*r["c"]).astype(int), "d", np.round(1e3*r["dl"],1), "bw", np.round(r["bw"]*8/1e9,2), "sh", r["sh"].astype(int))
