import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R
A = R.A; MiB = R.MiB; w = 9 * MiB; NF = MiB
def P(r, K3=13.2, Ksh=14.0, s0=False, parts=False):
    c, dl, bw, sh = r["c"], r["dl"], r["bw"], r["sh"]
    S = len(c)
    xw = A * np.maximum(1 / bw, 2 * dl / w)
    cyc = {"c": c.max(), "xw": xw.max(), "3tok": 0.0, "2sh": 0.0, "2snd": 0.0}
    for s in range(0 if s0 else 1, S - 1):
        cyc["2snd"] = max(cyc["2snd"], (2 * dl[s] + c[s] + (2 * A - w) / bw[s]) / 2)
    for s in range(1, S - 1):
        if sh[s]:
            cyc["2sh"] = max(cyc["2sh"], (2 * dl[s] + c[s] + Ksh * MiB / bw[s]) / 2)
        cyc["3tok"] = max(cyc["3tok"], (2 * dl[s - 1] + 2 * dl[s] + c[s] + K3 * MiB / bw[s]) / 3)
    return cyc if parts else max(cyc.values())
for nm in sys.argv[1:]:
    rs = [r for r in R.rows(nm) if r["S"] == 4 and r["dl"].max() > 0]
    def stat(name, f):
        y = np.array([r["per"] for r in rs]); p = np.array([f(r) for r in rs]); e = p / y - 1
        print(f"{nm[:14]} {name:40s} MAPE {100*np.mean(abs(e)):5.2f} bias {100*np.mean(e):+5.1f} q05 {100*np.quantile(e,.05):+5.1f} q95 {100*np.quantile(e,.95):+5.1f}")
        return e
    for K3 in (12, 13.2, 14):
        for s0 in (False, True):
            stat(f"K3 {K3} s0 {s0}", lambda r: P(r, K3=K3, s0=s0))
    e = stat("K3 14 Ksh 14", lambda r: P(r, K3=14))
    for i in np.argsort(e)[:4].tolist() + np.argsort(e)[-4:].tolist():
        r = rs[i]
        print("  ", r["topo"][:20], r["key"], r["ph"], "per %.1f" % (1e3*r["per"]), {k: round(1e3*v, 1) for k, v in P(r, K3=14, parts=True).items()}, "c", np.round(1e3*r["c"]).astype(int), "d", np.round(1e3*r["dl"],1), "bw", np.round(r["bw"]*8/1e9,2), "sh", r["sh"].astype(int))
