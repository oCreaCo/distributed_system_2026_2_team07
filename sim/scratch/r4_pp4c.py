import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R
A = R.A; w = 9 * R.MiB; NF = R.MiB
def P(r, sh_mode=1, two=False, k2=1.0):
    c, dl, bw, sh = r["c"], r["dl"], r["bw"], r["sh"]
    S = len(c)
    xw = A * np.maximum(1 / bw, 2 * dl / w)
    cyc = list(c) + list(xw)
    for s in range(1, S - 1):
        if sh[s]:
            if sh_mode == 1: cyc.append(c[s] + xw[s])
            if sh_mode == 2: cyc.append(c[s] + A / bw[s])
    if two:   # 2-token cycles: send-side ack lookback and receive-side window lookback
        for h in range(S - 1):
            cyc.append(k2 * (2 * dl[h] + (2 * A - w) / bw[h] + c[h]) / 2)
            cyc.append(k2 * (2 * dl[h] + c[h + 1]) / 2)
    return max(cyc)
for nm in sys.argv[1:]:
    rs = [r for r in R.rows(nm) if r["S"] == 4 and r["dl"].max() > 0]
    def stat(name, f):
        y = np.array([r["per"] for r in rs]); p = np.array([f(r) for r in rs]); e = p / y - 1
        print(f"{nm[:14]} {name:40s} MAPE {100*np.mean(abs(e)):5.1f} bias {100*np.mean(e):+5.1f} q05 {100*np.quantile(e,.05):+5.1f} q95 {100*np.quantile(e,.95):+5.1f}")
        return e
    stat("base", lambda r: P(r, 0))
    stat("shared: c + xw", lambda r: P(r, 1))
    stat("shared: c + x", lambda r: P(r, 2))
    e = stat("shared: c + xw, 2-token", lambda r: P(r, 1, True))
    for i in np.argsort(e)[:6].tolist() + np.argsort(e)[-6:].tolist():
        r = rs[i]
        xw = A * np.maximum(1 / r["bw"], 2 * r["dl"] / w)
        print("  ", r["topo"][:20], r["key"], r["ph"], "per %.1f pred %.1f" % (1e3*r["per"], 1e3*P(r, 1, True)), "c", np.round(1e3*r["c"]).astype(int), "d", np.round(1e3*r["dl"],1), "bw", np.round(r["bw"]*8/1e9,2), "xw", np.round(1e3*xw).astype(int), "sh", r["sh"].astype(int))
