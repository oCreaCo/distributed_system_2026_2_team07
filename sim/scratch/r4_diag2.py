import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R
name = sys.argv[1] if len(sys.argv) > 1 else "bigN"
rs = R.rows(name)
A = R.A; w = 4.5 * R.MiB; NF = R.MiB
def per_stage(r, nf=NF, ww=w, k=2.0, shk=0.0):
    gs = k * r["dl"] + np.maximum(0, A - ww) / r["bw"]; gr = k * r["dl"] + np.maximum(0, A - ww - nf) / r["bw"]
    S = r["S"]; out = []
    for s in range(S):
        if s == 0: out.append(max(r["c"][0], gs[0]))
        elif s == S - 1: out.append(max(r["c"][s], gr[s - 1]))
        else:
            v = r["c"][s] + gr[s - 1] + gs[s]
            if r["sh"][s]: v += shk * ww / r["bw"][s]
            out.append(v)
    return np.array(out)
def stat(name, pred, key="per", sel=None):
    R_ = [r for r in rs if sel is None or sel(r)]
    y = np.array([r[key] for r in R_]); p = np.array([pred(r) for r in R_]); e = p / y - 1
    print(f"{name:44s} n {len(R_):4d} MAPE {100*np.mean(abs(e)):5.1f} bias {100*np.mean(e):+5.1f} q05 {100*np.quantile(e,.05):+5.1f} q95 {100*np.quantile(e,.95):+5.1f}")
    return e
stat("local + ends", lambda r: per_stage(r).max())
stat("local + ends, no shared stage", lambda r: per_stage(r).max(), sel=lambda r: not r["sh"].any())
stat("local + ends, with shared stage", lambda r: per_stage(r).max(), sel=lambda r: r["sh"].any())
for shk in (0.5, 1.0):
    stat(f"local + ends + shk {shk}", lambda r: per_stage(r, shk=shk).max())
e = stat("local+ends", lambda r: per_stage(r).max())
for i in np.argsort(e)[:5].tolist() + np.argsort(e)[-5:].tolist():
    r = rs[i]
    print(r["topo"], r["key"][:12], r["ph"], "per %.1f pred %.1f" % (1e3*r["per"], 1e3*per_stage(r).max()), "d", np.round(1e3*r["dl"],1), "bw", np.round(r["bw"]*8/1e9,2), "sh", r["sh"].astype(int), "st", np.round(1e3*per_stage(r)).astype(int))
