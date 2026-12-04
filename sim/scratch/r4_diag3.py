import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R
rs = R.rows(sys.argv[1] if len(sys.argv) > 1 else "bigN")
A = R.A; w = 4.5 * R.MiB; NF = R.MiB
def per_stage(r, mode=0, k=1.0, kd=1.0):
    gs = 2 * r["dl"] + np.maximum(0, A - w) / r["bw"]; gr = 2 * r["dl"] + np.maximum(0, A - w - NF) / r["bw"]
    S = r["S"]; out = []
    for s in range(S):
        if s == 0: out.append(max(r["c"][0], gs[0]))
        elif s == S - 1: out.append(max(r["c"][s], gr[s - 1]))
        else:
            v = r["c"][s] + gr[s - 1] + gs[s]
            if r["sh"][s]:
                if mode == 0: v += k * max(0.0, w / r["bw"][s] - kd * r["dl"][s])
                if mode == 1: v += k * max(0.0, min(w, A) / r["bw"][s] - kd * r["dl"][s])
            out.append(v)
    return np.array(out)
def stat(name, pred, key="per", sel=None):
    R_ = [r for r in rs if sel is None or sel(r)]
    y = np.array([r[key] for r in R_]); p = np.array([pred(r) for r in R_]); e = p / y - 1
    print(f"{name:44s} n {len(R_):4d} MAPE {100*np.mean(abs(e)):5.2f} bias {100*np.mean(e):+5.1f} q05 {100*np.quantile(e,.05):+5.1f} q95 {100*np.quantile(e,.95):+5.1f}")
    return e
for k in (0.5, 0.75, 1.0):
    for kd in (0, 1, 2):
        stat(f"shared extra k {k} kd {kd}", lambda r: per_stage(r, 0, k, kd).max())
