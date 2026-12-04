"""Round 2: per-group LOTO pairs / MAPE / top-1 regret for several cands3 candidates side by side."""
import itertools, sys
import numpy as np
import cands3 as C
H = C.H


def per_group(runs):
    g = {}
    for r in runs:
        if r["topology"] != "notc":
            g.setdefault(r.get("group", r["topology"]), []).append(r)
    out = {}
    for k, rs in g.items():
        p = np.array([r["loo"] for r in rs]); m = np.array([r["measured"] for r in rs])
        a = t = 0
        for i, j in itertools.combinations(range(len(rs)), 2):
            if abs(m[i] - m[j]) / min(m[i], m[j]) < 0.01: continue
            t += 1; a += (p[i] < p[j]) == (m[i] < m[j])
        out[k] = (a, t, 100 * np.mean(np.abs(p / m - 1)), 100 * np.mean(p / m - 1), 100 * (m[int(np.argmin(p))] / m.min() - 1))
    return out


if __name__ == "__main__":
    cands = [eval(a) for a in sys.argv[1:]]
    res = [per_group(H.loto(c, verbose=True)[1]) for c in cands]
    print(f"{'group':18s} " + " | ".join(f"{c['name']:>24s}" for c in cands))
    for k in sorted(res[0]):
        print(f"{k:18s} " + " | ".join(f"{r[k][0]:3d}/{r[k][1]:3d} {r[k][2]:5.1f}% b{r[k][3]:+5.1f} rg{r[k][4]:4.1f}" for r in res))
