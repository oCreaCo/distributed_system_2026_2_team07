"""Round 8: exhaustive N8 (PP4 x DP2) optimum under v3.1 and under the deployment rates, fresh seeds 1000-1099.
Regret = deployment time of the v3.1 optimum / deployment optimum - 1."""
import itertools, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r8_dep as D
RATES = (2.10, 3.81)


def one(seed):
    t = D.T.make_topology(8, seed)
    perms = list(itertools.permutations(range(8)))
    g = np.array([D.parts(D.spec_of(t, p)) for p in perms])
    it = lambda r: g[:, 0] + np.maximum(r * g[:, 2], g[:, 1]) + D.BETA * np.minimum(r * g[:, 2], g[:, 1])
    a = it(D.OPT); ia = int(a.argmin())
    out = {"seed": seed, "hidden_at_opt_default": bool(g[ia, 1] < D.OPT * g[ia, 2]), "tdp_opt": float(g[ia, 1]), "opt0_def": float(D.OPT * g[ia, 2])}
    for r in RATES:
        b = it(r); ib = int(b.argmin())
        out[f"{r}"] = dict(same=bool(np.isclose(b[ia], b[ib])), regret=float(100 * (b[ia] / b[ib] - 1)),
                           tdp_dep_opt=float(g[ib, 1]), tpipe_def_opt=float(g[ia, 0]), tpipe_dep_opt=float(g[ib, 0]))
    return out


if __name__ == "__main__":
    with Pool(3) as p:
        res = p.map(one, range(1000, 1100))
    json.dump(res, open(os.path.join(D.HERE, "r8_n8exact.json"), "w"), indent=1)
    print("hidden DP at the v3.1 optimum: %d/100" % sum(r["hidden_at_opt_default"] for r in res))
    for r in RATES:
        reg = np.array([x[f"{r}"]["regret"] for x in res])
        print(f"rate {r}: same optimum (time) {sum(x[f'{r}']['same'] for x in res)}/100, regret mean {reg.mean():.3f}% max {reg.max():.3f}%")
