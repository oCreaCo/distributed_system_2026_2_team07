"""Round 2: optimizer start-point noise of the LOTO metrics. Same candidate, hop_lat start in {0.3..0.7}."""
import sys
import numpy as np
import cands3 as C
H = C.H
if __name__ == "__main__":
    for spec in sys.argv[1:]:
        name, kw = spec.split(":", 1)
        rows = []
        for l0 in (0.3, 0.4, 0.5, 0.6, 0.7):
            c = C.make(f"{name}@{l0}", lam0=l0, **eval(f"dict({kw})"))
            m, _ = H.loto(c, verbose=False)
            rows.append((m["mape_all"], m["mape_pp8"], m["pairs"], m["spearman"], m["regret_mean"], m["regret_max"]))
        a = np.array(rows)
        print(f"{name:12s} " + "  ".join(f"{k} {a[:, i].min():.3f}-{a[:, i].max():.3f}" for i, k in
                                         enumerate(("mape", "pp8", "pairs", "rho", "rg_mean", "rg_max"))))
