"""v3.1 phase form vs event per replica-phase (T and period) on all r4_rep datasets."""
import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R, r4_v31 as V
for nm in sys.argv[1:]:
    rs = [r for r in R.rows(nm) if r["dl"].max() > 0]
    for S in sorted({r["S"] for r in rs}):
        q = [r for r in rs if r["S"] == S]
        eP = np.array([V.period(r["c"], r["dl"], r["bw"], r["sh"], V.chan(S) * 4.5 * V.MiB) / r["per"] - 1 for r in q])
        eT = np.array([V.phase_time(r["c"], r["dl"], r["bw"], r["sh"], r["M"]) / r["T"] - 1 for r in q])
        print(f"{nm:22s} PP{S} n {len(q):4d} period MAPE {100*np.mean(abs(eP)):5.2f} bias {100*np.mean(eP):+5.2f} | phase T MAPE {100*np.mean(abs(eT)):5.2f} bias {100*np.mean(eT):+5.2f} q05 {100*np.quantile(eT,.05):+5.1f} q95 {100*np.quantile(eT,.95):+5.1f}")
