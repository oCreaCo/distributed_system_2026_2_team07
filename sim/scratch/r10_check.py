"""Round 10: closed form (r10_v32 modes, and v3.1) vs the event model per replica-phase, on r4_rep_<set>_<cfg>.json.
  python r10_check.py <cfg> <set> [<set> ...]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, r4_an as R, r4_v31 as V, r10_v32 as X
KW = {"h16": dict(Wf=4.0, SB=5.0, RB=4.5), "h1": dict(Wf=4.0, SB=5.0, RB=4.5, eff=1.0),
      "h6": dict(Wf=4.5, SB=4.5, RB=4.5), "b4.5": dict(Wf=4.5, SB=4.5, RB=4.5, eff=1.0)}
cfg = sys.argv[1]
for nm in sys.argv[2:]:
    rs = [r for r in R.rows(f"{nm}_{cfg}") if r["dl"].max() > 0]
    for S in sorted({r["S"] for r in rs}):
        q = [r for r in rs if r["S"] == S]
        out = []
        for lab, f in (("v3.1", lambda r: V.phase_time(r["c"], r["dl"], r["bw"], r["sh"], r["M"])),
                       ("split", lambda r: X.phase_time(r["c"], r["dl"], r["bw"], r["sh"], r["M"], mode="split", **KW[cfg])),
                       ("mix", lambda r: X.phase_time(r["c"], r["dl"], r["bw"], r["sh"], r["M"], mode="mix", **KW[cfg])),
                       ("rb", lambda r: X.phase_time(r["c"], r["dl"], r["bw"], r["sh"], r["M"], mode="rb", **KW[cfg]))):
            e = np.array([f(r) / r["T"] - 1 for r in q])
            out.append(f"{lab} {100*np.mean(abs(e)):5.2f}/{100*np.mean(e):+5.2f} q95|e| {100*np.quantile(abs(e), .95):4.1f}")
        print(f"{nm:20s} PP{S} n {len(q):4d} phase T MAPE/bias: " + " | ".join(out))
