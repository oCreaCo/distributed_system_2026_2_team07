"""Round 5: rank-0 optimizer step vs backward-end stagger (PP8 x DP1, no DP sync). stagger = opt(rank S-1) - opt(rank 0)
= how much earlier the last stage finished its backward than rank 0 (common iteration end after the final barrier).
Also regresses the stagger on drain quantities of the backward phase (sum c, sum d, sum A/B over the hops)."""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
SS = R.SS; A = SS.ACT_BYTES
X, y, o, tags = [], [], [], []
for dd in R.DATA:
    sp = dd["spec"]; rk = dd["ranks"]
    if sp.dp != 1 or not rk: continue
    S = sp.pp
    st = rk[S - 1]["opt"] - rk[0]["opt"]
    if sp.delay is None:
        sd = sab = 0.0
    else:
        h = [(sp.delay[sp.pod[(s, 0)], sp.pod[(s + 1, 0)]] / 1e3, sp.bw[sp.pod[(s, 0)], sp.pod[(s + 1, 0)]] * 1e9 / 8) for s in range(S - 1)]
        sd = sum(d for d, _ in h); sab = sum(A / b for _, b in h)
    X.append([1.0, sd, sab]); y.append(st); o.append(rk[0]["opt"]); tags.append(dd["tag"])
    print(f"{dd['tag']:24s} stagger {st:5.2f} opt0 {rk[0]['opt']:5.2f}  sum d {sd:5.3f}  sum A/B {sab:5.3f}")
X, y = np.array(X), np.array(y)
print("Spearman(opt0, stagger) = %.3f (n=%d)" % (spearmanr(o, y).statistic, len(y)))
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
print("stagger ~ %.3f + %.2f sum d + %.2f sum A/B ; resid rms %.3f" % (*coef, np.sqrt(np.mean((X @ coef - y) ** 2))))
