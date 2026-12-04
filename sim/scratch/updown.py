"""Scratch: regress forward per-slot excess over max(c, x_b) on upstream / downstream hop latency sums, l_b, const."""
import os, sys, io, contextlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    import phasefit2 as PF
W = float(os.environ.get("W", 8.35))
rows, y, tags, Ss = [], [], [], []
for d in PF.data:
    best = None
    for f, b, h in d["reps"]:
        l = h[:, 0]; bw = np.minimum(h[:, 1], W * 1e6 / (2 * l + 1e-9)); x = PF.ACT / bw
        ib = int(np.argmax(x))
        feat = [l[:ib].sum(), l[ib + 1:].sum(), l[ib], 1.0]
        if best is None or f > best[0]:
            best = (f, max(d["c"], x[ib]), feat)
    rows.append(best[2]); y.append(d["m"] - best[1]); tags.append(d["tag"]); Ss.append(d["S"])
A = np.array(rows); y = np.array(y); Ss = np.array(Ss)
for name, mask in (("all", Ss > 0), ("PP4", Ss == 4), ("PP8", Ss == 8)):
    for cols, lab in (([0, 1, 2, 3], "up,down,lb,1"), ([0, 1, 3], "up,down,1")):
        coef, *_ = np.linalg.lstsq(A[mask][:, cols], y[mask], rcond=None)
        print(f"{name:4s} [{lab}] coef {np.round(coef, 3)}  n={mask.sum()}")
