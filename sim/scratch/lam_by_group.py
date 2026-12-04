"""Scratch: per-run implied lambda for the x_rest form: (meas_f_slot - max(c, x_b)) / (sum l - l_b), W fixed."""
import os, sys, io, contextlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    import phasefit2 as PF
W = float(sys.argv[1]) if len(sys.argv) > 1 else 8.35
for d in PF.data:
    best = None
    for f, b, h in d["reps"]:
        l = h[:, 0]; bw = np.minimum(h[:, 1], W * 1e6 / (2 * l + 1e-9)); x = PF.ACT / bw
        ib = np.argmax(x); rest = l.sum() - l[ib]
        if best is None or f > best[0]:
            best = (f, x[ib], rest, l[ib], d["c"])
    f, xb, rest, lb, c = best
    m = d["m"]
    lam = (m - max(c, xb)) / rest if rest > 0.003 else float("nan")
    print(f"{d['tag']:28s} S{d['S']} meas {m:.3f} xb {xb:.3f} lb {lb:.3f} rest {rest:.3f} -> lam {lam:5.2f}")
