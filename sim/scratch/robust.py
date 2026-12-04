"""Scratch: robustness of x_rest: (1) LOTO from the fixed start point instead of the fit-on-all point,
(2) lambda fixed at several values (not fitted)."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import cands2 as C2, harness as H
m, _ = H.loto(H.V2, start="theta0", verbose=False); print(H.fmt("v2 start=theta0", m))
m, _ = H.loto(C2.make("x_rest"), start="theta0", verbose=False); print(H.fmt("x_rest start=theta0", m))
for lam in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
    c = C2.make(f"x_rest lam={lam} fixed", lam0=lam, frozen=[10])
    m, _ = H.loto(c, verbose=False); print(H.fmt(c["name"], m))
