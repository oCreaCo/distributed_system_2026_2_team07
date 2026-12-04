import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import cands as C, harness as H
tests = [
  ("x_rest", "x_rest", [("lam", 0.5, 0, 3)]),
  ("x_rest2", "x_rest2", [("lam", 0.5, 0, 3), ("mu", 0.0, 0, 3)]),
  ("x_all", "x_all", [("lam", 0.5, 0, 3)]),
]
for name, kind, extra in tests:
    m, _ = H.loto(dict(name=name, pb=C.make_pb(kind), extra=extra))
    print("   W, dp_eff, extras:", np.round(m["theta_all"][8:], 4), " alpha", round(m["theta_all"][4], 4), "beta", round(m["theta_all"][5], 3), "lat_fixed", round(m["theta_all"][7], 3))
