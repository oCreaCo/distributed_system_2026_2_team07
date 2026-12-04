import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import cands as C, harness as H
tests = [
  ("hop l0=.5", "hop", [("lam", 0.5, 0, 3)]),
  ("hop_rest l0=.5", "hop_rest", [("lam", 0.5, 0, 3)]),
  ("hop_a l0=.5 a0=0", "hop_a", [("lam", 0.5, 0, 3), ("a_lat", 0.0, 0, 3)]),
  ("hop_a l0=.5 a0=.5", "hop_a", [("lam", 0.5, 0, 3), ("a_lat", 0.5, 0, 3)]),
  ("hop_rest2 l0=.5 m0=-.5", "hop_rest2", [("lam", 0.5, 0, 3), ("lam_max", -0.5, -1, 3)]),
  ("hop_rest2 l0=.5 m0=0", "hop_rest2", [("lam", 0.5, 0, 3), ("lam_max", 0.0, -1, 3)]),
]
for name, kind, extra in tests:
    m, _ = H.loto(dict(name=name, pb=C.make_pb(kind), extra=extra))
    print("   W, dp_eff, extras:", np.round(m["theta_all"][8:], 4), " alpha", round(m["theta_all"][4], 4), "lat_fixed", round(m["theta_all"][7], 3))
