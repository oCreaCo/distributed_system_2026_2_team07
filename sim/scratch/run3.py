import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import cands as C, harness as H
tests = [
  ("x_all W=1000 fixed", "x_all", [("lam", 0.5, 0, 3)], dict(net_idx=[4, 5, 7, 9]), 1000.0),
  ("x_rest W=1000 fixed", "x_rest", [("lam", 0.5, 0, 3)], dict(net_idx=[4, 5, 7, 9]), 1000.0),
  ("x_all W init 20", "x_all", [("lam", 0.7, 0, 3)], {}, 20.0),
  ("x_rest W init 20", "x_rest", [("lam", 0.7, 0, 3)], {}, 20.0),
]
for name, kind, extra, opts, W0 in tests:
    H.V1[8] = W0
    m, _ = H.loto(dict(name=name, pb=C.make_pb(kind), extra=extra, **opts))
    print("   W, dp_eff, extras:", np.round(m["theta_all"][8:], 4), " alpha", round(m["theta_all"][4], 4), "beta", round(m["theta_all"][5], 3), "lat_fixed", round(m["theta_all"][7], 3))
