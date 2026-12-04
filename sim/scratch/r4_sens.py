"""v3.1 sensitivity (b, k_f) and optimizer start-point band (W / dp_eff / beta starts)."""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r4_cand as C
H = C.H
mode = sys.argv[1]
with contextlib.redirect_stderr(io.StringIO()):
    if mode == "sens":
        for b, kf in ((4.0, 14), (5.0, 14), (4.5, 10), (4.5, 18), (4.5, 0)):
            c = C.make31(k_f=kf, b0=b, name=f"v3.1 b{b} k_f{kf}")
            m, _ = H.loto(c)
            C.strict(c, m["theta_all"])
    else:
        V1 = list(H.V1)
        for W0, e0, b0 in ((4.0, 0.9, 0.1), (8.0, 0.9, 0.1), (12.0, 0.9, 0.1), (8.0, 0.7, 0.1), (8.0, 0.9, 0.5)):
            H.V1[:] = V1; H.V1[8] = W0; H.V1[5] = b0
            c = C.make31(name=f"v3.1 start W{W0} e{e0} beta{b0}")
            th = H.V1 + [e0, 4.5, 14.0]
            runs = [dict(r) for r in H.RUNS]
            th_all = H.fit_two_stage(c, runs, th)
            for t in sorted({r["topology"] for r in runs} - {"notc"}):
                thf = H.fit_two_stage(c, [r for r in runs if r["topology"] != t], th_all)
                for r in runs:
                    if r["topology"] == t:
                        r["loo"] = c["pb"](thf, r["spec"])["iter"]
            print(H.fmt(c["name"], H.metrics(runs)))
