import sys, numpy as np
sys.path.insert(0, '.')
import r4_an as R
rs = R.rows(sys.argv[1] if len(sys.argv) > 1 else "bigN")
fill = np.array([r["fill"] for r in rs]); T = np.array([r["T"] for r in rs])
X = np.array([[r["c"].sum(), r["dl"].sum(), (R.A / r["bw"]).sum(), r["c"].max()] for r in rs])
for cols in ([0, 1], [0, 1, 2], [1, 2], [0, 1, 2, 3]):
    co, *_ = np.linalg.lstsq(X[:, cols], fill, rcond=None)
    p = X[:, cols] @ co
    print(cols, np.round(co, 2), "fill MAPE %.1f, T-equivalent MAPE %.2f" % (100*np.mean(abs(p/fill-1)), 100*np.mean(abs((p-fill)/T))))
