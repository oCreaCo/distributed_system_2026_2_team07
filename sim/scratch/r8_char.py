"""Round 8 (c): which placements does the deployment variant re-order? Fresh set (r8_parts.npz B), rate from argv.
Per placement: saving = T_def - T_dep (s); constant beta * (13.49 - rate) * Gparam when DP is not hidden (T_dp >= opt0).
Flipped pairs = placement pairs of one topology whose order differs between the models."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r8_dep as D
rate = float(sys.argv[1]) if len(sys.argv) > 1 else 2.10
B = np.load(os.path.join(D.HERE, "r8_parts.npz"))["B"]
names = {0: "random", 1: "pipe-local", 2: "DP-local"}
for n in (16, 32, 64, 128):
    Bn = B[B[:, 0] == n]
    a = np.array([D.it(r[2:5], D.OPT) for r in Bn]); b = np.array([D.it(r[2:5], rate) for r in Bn])
    sav = a - b; hid = Bn[:, 3] < D.OPT * Bn[:, 4]
    const = D.BETA * (D.OPT - rate) * Bn[0, 4]
    flips = 0; fl_hid = 0; fl_kind = {}; dts = []
    for s in np.unique(Bn[:, 1]):
        m = np.where(Bn[:, 1] == s)[0]
        for ii, i in enumerate(m):
            for j in m[ii + 1:]:
                if (a[i] - a[j]) * (b[i] - b[j]) < 0:
                    flips += 1; fl_hid += hid[i] or hid[j]
                    k = tuple(sorted((names[int(Bn[i, 7])], names[int(Bn[j, 7])]))); fl_kind[k] = fl_kind.get(k, 0) + 1
                    dts.append(100 * abs(a[i] / a[j] - 1))
    print(f"N{n}: saving const {const:.3f} s for {np.mean(~hid)*100:.1f}% of placements; hidden-DP placements save "
          f"{sav[hid].min() if hid.any() else 0:.2f}-{sav[hid].max() if hid.any() else 0:.2f} s; flipped pairs {flips} "
          f"(with a hidden-DP member {fl_hid}), |gap under v3.1| max {max(dts) if dts else 0:.2f}%; kinds {fl_kind}")
