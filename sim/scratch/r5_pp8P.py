"""Round 5: measured PP8 periods (fill from v3.1) vs candidate comm-only cycles (no compute)."""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
from r5_resid import TH, phase_rows
SS = R.SS; MiB = 1 << 20; A = SS.ACT_BYTES; NF = MiB; w = 4.5 * MiB
import json
PH = json.load(open(os.path.join(R.ROOT, "sim", "scratch", "r5_phases.json")))
th = list(TH); th[:4] = [0.0045, 0.0104, 0.0142, 0.0202]   # v31_ph fit
for dd in R.DATA:
    sp = dd["spec"]; rk = dd["ranks"]
    if sp.pp != 8 or sp.delay is None: continue
    S = 8; Tf = np.mean(PH[dd["tag"]]["Tf"]); Tb = np.mean(PH[dd["tag"]]["Tb"])
    rows = phase_rows(sp, th)
    out = [dd["tag"][:22]]
    for row, T in zip(rows, (Tf, Tb)):
        dl = np.array(row["dl"]) / 1e3; bw = np.array(row["bw"]) * 1e9 / 8; sh = np.array(row["sh"], bool)
        Pm = (T - row["fill"]) / (sp.M - 1)
        gs = 2 * dl + (A - w) / bw; gr = 2 * dl + (A - w - NF) / bw
        q = np.where(sh[1:-1], np.maximum(0, w - 2 * dl[1:] * bw[1:]) / bw[1:], 0)
        c1 = max((gr[:-1] + gs[1:] + q).max(), gs[0], gr[-1])          # v3.1 middle without compute
        c2 = (A / bw[:-1] + A / bw[1:]).max()                             # full in + out transmission serialized
        c3 = (gr[:-1] + A / bw[1:]).max()
        c4 = (A / bw).max()
        out.append(f"{row['ph']} Pm {1e3*Pm:6.1f} v31 {1e3*row['P']:6.1f} [{row['bind']:5s}] c {1e3*row['c']:4.1f} | g+g {1e3*c1:6.1f} A/Bin+A/Bout {1e3*c2:6.1f} gr+A/Bout {1e3*c3:6.1f} A/Bmin {1e3*c4:6.1f}")
    print(out[0]); print("   ", out[1]); print("   ", out[2])

print("\n--- per phase: hops and sum of window-limited transfer xw_in + xw_out (max over middle stages)")
for dd in R.DATA:
    sp = dd["spec"]; rk = dd["ranks"]
    if sp.pp != 8 or sp.delay is None: continue
    S = 8; Tf = np.mean(PH[dd["tag"]]["Tf"]); Tb = np.mean(PH[dd["tag"]]["Tb"])
    for row, T in zip(phase_rows(sp, th), (Tf, Tb)):
        dl = np.array(row["dl"]) / 1e3; bw = np.array(row["bw"]) * 1e9 / 8
        xw = A * np.maximum(1 / bw, 2 * dl / w)
        Pm = (T - row["fill"]) / (sp.M - 1)
        k = int(np.argmax(xw[:-1] + xw[1:]))
        print(f"{dd['tag'][:20]:20s} {row['ph']} Pm {1e3*Pm:6.1f} xw_in+xw_out {1e3*(xw[:-1]+xw[1:]).max():6.1f} (stage {k+1}) d {row['dl']} bw {row['bw']}")
