import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r4_cand as C
H = C.H
with contextlib.redirect_stderr(io.StringIO()):
    m3, r3 = H.loto(C.V3, verbose=False)
    mh, rh = H.loto(C.make31() if (sys.argv[1:] or ["v31"])[0] == "v31" else C.make(sys.argv[1]), verbose=False)
rows = []
for a, b in zip(r3, rh):
    if a["topology"] == "notc": continue
    rows.append((a.get("group", a["topology"]), a["tag"], a["spec"].pp, 100 * (a["loo"] / a["measured"] - 1), 100 * (b["loo"] / b["measured"] - 1)))
import collections
g = collections.defaultdict(list)
for r in rows: g[(r[0], r[2])].append(r)
print("group PP n | v3 MAPE bias | cand MAPE bias")
for k, v in sorted(g.items()):
    e3 = np.array([r[3] for r in v]); eh = np.array([r[4] for r in v])
    print(f"{k[0]:22s} PP{k[1]} {len(v):2d} | {np.mean(abs(e3)):5.1f} {np.mean(e3):+5.1f} | {np.mean(abs(eh)):5.1f} {np.mean(eh):+5.1f}")
if "-v" in sys.argv:
    for r in sorted(rows, key=lambda r: -abs(r[4]))[:15]:
        print(f"  {r[1]:28s} PP{r[2]} v3 {r[3]:+5.1f} cand {r[4]:+5.1f}")
