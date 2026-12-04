import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
import cands as C, harness as H
kind = sys.argv[1]; lam0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
_, rv2 = H.loto(H.V2, verbose=False)
m, rc = H.loto(dict(name=kind, pb=C.make_pb(kind), extra=[("lam", lam0, 0, 3)]))
for a, b in sorted(zip(rv2, rc), key=lambda p: (p[0].get("group", p[0]["topology"]), p[0]["measured"])):
    if a["topology"] == "notc": continue
    print(f"{a.get('group', a['topology']):14s} {a['tag']:28s} meas {a['measured']:6.1f} v2 {100*(a['loo']/a['measured']-1):+6.1f}% cand {100*(b['loo']/b['measured']-1):+6.1f}%")
