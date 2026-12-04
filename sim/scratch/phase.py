"""Scratch: measured per-slot pipeline phase times vs simple link features, per replica."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import fit as FIT, stepsim as SS
summ = json.load(open(os.path.join(ROOT, "A100_results", "summary.json")))
runs = FIT.load()
ACT = SS.ACT_BYTES
def tau(sp, a, b, eff=1.0):
    return sp.delay[a, b] / 1e3 + ACT / (sp.bw[a, b] * 1e9 / 8 * eff)
rows = []
for r in runs:
    sp = r["spec"]; S = sp.pp
    if sp.delay is None: continue
    ranks = summ[r["tag"]]["ranks"] if r["tag"] in summ else {}
    slots = sp.M + S - 1
    out = []
    for d in range(sp.dp):
        rk_first = str(d * S); rk_last = str(d * S + S - 1)
        f_last = ranks.get(rk_last, {}).get("fwd"); b_first = ranks.get(rk_first, {}).get("bwd")
        taus = [tau(sp, sp.pod[(s, d)], sp.pod[(s + 1, d)]) for s in range(S - 1)]
        lats = [sp.delay[sp.pod[(s, d)], sp.pod[(s + 1, d)]] / 1e3 for s in range(S - 1)]
        out.append((f_last and f_last / slots, b_first and b_first / slots, taus, lats))
    rows.append((r, out))
    if len(sys.argv) > 1 and sys.argv[1] not in r["tag"]: continue
    s = f"{r['tag']:26s} pp{S}dp{sp.dp} "
    for f, b, t, l in out:
        f = f or 0; b = b or 0
        s += f"| f {f:.3f} b {b:.3f} b-f {b-f:+.3f} maxτ {max(t):.3f} sumadj {max([t[i]+t[i+1] for i in range(len(t)-1)] or [t[0]]):.3f} Σlat {sum(l):.3f} "
    print(s)
