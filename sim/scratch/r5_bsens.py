"""Round 5 goal 2: v3.1 sensitivity to the fixed socket buffer b (sock_buf_mb) on generated topologies (seeds 1000-1999,
n = (8,16,32,64)[seed % 4], one random + one region-sorted placement): relative prediction change for b +-5% and across
the PP4 regime cliff (b 4.0 -> 3.99 MiB: 2b < A switches PP<=4 to the A > w cycles)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r5_smooth as SM
SS, T = SM.SS, SM.T
th = SM.TH["v3.1"]
rng = np.random.default_rng(7)
res = {k: [] for k in ("b-5%", "b+5%", "cliff 4.0->3.99")}; byN = {}
for seed in range(1000, 2000):
    n = (8, 16, 32, 64)[seed % 4]; t = T.make_topology(n, seed)
    for rm in SM.placements(t, rng).values():
        sp = SS.RunSpec(t["delay_ms"], t["bandwidth_gbps"], rm, pp=t["pp"], dp=t["dp"], layers=t["layers"])
        base = SS.predict(th, sp)
        for k, b in (("b-5%", 4.5 * 0.95), ("b+5%", 4.5 * 1.05)):
            t2 = list(th); t2[11] = b; v = SS.predict(t2, sp) / base - 1; res[k].append(abs(v)); byN.setdefault((k, n), []).append(abs(v))
        t2 = list(th); t2[11] = 4.0; t3 = list(th); t3[11] = 3.99
        v = SS.predict(t3, sp) / SS.predict(t2, sp) - 1; res["cliff 4.0->3.99"].append(abs(v)); byN.setdefault(("cliff", n), []).append(abs(v))
for k, v in res.items():
    v = np.array(v); print(f"{k:16s} mean |d| {100*v.mean():5.2f}%  p95 {100*np.quantile(v,0.95):5.2f}%  max {100*v.max():5.1f}%  >6% {100*np.mean(v>0.06):5.1f}%")
for k, v in sorted(byN.items()):
    print("  ", k, f"mean {100*np.mean(v):5.2f}% max {100*np.max(v):5.1f}%")
