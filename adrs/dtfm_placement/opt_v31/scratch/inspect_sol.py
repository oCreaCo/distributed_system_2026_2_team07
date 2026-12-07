"""Scratch: print a reference solution as a region grid with per-replica/stage times."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F
import topologies as T
n, seed = int(sys.argv[1]), int(sys.argv[2])
src = sys.argv[3] if len(sys.argv) > 3 else None
topo = T.make_topology(n, seed)
m = F.Model(topo)
if src:
    rm = json.load(open(src))[topo["name"]]["rank_map"]
else:
    rm = json.load(open(os.path.join(F.DT, "output/opt_v31/ref", f"ref_N{n}.json")))[topo["name"]]["rank_map"]
g = m.grid_from_rank_map(rm)
regs = sorted(set(topo["regions"]))
lab = {r: chr(65 + i) for i, r in enumerate(regs)}
from collections import Counter
print({lab[r]: (r, c) for r, c in Counter(topo["regions"]).items()})
for i, a in enumerate(regs):
    print(lab[a], " ".join(f"{topo['delay_ms'][topo['regions'].index(a)][topo['regions'].index(b)]:6.1f}/{topo['bandwidth_gbps'][topo['regions'].index(a)][topo['regions'].index(b)]:5.2f}" for b in regs))
for d in range(m.D):
    f, b = m.replica(g[d])
    print("".join(lab[topo["regions"][p]] for p in g[d]), f"fwd {f:.3f} bwd {b:.3f}")
print("dp", [round(m.dp([g[d][s] for d in range(m.D)], s), 3) for s in range(m.S)], "opt0", round(m.opt0, 3))
print("total", m.full(g))
