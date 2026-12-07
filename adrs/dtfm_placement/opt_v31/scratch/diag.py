import sys, random, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F, topologies as T, sa_var
n, seed, var, sec, R = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), int(sys.argv[5])
topo = T.make_topology(n, seed); m = F.Model(topo); rng = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 1)
regs = sorted(set(topo["regions"])); lab = {r: chr(65+i) for i, r in enumerate(regs)}
for r in range(R):
    v, g = sa_var.sa(m, topo["regions"], rng, sec, sa_var.VARS[var])
    print("value", v)
    for d in range(m.D):
        f, b = m.replica(g[d]); print("".join(lab[topo["regions"][p]] for p in g[d]), f"{f:.3f} {b:.3f}")
    print("dp", [round(m.dp([g[d][s] for d in range(m.D)], s), 2) for s in range(m.S)])
