"""Scratch: program-like search (total seconds split into R restarts, best-of) for a SA variant, vs the reference.
python sa_prog.py <variant> <total_sec> <R> <n> <seed_lo> <seed_hi> [reheat]
reheat=1: restarts after the first start from the best grid so far with T0 scaled by 0.2."""
import math, os, random, sys, json
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F, topologies as T, sa_var

def chunk_init(m, regions, rng, tries, by_column=False):
    """best of `tries` random region orders (plus 2-swap descent), pods filled row-major along the order."""
    regs = sorted(set(regions)); n = m.n; S, D = m.S, m.D
    pods_of = {r: [i for i in range(n) if regions[i] == r] for r in regs}
    def build(order):
        seq = [p for r in order for p in pods_of[r]]
        if by_column:
            return [[seq[s * D + d] for s in range(S)] for d in range(D)]
        return [seq[d*S:(d+1)*S] for d in range(D)]
    best = None
    for _ in range(tries):
        order = regs[:]; rng.shuffle(order)
        v = m.full(build(order))
        improved = True
        while improved:
            improved = False
            for i in range(len(order)):
                for j in range(i+1, len(order)):
                    o = order[:]; o[i], o[j] = o[j], o[i]
                    w = m.full(build(o))
                    if w < v - 1e-12: order, v, improved = o, w, True
        if best is None or v < best[0]: best = (v, build(order))
    return best

def job(a):
    var, tot, R, n, seed, reheat = a
    topo = T.make_topology(n, seed); m = F.Model(topo); rng = random.Random(seed + 99)
    best = (float("inf"), None)
    for r in range(R):
        opt = dict(sa_var.VARS[var])
        init = None
        if reheat == 1 and r > 0 and r % 2 == 1:
            init = best[1]; opt["T0"] = opt.get("T0", 0.05) * 0.2
        if reheat == 2:
            init = chunk_init(m, topo["regions"], rng, 3)[1]; opt["T0"] = opt.get("T0", 0.05) * 0.2
        if reheat == 3:
            init = chunk_init(m, topo["regions"], rng, 3)[1]
        v, g = sa_var.sa(m, topo["regions"], rng, tot / R, opt, init=init)
        if v < best[0]: best = (v, g)
    return f"N{n}_s{seed}", best[0]

if __name__ == "__main__":
    var, tot, R, n, lo, hi = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    reheat = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    ref = json.load(open(os.path.join(F.DT, "output/opt_v31/ref", f"ref_N{n}.json")))
    with Pool(9) as p:
        res = p.map(job, [(var, tot, R, n, s, reheat) for s in range(lo, hi + 1)])
    logs = []
    for name, v in res:
        logs.append(math.log(v / ref[name]["sim_s"]))
    print(var, tot, R, reheat, f"N{n} geomean {math.exp(sum(logs)/len(logs)):.5f} off {sum(l>5e-4 for l in logs)}/{len(logs)} "
          f"max {math.exp(max(logs)):.4f} min {math.exp(min(logs)):.4f}")
