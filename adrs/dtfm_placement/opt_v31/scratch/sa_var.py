"""Scratch: SA variants on the exact fast model; compare restart quality at fixed time per restart.
python sa_var.py <variant> <sec_per_restart> <restarts> <n:seed,...>"""
import math, os, random, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F
import topologies as T

def sa(m, regions, rng, seconds, opt, init=None):
    S, D, n = m.S, m.D, m.n
    if init is None:
        pods = list(range(n)); rng.shuffle(pods)
        grid = [pods[d*S:(d+1)*S] for d in range(D)]
    else:
        grid = [r[:] for r in init]
    fw, bw = [0.0]*D, [0.0]*D
    for d in range(D): fw[d], bw[d] = m.replica(grid[d])
    dps = [m.dp([grid[d][s] for d in range(D)], s) for s in range(S)]
    eps = opt.get("eps", 1e-3); pw = opt.get("pw", 0); ed = opt.get("ed", 0.0)
    smc = {}
    def colsm(s_):
        key = (s_, tuple(grid[d][s_] for d in range(D)))
        if key not in smc:
            smc[key] = F.dp_smooth(m, key[1], s_)
        return smc[key]
    def obj(fw, bw, dps):
        v = m.combine(fw, bw, dps)
        if ed:
            v += ed * sum(colsm(s_) for s_ in range(S)) / S
        if pw:
            # soft max via power mean
            fm = (sum(x**pw for x in fw)/D)**(1/pw); bm = (sum(x**pw for x in bw)/D)**(1/pw)
            ym = (sum(x**pw for x in dps)/S)**(1/pw)
            return F.G*(fm+bm) + max(m.opt0, ym) + m.beta*min(m.opt0, ym) + eps*v
        return v + eps*((sum(fw)+sum(bw))*F.G/D + sum(dps)/S)
    cur = obj(fw, bw, dps); best = m.combine(fw, bw, dps); bg = [r[:] for r in grid]
    T0, T1 = opt.get("T0", 0.05)*best, opt.get("T1", 5e-5)*best
    t0 = time.time(); it = 0; Tc = T0
    prep = opt.get("prep", 0.1); ptail = opt.get("ptail", 0.0)
    while True:
        it += 1
        if it % 256 == 0:
            fr = (time.time()-t0)/seconds
            if fr >= 1: break
            Tc = T0*(T1/T0)**fr
        r = rng.random()
        if D > 1 and r < prep:
            d1, d2 = rng.sample(range(D), 2)
            grid[d1], grid[d2] = grid[d2], grid[d1]; fw[d1], fw[d2] = fw[d2], fw[d1]; bw[d1], bw[d2] = bw[d2], bw[d1]
            nd = [m.dp([grid[d][s] for d in range(D)], s) for s in range(S)]
            new = obj(fw, bw, nd)
            if new <= cur or rng.random() < math.exp((cur-new)/Tc): cur, dps = new, nd
            else:
                grid[d1], grid[d2] = grid[d2], grid[d1]; fw[d1], fw[d2] = fw[d2], fw[d1]; bw[d1], bw[d2] = bw[d2], bw[d1]; continue
        elif D > 1 and r < prep + ptail:
            d1, d2 = rng.sample(range(D), 2); s0 = rng.randrange(1, S)
            if opt.get("seg"):
                s1 = rng.randrange(s0, S+1)
            else:
                s1 = S
            o1, o2 = grid[d1][:], grid[d2][:]
            grid[d1][s0:s1], grid[d2][s0:s1] = o2[s0:s1], o1[s0:s1]
            ofb = (fw[d1], bw[d1], fw[d2], bw[d2]); od = dps[:]
            fw[d1], bw[d1] = m.replica(grid[d1]); fw[d2], bw[d2] = m.replica(grid[d2])
            for s in range(s0, s1): dps[s] = m.dp([grid[d][s] for d in range(D)], s)
            new = obj(fw, bw, dps)
            if new <= cur or rng.random() < math.exp((cur-new)/Tc): cur = new
            else:
                grid[d1], grid[d2] = o1, o2; fw[d1], bw[d1], fw[d2], bw[d2] = ofb; dps = od; continue
        elif r < prep + ptail + opt.get("prot", 0.0):
            d1 = rng.randrange(D); i, j = sorted(rng.sample(range(S), 2))
            o1 = grid[d1][:]
            seg = o1[i:j+1]
            seg = seg[-1:] + seg[:-1] if rng.random() < 0.5 else seg[1:] + seg[:1]
            if all(regions[x] == regions[y] for x, y in zip(seg, o1[i:j+1])): continue
            grid[d1] = o1[:i] + seg + o1[j+1:]
            ofb = (fw[d1], bw[d1]); od = dps[:]
            fw[d1], bw[d1] = m.replica(grid[d1])
            for s_ in range(i, j+1): dps[s_] = m.dp([grid[d][s_] for d in range(D)], s_)
            new = obj(fw, bw, dps)
            if new <= cur or rng.random() < math.exp((cur-new)/Tc): cur = new
            else:
                grid[d1] = o1; fw[d1], bw[d1] = ofb; dps = od; continue
        else:
            d1, s1, d2, s2 = rng.randrange(D), rng.randrange(S), rng.randrange(D), rng.randrange(S)
            a, b = grid[d1][s1], grid[d2][s2]
            if regions[a] == regions[b]: continue
            grid[d1][s1], grid[d2][s2] = b, a
            old = (fw[d1], bw[d1], fw[d2], bw[d2], dps[s1], dps[s2])
            fw[d1], bw[d1] = m.replica(grid[d1])
            if d2 != d1: fw[d2], bw[d2] = m.replica(grid[d2])
            dps[s1] = m.dp([grid[d][s1] for d in range(D)], s1)
            if s2 != s1: dps[s2] = m.dp([grid[d][s2] for d in range(D)], s2)
            new = obj(fw, bw, dps)
            if new <= cur or rng.random() < math.exp((cur-new)/Tc): cur = new
            else:
                grid[d1][s1], grid[d2][s2] = a, b
                fw[d1], bw[d1], fw[d2], bw[d2], dps[s1], dps[s2] = old; continue
        tv = m.combine(fw, bw, dps)
        if tv < best - 1e-12: best, bg = tv, [r[:] for r in grid]
    return best, bg

VARS = {
 "base": {}, "hot": {"T0": 0.2}, "cold": {"T0": 0.01}, "tail": {"ptail": 0.1}, "seg": {"ptail": 0.15, "seg": 1},
 "pw8": {"pw": 8}, "pw16": {"pw": 16}, "eps0": {"eps": 0}, "eps1e-2": {"eps": 1e-2}, "lowT1": {"T1": 1e-6},
 "segpw": {"ptail": 0.15, "seg": 1, "pw": 16},
 "tail3": {"ptail": 0.3}, "tail5": {"ptail": 0.5}, "tailcold": {"ptail": 0.3, "T0": 0.01}, "tailpw": {"ptail": 0.3, "pw": 16},
 "tailhot": {"ptail": 0.3, "T0": 0.2},
 "c005": {"ptail": 0.3, "T0": 0.005}, "c01": {"ptail": 0.3, "T0": 0.01}, "c02": {"ptail": 0.3, "T0": 0.02},
 "cd01": {"ptail": 0.3, "T0": 0.01, "prep": 0.2, "ed": 0.01}, "cd03": {"ptail": 0.3, "T0": 0.01, "prep": 0.2, "ed": 0.03},
 "cd1": {"ptail": 0.3, "T0": 0.01, "prep": 0.2, "ed": 0.1},
 "crot": {"ptail": 0.3, "T0": 0.01, "prep": 0.2, "prot": 0.1}, "crot2": {"ptail": 0.25, "T0": 0.01, "prep": 0.2, "prot": 0.2},
 "c002": {"ptail": 0.3, "T0": 0.002}, "c01e": {"ptail": 0.3, "T0": 0.01, "eps": 0.01}, "c01p": {"ptail": 0.3, "T0": 0.01, "prep": 0.2},
 "te01": {"ptail": 0.3, "eps": 0.01}, "te05": {"ptail": 0.3, "eps": 0.05}, "te2": {"ptail": 0.3, "eps": 0.2},
 "te05h": {"ptail": 0.3, "eps": 0.05, "T0": 0.2}, "te2h": {"ptail": 0.3, "eps": 0.2, "T0": 0.2}, "tail3r": {"ptail": 0.3, "prep": 0.2},
}

def job(a):
    var, sec, R, n, seed = a
    topo = T.make_topology(n, seed); m = F.Model(topo); rng = random.Random(seed)
    return [sa(m, topo["regions"], rng, sec, VARS[var])[0] for _ in range(R)]

if __name__ == "__main__":
    var, sec, R = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    ts = [tuple(map(int, x.split(":"))) for x in sys.argv[4].split(",")]
    import json
    ref = {}
    for n in set(t[0] for t in ts):
        p = os.path.join(F.DT, "output/opt_v31/ref", f"ref_N{n}.json")
        if os.path.exists(p): ref.update(json.load(open(p)))
    with Pool(9) as p:
        res = p.map(job, [(var, sec, R, n, s) for n, s in ts])
    logs = []
    for (n, s), vals in zip(ts, res):
        rv = ref.get(f"N{n}_s{s}", {}).get("sim_s", min(vals))
        rv = min(rv, min(vals))
        rat = [v/rv for v in vals]
        logs += [math.log(x) for x in rat]
        print(f"N{n}_s{s}", " ".join(f"{x:.4f}" for x in rat))
    print(var, "mean ratio over restarts", math.exp(sum(logs)/len(logs)))
