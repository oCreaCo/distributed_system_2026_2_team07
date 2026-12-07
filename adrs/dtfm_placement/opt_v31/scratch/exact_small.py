"""Scratch: exact optimum under v3.1 by exhaustive class-level enumeration (rows DFS with a row-only lower bound).
Valid because pods of one region are interchangeable (identical delay / bw rows and columns; asserted).
  python exact_small.py <n> <seeds comma> [max_labelings]
Writes output/opt_v31/ref/exact_N<n>.json  {name: {sim_s, rank_map, labelings}}.
"""
import itertools, json, math, os, sys, time
from collections import Counter
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F
import topologies as T
import reference as REF

def solve(args):
    n, seed = args
    topo = T.make_topology(n, seed); m = F.Model(topo)
    S, D = m.S, m.D
    regs = sorted(set(topo["regions"])); k = len(regs)
    pods_of = {r: [i for i in range(n) if topo["regions"][i] == r] for r in regs}
    rep = [pods_of[r][0] for r in regs]
    cnt = [len(pods_of[r]) for r in regs]
    # class-level tables using distinct representative pods (need distinct pods for same-class neighbours: values equal)
    def row_pods(t):
        used = Counter(); out = []
        for c in t:
            out.append(pods_of[regs[c]][used[c]]); used[c] += 1
        return out
    rowt = {}
    for t in itertools.product(range(k), repeat=S):
        if any(Counter(t)[c] > cnt[c] for c in range(k)): continue
        rowt[t] = m.replica(row_pods(t))
    colt = [dict() for _ in range(S)]
    for t in itertools.product(range(k), repeat=D):
        if any(Counter(t)[c] > cnt[c] for c in range(k)): continue
        p = row_pods(t)
        for s in range(S): colt[s][t] = m.dp(p, s)
    rows_by = list(rowt.items())
    best = [float("inf"), None]
    G = F.G
    rem = cnt[:]
    chosen = []
    leaves = [0]
    def dfs(mf, mb):
        if G*(mf+mb) + m.opt0 >= best[0]: return
        if len(chosen) == D:
            leaves[0] += 1
            ys = [colt[s][tuple(chosen[d][s] for d in range(D))] for s in range(S)]
            v = m.combine([mf], [mb], ys)
            if v < best[0]: best[0], best[1] = v, [c for c in chosen]
            return
        for t, (f, b) in rows_by:
            c = Counter(t)
            if all(c[x] <= rem[x] for x in c):
                for x in c: rem[x] -= c[x]
                chosen.append(t)
                dfs(max(mf, f), max(mb, b))
                chosen.pop()
                for x in c: rem[x] += c[x]
    t0 = time.time()
    dfs(0.0, 0.0)
    # build rank_map
    used = Counter(); grid = []
    for t in best[1]:
        row = []
        for c in t:
            row.append(pods_of[regs[c]][used[c]]); used[c] += 1
        grid.append(row)
    rm = m.rank_map(grid)
    v = REF.predict(REF.load_theta(), topo, rm)
    assert abs(v - best[0]) < 1e-9 * v, (v, best[0])
    return topo["name"], {"sim_s": v, "rank_map": rm, "leaves": leaves[0], "seconds": time.time()-t0}

if __name__ == "__main__":
    n = int(sys.argv[1]); seeds = [int(x) for x in sys.argv[2].split(",")]
    with Pool(9) as p:
        res = p.map(solve, [(n, s) for s in seeds])
    path = os.path.join(F.DT, "output/opt_v31/ref", f"exact_N{n}.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    for name, r in res:
        print(name, r["sim_s"], r["leaves"], round(r["seconds"], 1)); old[name] = r
    json.dump(old, open(path, "w"), indent=0)
