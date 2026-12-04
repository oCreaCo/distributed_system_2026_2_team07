"""Prototype: local search over hub rows; score = deepest column the hub-fixed inner DFS reaches (max over a few
randomized tries); success when the inner DFS completes. Start: prog_c's hub row. Target: optimum's (C*, D*)."""
import sys, os, time, random, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T, optima
from cd_analysis import cd
opt = optima.load()

def inner(k, pp, R, Pm, Am, cnt, H, tl, rnd):
    rem = list(cnt)
    for h in H:
        rem[h] -= 1
    if min(rem) < 0:
        return False, -1
    popm = [[r for r in range(k) if m >> r & 1] for m in range(1 << k)]
    t0 = time.time(); best = [0]; nodes = [0]; fail = set()
    def gen(s, prev):
        amask = Am[s][H[s]]
        y = [0] * k
        if prev is None:
            allowed = [r for r in popm[amask] if rem[r] > 0]; rnd.shuffle(allowed)
            def rec(i, left):
                if left == 0:
                    yield y[:]; return
                if i == len(allowed): return
                r = allowed[i]
                for v in range(min(left, rem[r]), -1, -1):
                    y[r] = v; yield from rec(i + 1, left - v)
                y[r] = 0
            yield from rec(0, R); return
        src = [a for a in range(k) if prev[a]]; rnd.shuffle(src)
        succ = []
        for a in src:
            lst = [b for b in popm[Pm[a] & amask] if rem[b] > 0]
            if not lst: return
            rnd.shuffle(lst)
            if a in lst and rnd.random() < 0.8:
                lst.remove(a); lst.insert(0, a)
            succ.append(lst)
        seen = set()
        def rec2(i):
            if i == len(src):
                t = tuple(y)
                if t not in seen:
                    seen.add(t); yield list(t)
                return
            lst = succ[i]
            def dist(j, left):
                if left == 0:
                    yield from rec2(i + 1); return
                if j == len(lst): return
                b = lst[j]; lo = left if j == len(lst) - 1 else 0
                for v in range(min(left, rem[b] - y[b]), lo - 1, -1):
                    y[b] += v; yield from dist(j + 1, left - v); y[b] -= v
            yield from dist(0, prev[src[i]])
        yield from rec2(0)
    def dfs(s, yprev):
        best[0] = max(best[0], s)
        if s == pp: return True
        nodes[0] += 1
        if nodes[0] & 31 == 0 and time.time() - t0 > tl: raise TimeoutError
        key = (s, tuple(yprev) if yprev else None, tuple(rem))
        if key in fail: return False
        for y in gen(s, yprev):
            for r in range(k): rem[r] -= y[r]
            ok = dfs(s + 1, y)
            for r in range(k): rem[r] += y[r]
            if ok: return True
        fail.add(key); return False
    try:
        ok = dfs(0, None)
    except TimeoutError:
        ok = False
    return ok, best[0]

for nm in (sys.argv[2:] if __name__ == "__main__" else []):
    budget = float(sys.argv[1])
    n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
    k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]; R = dp - 1
    C, D, _, g = cd(topo, opt[nm]["rank_map"]); C *= 1 + 1e-12; D *= 1 + 1e-12
    Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
    Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= D) for h in range(k)] for s in range(pp)]
    H = list(cd(topo, json.load(open(os.path.join(HERE, "rm_prog_c_%s.json" % nm))))[3][0])
    rnd = random.Random(0); t = time.time()
    def score(H):
        if any(not Pm[H[s]] >> H[s + 1] & 1 for s in range(pp - 1)): return False, -1
        bestd = -1
        for _ in range(2):
            ok, d = inner(k, pp, R, Pm, Am, cnt, H, 0.03, rnd)
            if ok: return True, pp
            bestd = max(bestd, d)
        return False, bestd
    ok, cur = score(H); it = 0
    while not ok and time.time() - t < budget:
        it += 1
        H2 = H[:]
        for _ in range(1 + (rnd.random() < 0.3)):
            H2[rnd.randrange(pp)] = rnd.randrange(k)
        ok2, d2 = score(H2)
        if ok2 or d2 >= cur or rnd.random() < 0.05:
            H, cur, ok = H2, d2, ok2
    print(nm, "found" if ok else "NOT", f"{time.time()-t:.1f}s it={it} depth={cur}", "hub", H, "opt hub", g[0], flush=True)
