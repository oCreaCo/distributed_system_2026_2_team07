"""Exact (C, D) feasibility as DFS over hub-row prefixes, pruned by a walk-usage relaxation (round 2).

Node = hub prefix H[0..t]. Relaxation: non-hub rows are walks whose column s <= t is allowed by H[s] and column s > t
by any hub still reachable from H[t]; the hub suffix is one more walk from H[t]. Necessary condition: R non-hub
walk usage vectors + one hub-suffix usage vector sum exactly to the class counts left. At t = pp-1 it is exact.
"""
import sys, os, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)

B = 8


INNER = int(os.environ.get('INNER', '3000'))
LEAF = int(os.environ.get('LEAF', '20000'))


def make(k, cnt, pp, dp, Pm, Am):
    R = dp - 1
    GUARD = sum(1 << (B * a + B - 1) for a in range(k))
    unit = [1 << (B * a) for a in range(k)]
    FIELD = (1 << B) - 1
    cntp = sum(cnt[a] << (B * a) for a in range(k))

    def fits(v, capp):
        return ((capp | GUARD) - v) & GUARD == GUARD

    def walk_vecs(masks, capp, start=None):
        """usage vectors of walks with column s in masks[s]; start = fixed previous class (hub suffix)."""
        cur = {}
        if start is None:
            for a in range(k):
                if masks[0] >> a & 1 and fits(unit[a], capp):
                    cur[a] = {unit[a]}
            rng_ = range(1, len(masks))
        else:
            cur = {start: {0}}
            rng_ = range(0, len(masks))
        for s in rng_:
            ms = masks[s]
            nxt = {}
            for a, us in cur.items():
                for b in range(k):
                    if Pm[a] >> b & 1 and ms >> b & 1:
                        ub = unit[b]
                        tgt = None
                        for u in us:
                            v = u + ub
                            if fits(v, capp):
                                if tgt is None:
                                    tgt = nxt.setdefault(b, set())
                                tgt.add(v)
            cur = nxt
            if not cur:
                return []
        out = set()
        for us in cur.values():
            out |= us
        return list(out)

    def search(tl=10.0, rnd=None, stats=None):
        t0 = time.time()
        H = []
        nodes = [0, 0, 0]   # hub nodes, inner nodes, budget hits

        class Budget(Exception):
            pass

        def multisum(U, HU, remp, need_sol):
            lim = [nodes[1] + (LEAF if need_sol else INNER)]
            by = [[u for u in U if (u >> (B * a)) & FIELD] for a in range(k)]
            fail = set()
            sol = []

            def rec(res, left):
                if left == 0:
                    return res == 0
                if res in fail:
                    return False
                nodes[1] += 1
                if nodes[1] > lim[0]:
                    raise Budget
                if nodes[1] & 1023 == 0 and time.time() - t0 > tl:
                    raise TimeoutError
                best = None
                for a in range(k):
                    if (res >> (B * a)) & FIELD:
                        if best is None or len(by[a]) < len(by[best]):
                            best = a
                if best is None:
                    return False
                rg = res | GUARD
                for u in by[best]:
                    r2 = rg - u
                    if r2 & GUARD == GUARD:
                        sol.append(u)
                        if rec(r2 ^ GUARD, left - 1):
                            return True
                        sol.pop()
                fail.add(res)
                return False
            try:
                for hv in HU:
                    if fits(hv, remp):
                        if rec(remp - hv, R):
                            return sol
            except Budget:
                nodes[2] += 1
                return None if need_sol else "?"
            return None

        def node(t, usedp):
            # usedp: packed hub usage of H[0..t]
            nodes[0] += 1
            remp = cntp - usedp
            # future hubs reachable from H[t]
            masks = [Am[s][H[s]] for s in range(t + 1)]
            reach = 1 << H[t]
            for s in range(t + 1, pp):
                nr = 0
                for a in range(k):
                    if reach >> a & 1:
                        nr |= Pm[a]
                reach = nr
                m = 0
                for h in range(k):
                    if reach >> h & 1:
                        m |= Am[s][h]
                masks.append(m)
            U = walk_vecs(masks, remp)
            if not U:
                return None
            HU = walk_vecs([(1 << k) - 1] * (pp - 1 - t), remp, H[t]) if t < pp - 1 else [0]
            sol = multisum(U, HU, remp, t == pp - 1)
            if sol is None:
                return None
            if t == pp - 1:
                return sol
            hubs = [b for b in range(k) if Pm[H[t]] >> b & 1 and fits(unit[b], remp)]
            if rnd is not None:
                rnd.shuffle(hubs)
            for b in hubs:
                H.append(b)
                r = node(t + 1, usedp + unit[b])
                if r is not None:
                    return r
                H.pop()
            return None

        try:
            hubs0 = list(range(k))
            if rnd is not None:
                rnd.shuffle(hubs0)
            for h in hubs0:
                H[:] = [h]
                r = node(0, unit[h])
                if r is not None:
                    if stats is not None:
                        stats.update(nodes=nodes[:])
                    return list(H), r
            res = None
        except TimeoutError:
            res = "TO"
        if stats is not None:
            stats.update(nodes=nodes[:])
        return res

    return search


if __name__ == "__main__":
    import exact_milp as E, topologies as T, optima
    from cd_analysis import cd
    opt = optima.load()
    TL = float(os.environ.get("TL", "20"))
    for nm in sys.argv[1:]:
        n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
        k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
        C, D, _, g = cd(topo, opt[nm]["rank_map"])
        Ds = sorted({float(tdp[e][r][h]) for e in range(3) for r in range(k) for h in range(k) if tdp[e][r][h] < 1e300})
        Dlow = max([d for d in Ds if d < D * (1 - 1e-9)] or [0])
        for lab, DD in (("D*", D), ("D-1", Dlow)):
            Cx, Dx = C * (1 + 1e-12), DD * (1 + 1e-12)
            Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
            Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
            search = make(k, cnt, pp, dp, Pm, Am)
            st = {}
            t = time.time(); r = search(TL, None, st)
            out = "found hub %s" % r[0] if isinstance(r, tuple) else r
            print(nm, lab, out, f"{time.time()-t:.2f}s", st, flush=True)
