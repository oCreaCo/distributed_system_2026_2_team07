"""Pure-Python exact (C, D) feasibility: DFS over hub-row prefixes, pruned by an LP relaxation solved by column
generation (pricing = max-weight walk DP), with Farkas certificates reused as nogoods; leaves solved exactly by
the walk-usage multiset sum (round 2).

Relaxation at hub prefix H[0..t]: non-hub rows are walks (pipe <= C between consecutive columns) whose class in
column s <= t is allowed by hub H[s] and in s > t by any hub reachable from H[t]; the hub suffix is one more walk
from H[t]. LP: x_w >= 0 for walks, z_v >= 0 for hub suffixes, sum x = R, sum z = 1, usage(x) + usage(z) = rem.
"""
import time

B = 8
EPS = 1e-9
import os as _os
LP_IN_LEAF = int(_os.environ.get("LPLEAF", "1"))
TRACE = None
LEAF_LOG = None


def make_solver(k, cnt, pp, dp, Pm, Am, max_certs=64):
    R = dp - 1
    m = k + 2
    GUARD = sum(1 << (B * a + B - 1) for a in range(k))
    FIELD = (1 << B) - 1
    unit = [1 << (B * a) for a in range(k)]
    FULLM = (1 << k) - 1
    pmask_list = [[b for b in range(k) if Pm[a] >> b & 1] for a in range(k)]
    succ_of_mask = [0] * (1 << k)
    for mm in range(1, 1 << k):
        low = mm & -mm
        succ_of_mask[mm] = succ_of_mask[mm ^ low] | Pm[low.bit_length() - 1]

    def fits(v, capp):
        return ((capp | GUARD) - v) & GUARD == GUARD

    def best_walk(w, masks, start):
        """max sum of w[class] over walks with column s class in masks[s]; start = previous class or None.
        Returns (value, usage list) or (None, None)."""
        if not masks:
            return 0.0, [0] * k
        NEG = -1e18
        val = [NEG] * k
        back = []
        if start is None:
            for a in range(k):
                if masks[0] >> a & 1:
                    val[a] = w[a]
            back.append(None)
        else:
            bp = [-1] * k
            for b in pmask_list[start]:
                if masks[0] >> b & 1:
                    val[b] = w[b]
                    bp[b] = start
            back.append(bp)
        for s in range(1, len(masks)):
            ms = masks[s]
            nv = [NEG] * k
            bp = [-1] * k
            for a in range(k):
                va = val[a]
                if va == NEG:
                    continue
                for b in pmask_list[a]:
                    if ms >> b & 1:
                        x = va + w[b]
                        if x > nv[b]:
                            nv[b] = x
                            bp[b] = a
            val = nv
            back.append(bp)
        a = max(range(k), key=lambda i: val[i])
        if val[a] == NEG:
            return None, None
        best = val[a]
        use = [0] * k
        for s in range(len(masks) - 1, -1, -1):
            use[a] += 1
            if s > 0:
                a = back[s][a]
        return best, use

    def lp_feasible(masks, hub_last, nfut, rem, Rn=R):
        """Phase-1 simplex by column generation. Returns (True, None), (False, y) with y a Farkas certificate,
        or (None, None) if inconclusive (iteration cap)."""
        b = list(rem) + [Rn, 1]
        # basis: list of columns (None = artificial i), Binv m x m, xB
        Binv = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
        bcols = [None] * m
        xB = [float(v) for v in b]
        cB = [1.0] * m
        fut_masks = [FULLM] * nfut
        for it in range(300):
            y = [sum(cB[i] * Binv[i][j] for i in range(m)) for j in range(m)]
            obj = sum(cB[i] * xB[i] for i in range(m))
            if obj < 1e-7:
                return True, [(xB[i], bcols[i]) for i in range(m) if bcols[i] is not None and xB[i] > 1e-9]
            v1, u1 = best_walk(y, masks, None)
            if v1 is None:
                return False, None
            r1 = v1 + y[k]
            if nfut:
                v2, u2 = best_walk(y, fut_masks, hub_last)
                if v2 is None:
                    return False, None
                r2 = v2 + y[k + 1]
            else:
                r2, u2 = y[k + 1], [0] * k
            if r1 >= r2:
                rc, col = r1, u1 + [1, 0]
            else:
                rc, col = r2, u2 + [0, 1]
            if rc <= 1e-9:
                return False, y
            d = [sum(Binv[i][j] * col[j] for j in range(m) if col[j]) for i in range(m)]
            piv = -1
            best = None
            for i in range(m):
                if d[i] > 1e-11:
                    q = xB[i] / d[i]
                    if best is None or q < best - 1e-12:
                        best, piv = q, i
            if piv < 0:
                return None, None
            dp_ = d[piv]
            rowp = [v / dp_ for v in Binv[piv]]
            xp = xB[piv] / dp_
            for i in range(m):
                if i != piv and d[i] != 0.0:
                    f = d[i]
                    Bi = Binv[i]
                    for j in range(m):
                        Bi[j] -= f * rowp[j]
                    xB[i] -= f * xp
                    if xB[i] < 0:
                        xB[i] = 0.0
            Binv[piv] = rowp
            xB[piv] = xp
            cB[piv] = 0.0
            bcols[piv] = col
        return None, None

    predl = [[a for a in range(k) if Pm[a] >> b & 1] for b in range(k)]
    NEGV = -1e18

    def walk_val(w, masks):
        """value-only version of best_walk(w, masks, None)"""
        m0 = masks[0]
        val = [w[a] if m0 >> a & 1 else NEGV for a in range(k)]
        for s in range(1, len(masks)):
            ms = masks[s]
            nv = [NEGV] * k
            for b in range(k):
                if ms >> b & 1:
                    best = NEGV
                    for a in predl[b]:
                        if val[a] > best:
                            best = val[a]
                    if best > NEGV:
                        nv[b] = best + w[b]
            val = nv
        return max(val)

    def cert_kills(cert, masks, hub_last, nfut, rem, Rn=R):
        y, suf = cert
        rhs = sum(y[a] * rem[a] for a in range(k)) + y[k] * Rn + y[k + 1]
        if rhs <= 1e-7:
            return False
        if nfut:
            key = (hub_last, nfut)
            v2 = suf.get(key)
            if v2 is None:
                v2, _ = best_walk(y, [FULLM] * nfut, hub_last)
                v2 = NEGV if v2 is None else v2
                suf[key] = v2
            if v2 + y[k + 1] > 1e-9:
                return False
        elif y[k + 1] > 1e-9:      # the hub "column" is then the zero vector with z = 1
            return False
        v1 = walk_val(y, masks)
        if v1 > NEGV / 2 and v1 + y[k] > 1e-9:
            return False
        return True

    leaf_cache = {}
    cntp_all = sum(cnt[a] << (B * a) for a in range(k))

    def leaf_data(masks):
        """walk usage vectors (capped by the class counts) for a mask sequence, with witnesses; cached with a
        set of residuals proved infeasible (valid for any leaf with the same masks)."""
        key = tuple(masks)
        d = leaf_cache.get(key)
        if d is not None:
            return d
        cur = {}
        for a in range(k):
            if masks[0] >> a & 1:
                cur.setdefault(a, {})[unit[a]] = (a,)
        for s in range(1, pp):
            ms = masks[s]
            nxt = {}
            for a, us in cur.items():
                for b in pmask_list[a]:
                    if ms >> b & 1:
                        ub = unit[b]
                        tgt = None
                        for u, path in us.items():
                            v = u + ub
                            if fits(v, cntp_all):
                                if tgt is None:
                                    tgt = nxt.setdefault(b, {})
                                if v not in tgt:
                                    tgt[v] = path + (b,)
            cur = nxt
        wit = {}
        for us in cur.values():
            for u, path in us.items():
                wit.setdefault(u, path)
        U = list(wit)
        by = [[u for u in U if (u >> (B * a)) & FIELD] for a in range(k)]
        mx = [max([(u >> (B * a)) & FIELD for u in U] or [0]) for a in range(k)]
        mn = [min([(u >> (B * a)) & FIELD for u in U] or [0]) for a in range(k)]
        d = (wit, by, mx, mn, set())
        leaf_cache[key] = d
        return d

    def exact_leaf(H, rem, deadline, node_cap, support=None, hub_free=False):
        """R walks under the full hub row summing to rem; returns rows (lists of classes), None (infeasible)
        or 'TO' (node cap / time). hub_free: the masks do not depend on the hub (H = any class per column);
        the hub row is then one more walk chosen here, and the result includes it first."""
        masks = [Am[s][H[s]] for s in range(pp)]
        wit, by, mx, mn, fail = leaf_data(masks)
        remp = sum(rem[a] << (B * a) for a in range(k))
        sol = []
        nodes = [0]
        pref = {}
        if support:
            for x, col in support:
                if col[k] == 1:
                    pref[sum(col[a] << (B * a) for a in range(k))] = x
        order = [sorted(lst, key=lambda u: -pref.get(u, 0.0)) for lst in by] if pref else by
        lcerts = []

        def lp_prune(res, left):
            r = [(res >> (B * a)) & FIELD for a in range(k)]
            for y in lcerts:
                if cert_kills(y, masks, None, 0, r, left):
                    return True
            ok, y = lp_feasible(masks, None, 0, r, left)
            if ok is False and y is not None:
                lcerts.insert(0, (y, {}))
                if len(lcerts) > 32:
                    lcerts.pop()
            if ok:
                sup = {}
                for x, col in y:
                    if col[k] == 1:
                        u = sum(col[a] << (B * a) for a in range(k))
                        if u in wit:
                            sup[u] = sup.get(u, 0.0) + x
                return sup
            return ok is False

        def rec(res, left):
            if left == 0:
                return res == 0
            if res in fail:
                return False
            nodes[0] += 1
            if nodes[0] > node_cap or (nodes[0] & 63 == 0 and time.time() > deadline):
                raise TimeoutError
            sup = None
            if LP_IN_LEAF and 2 <= left < R:
                pr = lp_prune(res, left)
                if pr is True:
                    fail.add(res)
                    return False
                if pr:
                    sup = pr
            bst = None
            nb = 0
            for a in range(k):
                ra = (res >> (B * a)) & FIELD
                if ra > left * mx[a] or ra < left * mn[a]:
                    fail.add(res)
                    return False
                if ra and (bst is None or len(by[a]) < nb):
                    bst, nb = a, len(by[a])
            if bst is None:
                fail.add(res)
                return False
            rg = res | GUARD
            cands = order[bst]
            if sup:
                first = sorted((u for u in sup if (u >> (B * bst)) & FIELD), key=lambda u: -sup[u])
                fs = set(first)
                cands = first + [u for u in cands if u not in fs]
            for u in cands:
                r2 = rg - u
                if r2 & GUARD == GUARD:
                    sol.append(u)
                    if rec(r2 ^ GUARD, left - 1):
                        return True
                    sol.pop()
            fail.add(res)
            return False
        try:
            if hub_free:
                hw = leaf_data([FULLM] * pp)[0]
                hv = list(hw)
                if pref:
                    hv.sort(key=lambda u: -pref.get(u, 0.0))
                for u in hv:
                    if fits(u, remp) and rec(remp - u, R):
                        return [list(hw[u])] + [list(wit[x]) for x in sol]
                return None
            if rec(remp, R):
                return [list(wit[u]) for u in sol]
        except TimeoutError:
            return "TO"
        return None

    def search(tl, rnd=None, stats=None, hub_order=None, leaf_cap=20000):
        """returns grid (dp x pp classes), None (proved infeasible) or 'TO'."""
        t0 = time.time()
        deadline = t0 + tl
        certs = []
        st = {"nodes": 0, "lp": 0, "cert": 0, "leaf": 0, "inc": 0, "leaf_fail": 0}
        H = []
        rem = list(cnt)
        incomplete = [False]

        def node(t):
            st["nodes"] += 1
            if time.time() > deadline:
                raise TimeoutError
            masks = [Am[s][H[s]] for s in range(t + 1)]
            reach = 1 << H[t]
            for s in range(t + 1, pp):
                reach = succ_of_mask[reach]
                mk = 0
                for h in range(k):
                    if reach >> h & 1 and rem[h] > 0:
                        mk |= Am[s][h]
                masks.append(mk)
            nfut = pp - 1 - t
            tr = TRACE is not None and list(TRACE[:t + 1]) == H
            for y in certs:
                if cert_kills(y, masks, H[t], nfut, rem):
                    st["cert"] += 1
                    if tr:
                        print("TRACE cert kill at", H, "y", [round(v, 4) for v in y], "masks", masks, "rem", rem)
                    return None
            st["lp"] += 1
            ok, y = lp_feasible(masks, H[t], nfut, rem)
            if tr:
                print("TRACE lp at", H, ok, y if ok is not True else "", "masks", masks, "rem", rem)
            if ok is False:
                if y is not None:
                    certs.insert(0, (y, {}))
                    if len(certs) > max_certs:
                        certs.pop()
                return None
            if ok is None:
                st["inc"] += 1
            if t == pp - 1:
                st["leaf"] += 1
                rows = exact_leaf(H, rem, min(deadline, time.time() + max(0.1, tl / 20)), leaf_cap, y if ok else None)
                if rows is None or rows == "TO":
                    st["leaf_fail"] += 1
                    if LEAF_LOG is not None:
                        LEAF_LOG.append((list(H), list(rem), rows))
                    if rows == "TO":
                        incomplete[0] = True
                    return None
                return [list(H)] + rows
            ch = [b for b in pmask_list[H[t]] if rem[b] > 0]
            if rnd is not None:
                rnd.shuffle(ch)
            else:
                ch.sort(key=lambda b: (b != H[t], -rem[b]))
            for b in ch:
                H.append(b)
                rem[b] -= 1
                r = node(t + 1)
                rem[b] += 1
                H.pop()
                if r is not None:
                    return r
            return None

        res = None
        if all(len(set(Am[s_])) == 1 for s_ in range(pp)):
            # the gradient threshold does not depend on the hub: hub row = one more free walk
            ok, y = lp_feasible([Am[s_][0] for s_ in range(pp)], None, 0, [cnt[a] for a in range(k)], R + 1)
            if ok is False:
                res = None
            else:
                r = exact_leaf([0] * pp, list(cnt), deadline, 10 ** 9, None, True)
                res = "TO" if r == "TO" else r
            if stats is not None:
                st["time"] = round(time.time() - t0, 3)
                st["hubfree"] = 1
                stats.update(st)
            return res
        try:
            hubs0 = list(hub_order) if hub_order is not None else sorted(range(k), key=lambda h: -cnt[h])
            if rnd is not None and hub_order is None:
                rnd.shuffle(hubs0)
            for h in hubs0:
                H[:] = [h]
                rem[h] -= 1
                rows = node(0)
                if rows is not None:
                    rem[h] += 1
                    res = rows
                    break
                rem[h] += 1
                H[:] = []
            else:
                res = "TO" if incomplete[0] else None
        except TimeoutError:
            res = "TO"
        if stats is not None:
            st["time"] = round(time.time() - t0, 3)
            stats.update(st)
        return res

    return search


if __name__ == "__main__":
    import os
    import sys
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
    import exact_milp as E, topologies as T, optima
    from cd_analysis import cd
    opt = optima.load()
    TL = float(os.environ.get("TL", "30"))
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
            search = make_solver(k, cnt, pp, dp, Pm, Am)
            st = {}
            r = search(TL, None, st)
            if isinstance(r, list):
                # verify
                okc = all(pipe[r[d][s]][r[d][s + 1]] <= Cx for d in range(dp) for s in range(pp - 1))
                okd = all(tdp[E.stage_class(s, pp)][r[d][s]][r[0][s]] <= Dx for d in range(1, dp) for s in range(pp))
                okn = sorted(x for row in r for x in row) == sorted(a for a in range(k) for _ in range(cnt[a]))
                out = f"found valid={okc and okd and okn}"
            else:
                out = str(r)
            print(nm, lab, out, st, flush=True)
