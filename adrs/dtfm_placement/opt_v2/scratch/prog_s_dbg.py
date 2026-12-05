"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

opt_v2 round 2 (2026-12-05): agent_cc's program (output/agent_cc/best_program.py) adapted to the corrected
simulator, with an exact pure-Python feasibility solver for the bottleneck thresholds and a link model fitted to
cost_fn. Bottleneck-threshold construction on a class-level grid, then budgeted refinement.

1. GPUs with identical link profiles are grouped into classes (regions); any two GPUs of a class are
   interchangeable, so a placement is a dp x pp grid of class labels (row = replica, column = stage, row 0 = hub).
2. The iteration time is dominated by two bottlenecks: C, the slowest pipeline link used by any row (paid on every
   micro-batch), and D, the slowest gradient link from a GPU of a column to that column's hub. A threshold search
   (simulated annealing on violation counts) under three gradient-size hypotheses gives Pareto candidates (C, D),
   which are scored with cost_fn.
3. T ~ a*C + b*D + c is fitted to the cost_fn values. The link model is fitted at the same time (coordinate
   descent on the fit residual): activation size and TCP window (the task statement gives "8 MB", "~10 MB"),
   gradient bandwidth efficiency, extra gradient of the first / last stage (embedding / output layer). The
   gradient of a middle stage is 24 / pp layers of GPT-3 XL (hidden 2048). Banded constructions and a surrogate SA
   add candidates.
4. Exact staircase: for each pipeline threshold C (ascending) the smallest D is found by bisection with
   make_solver (exact feasibility: DFS over hub rows with an LP relaxation solved by column generation, Farkas
   certificates as nogoods, exact multiset sum of walk usage vectors at the leaves), restricted to pairs the
   surrogate rates at most 0.5% worse than the best so far. Three passes with growing time per check (cheap proofs
   first); a large-neighbourhood repair is the fallback for undecided checks in the last pass. The link model is
   refitted with the new cost_fn values and the staircase redone if the fit changed. Then the best grid's C is
   re-solved under nearby gradient-size hypotheses (near-tie links); cost_fn decides.
5. The remaining budget goes to cost_fn hill climbing (class swaps, hub-row swaps, row segment reversal).
"""
import math
import random
import time


# EVOLVE-BLOCK-START
B = 8           # bits per class in packed usage vectors


def make_solver(k, cnt, pp, dp, Pm, Am, max_certs=64):
    """Exact feasibility of thresholds (C, D) on the class grid, given as bitmasks: Pm[a] = classes b with
    pipe(a, b) <= C, Am[s][h] = classes allowed as members of column s when its hub is h. Returns search(tl):
    a grid (row 0 = hub), None (proved infeasible) or "TO".

    Given the hub row, the other rows are independent walks (column s class in Am[s][hub_s], consecutive pairs
    in Pm) coupled only by the class counts. The search is a DFS over hub-row prefixes; each prefix is pruned by
    the LP relaxation (R walks + one hub-suffix walk whose usage vectors sum to the counts left; future columns
    allow any member a reachable hub allows), solved by column generation with a max-weight-walk DP as pricing.
    Infeasible LPs leave Farkas certificates that are re-checked at later nodes first (cheap nogoods). A full hub
    row is solved exactly: usage vectors of the allowed walks (packed 8 bits per class), R of them summing to the
    counts left, DFS with LP pruning and memoized dead residuals."""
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
            if 2 <= left < R:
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
            for y in certs:
                if cert_kills(y, masks, H[t], nfut, rem):
                    st["cert"] += 1
                    return None
            st["lp"] += 1
            ok, y = lp_feasible(masks, H[t], nfut, rem)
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


def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    n = pp * dp
    t_start = time.time()
    time_cap = 22.0
    hard_cap = 24.0       # absolute stop for the last phase (limit 30 s)
    rng = random.Random(12345)
    if n <= 1:
        return list(range(n))

    calls = 0
    best = [float("inf"), list(range(n))]
    seen = {}

    def cost(rm):
        nonlocal calls
        key = tuple(rm)
        if key in seen:
            return seen[key]
        if calls >= budget:
            return float("inf")
        calls += 1
        c = cost_fn(list(rm))
        seen[key] = c
        if c < best[0]:
            best[0] = c
            best[1] = list(rm)
        return c

    # ---- link model: effective bandwidth limited by a ~10 MB TCP window per RTT ----
    def link_time(i, j, size_bytes):
        lat = delay_ms[i][j] / 1e3
        bw = bandwidth_gbps[i][j] * 1e9 / 8
        if lat > 0:
            bw = min(bw, 10e6 / (2 * lat))
        return lat + size_bytes / max(bw, 1.0)

    # ---- classes of interchangeable GPUs ----
    def same(i, j):
        for k in range(n):
            if k == i or k == j:
                continue
            if (delay_ms[i][k] != delay_ms[j][k] or delay_ms[k][i] != delay_ms[k][j]
                    or bandwidth_gbps[i][k] != bandwidth_gbps[j][k] or bandwidth_gbps[k][i] != bandwidth_gbps[k][j]):
                return False
        return True

    classes = []
    for g in range(n):
        for cl in classes:
            r = cl[0]
            if same(g, r) and (len(cl) < 2 or (
                    delay_ms[g][r] == delay_ms[cl[1]][r] and delay_ms[r][g] == delay_ms[r][cl[1]]
                    and bandwidth_gbps[g][r] == bandwidth_gbps[cl[1]][r]
                    and bandwidth_gbps[r][g] == bandwidth_gbps[r][cl[1]])):
                cl.append(g)
                break
        else:
            classes.append([g])
    k = len(classes)
    lab = [0] * n
    for a, cl in enumerate(classes):
        for g in cl:
            lab[g] = a
    cnt = [len(cl) for cl in classes]

    ACT = 8e6
    STEPS = 20000
    SA_STEPS = 60000
    MAX_RUNS = 40
    DFS_TIME = 10.0
    SA_END = 0.5          # surrogate SA until this fraction of time_cap; then the exact staircase
    ENS_TIME = 2.0
    SLACK = 1.005         # staircase also tries (C, D) pairs the surrogate rates up to 0.5% worse (fit errors)
    # fp16 gradients of one middle stage: 24 / pp layers of GPT-3 XL (hidden 2048, ~12 h^2 parameters per layer)
    GRAD = 2 * 12 * 2048 ** 2 * 24 / pp
    INF = float("inf")
    pipe = [[INF] * k for _ in range(k)]
    dlat = [[INF] * k for _ in range(k)]
    dinv = [[INF] * k for _ in range(k)]
    for a in range(k):
        for b in range(k):
            i = classes[a][0]
            if a == b:
                if cnt[a] < 2:
                    continue
                j = classes[a][1]
            else:
                j = classes[b][0]
            pipe[a][b] = max(link_time(i, j, ACT), link_time(j, i, ACT))
            # replica -> hub: latency and seconds per byte
            dlat[a][b] = link_time(i, j, 0.0)
            dinv[a][b] = link_time(i, j, 1.0) - dlat[a][b]

    def link_tables(act, win, eff):
        """class-level pipeline table for activation size act, and gradient latency / seconds-per-byte tables,
        for a TCP window win and a bandwidth efficiency eff of the gradient transfer"""
        pt = [[INF] * k for _ in range(k)]
        lt_ = [[INF] * k for _ in range(k)]
        it_ = [[INF] * k for _ in range(k)]
        for a in range(k):
            for b in range(k):
                i = classes[a][0]
                if a == b:
                    if cnt[a] < 2:
                        continue
                    j = classes[a][1]
                else:
                    j = classes[b][0]
                t2 = []
                for u, v in ((i, j), (j, i)):
                    lat = delay_ms[u][v] / 1e3
                    bw = bandwidth_gbps[u][v] * 1e9 / 8
                    if lat > 0:
                        bw = min(bw, win / (2 * lat))
                    t2.append(lat + act / max(bw, 1.0))
                pt[a][b] = max(t2)
                lat = delay_ms[i][j] / 1e3
                bw = bandwidth_gbps[i][j] * 1e9 / 8 * eff
                if lat > 0:
                    bw = min(bw, win / (2 * lat))
                lt_[a][b] = lat
                it_[a][b] = 1.0 / max(bw, 1.0)
        return pt, lt_, it_

    def grid_to_rm(grid):
        pools = [list(cl) for cl in classes]
        rm = [0] * n
        for d in range(dp):
            for s in range(pp):
                rm[pools[grid[d][s]].pop()] = d * pp + s
        return rm

    def rm_to_grid(rm):
        grid = [[0] * pp for _ in range(dp)]
        for g, r in enumerate(rm):
            grid[r // pp][r % pp] = lab[g]
        return grid

    # ---- feasibility search for thresholds (C, D) ----
    def row_viol(grid, d, C):
        row = grid[d]
        v = 0
        for s in range(pp - 1):
            if pipe[row[s]][row[s + 1]] > C:
                v += 1
        return v

    coltab = [None] * pp

    def col_viol(grid, s, D):
        h = grid[0][s]
        tab = coltab[s]
        v = 0
        for d in range(1, dp):
            if tab[grid[d][s]][h] > D:
                v += 1
        return v

    def total_viol(grid, C, D):
        return sum(row_viol(grid, d, C) for d in range(dp)) + sum(col_viol(grid, s, D) for s in range(pp))

    def feasible(grid0, C, D, steps):
        grid = [r[:] for r in grid0]
        v = total_viol(grid, C, D)
        if v == 0:
            return grid
        temp0 = 0.6
        for it in range(steps):
            temp = temp0 * (1 - it / steps) + 0.05
            if rng.random() < 0.05:
                # change the hub row: swap row 0 with another row
                d2 = rng.randrange(1, dp) if dp > 1 else 0
                if d2 == 0:
                    continue
                before = row_viol(grid, 0, C) + row_viol(grid, d2, C) + sum(col_viol(grid, s, D) for s in range(pp))
                grid[0], grid[d2] = grid[d2], grid[0]
                after = row_viol(grid, 0, C) + row_viol(grid, d2, C) + sum(col_viol(grid, s, D) for s in range(pp))
                delta = after - before
                if delta <= 0 or rng.random() < math.exp(-delta / temp):
                    v += delta
                    if v == 0:
                        return grid
                else:
                    grid[0], grid[d2] = grid[d2], grid[0]
                continue
            d1 = rng.randrange(dp); s1 = rng.randrange(pp)
            d2 = rng.randrange(dp); s2 = rng.randrange(pp)
            a, b = grid[d1][s1], grid[d2][s2]
            if a == b:
                continue
            rows = {d1, d2}
            if d1 == 0 or d2 == 0:
                cols = set(range(pp))
            else:
                cols = {s1, s2}
            before = sum(row_viol(grid, d, C) for d in rows) + sum(col_viol(grid, s, D) for s in cols)
            grid[d1][s1], grid[d2][s2] = b, a
            after = sum(row_viol(grid, d, C) for d in rows) + sum(col_viol(grid, s, D) for s in cols)
            delta = after - before
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                v += delta
                if v == 0:
                    return grid
            else:
                grid[d1][s1], grid[d2][s2] = a, b
        return None

    pipe_vals = sorted({pipe[x][y] for x in range(k) for y in range(k) if pipe[x][y] < INF})

    # initial grid: classes laid out row-major along a greedy nearest-neighbour order of classes,
    # so rows are mostly single-class and crossings join cheap pairs
    order = [max(range(k), key=lambda x: cnt[x])]
    while len(order) < k:
        last = order[-1]
        order.append(min((x for x in range(k) if x not in order), key=lambda x: pipe[last][x]))
    base = []
    for x in order:
        base += [x] * cnt[x]
    grid0 = [base[d * pp:(d + 1) * pp] for d in range(dp)]

    steps = STEPS if n >= 32 else 5000
    # smallest feasible pipeline threshold (no DP constraint)
    for s_ in range(pp):
        coltab[s_] = dlat
    ci0 = 0
    while ci0 < len(pipe_vals):
        g = feasible(grid0, pipe_vals[ci0], INF, steps)
        if g is not None:
            grid0 = g
            break
        ci0 += 1

    def tables_for(ef, el):
        # gradient link time member -> hub per column; the first / last stage may hold extra parameters
        # (embedding / output layer): ef, el = extra fraction of a middle stage's gradient
        def tab(w):
            return [[dlat[x][y] + GRAD * w * dinv[x][y] for y in range(k)] for x in range(k)]
        mid, first, last = tab(1.0), tab(1.0 + ef), tab(1.0 + el)
        return [first if s_ == 0 else last if s_ == pp - 1 else mid for s_ in range(pp)]

    candidates = []
    # hypotheses on per-stage gradient size: the first and last stage may hold extra (embedding /
    # output) parameters; cost_fn decides which hypothesis fits
    for ef, el in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5)):
        if time.time() - t_start > time_cap * 0.3:
            break
        tabs_h = tables_for(ef, el)
        for s_ in range(pp):
            coltab[s_] = tabs_h[s_]
        dp_vals = sorted({t[x][y] for t in tabs_h for x in range(k) for y in range(k) if t[x][y] < INF})
        grid = grid0
        ci = ci0
        di = len(dp_vals) - 1
        while ci < len(pipe_vals) and time.time() - t_start < time_cap * 0.3:
            C = pipe_vals[ci]
            improved = False
            while di >= 0:
                g = feasible(grid, C, dp_vals[di], steps)
                if g is None:
                    break
                grid = g
                improved = True
                di -= 1
            if improved:
                candidates.append((C, dp_vals[di + 1], [r[:] for r in grid]))
            if di < 0:
                break
            ci += 1

    # ---- score candidates with cost_fn (also row-reversed variants) ----
    scored = []
    for C, D, g in candidates:
        rm = grid_to_rm(g)
        c = cost(rm)
        scored.append((c, g))
        rg = [r[::-1] for r in g]
        rm2 = grid_to_rm(rg)
        c2 = cost(rm2)
        scored.append((c2, rg))
    if not scored:
        scored.append((cost(grid_to_rm(grid0)), grid0))
    scored.sort(key=lambda x: x[0])

    # ---- surrogate: T ~ a * (worst pipeline link) + b * (worst gradient link) + c, fitted to the
    # cost_fn values seen so far; the end-stage gradient factor is chosen by goodness of fit ----
    def rowmax(row):
        m = 0.0
        for s_ in range(pp - 1):
            v = pipe[row[s_]][row[s_ + 1]]
            if v > m:
                m = v
        return m

    def colmax(g, s_, tabs):
        h = g[0][s_]
        tab = tabs[s_]
        m = 0.0
        for d in range(1, dp):
            v = tab[g[d][s_]][h]
            if v > m:
                m = v
        return m

    def parts(g, tabs):
        return max(rowmax(r) for r in g), max(colmax(g, s_, tabs) for s_ in range(pp))

    # sample a few perturbed candidates for a better-conditioned fit
    for c0, g0 in list(scored[:4]):
        for _ in range(4):
            g = [r[:] for r in g0]
            for _ in range(2):
                d1 = rng.randrange(dp); s1 = rng.randrange(pp); d2 = rng.randrange(dp); s2 = rng.randrange(pp)
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
            scored.append((cost(grid_to_rm(g)), g))
    scored.sort(key=lambda x: x[0])

    def lstsq3(X, y):
        # normal equations for 3 parameters
        A = [[sum(X[i][p] * X[i][q] for i in range(len(X))) for q in range(3)] for p in range(3)]
        bvec = [sum(X[i][p] * y[i] for i in range(len(X))) for p in range(3)]
        M = [A[r][:] + [bvec[r]] for r in range(3)]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
            if abs(M[piv][col]) < 1e-12:
                return None
            M[col], M[piv] = M[piv], M[col]
            for r in range(3):
                if r != col:
                    f = M[r][col] / M[col][col]
                    for q in range(col, 4):
                        M[r][q] -= f * M[col][q]
        return [M[r][3] / M[r][r] for r in range(3)]

    # joint fit of the link model: activation size and TCP window ("8 MB", "~10 MB" in the task statement
    # are approximate), gradient bandwidth efficiency, and the extra gradient of the first / last stage.
    # The cost is affine in (C, D) when both are the bottlenecks, so the right model fits almost exactly.
    def fit_link_model():
        """best (residual, (a, b, c), (act, win, eff), ef, el) over the cost_fn values in `scored`, or None"""
        samples = []
        for c0, g in scored:
            if c0 < INF:
                pp_pairs = {(r[s_], r[s_ + 1]) for r in g for s_ in range(pp - 1)}
                gp = {(0 if s_ == 0 else 2 if s_ == pp - 1 else 1, g[d][s_], g[0][s_]) for d in range(1, dp) for s_ in range(pp)}
                samples.append((c0, list(pp_pairs), list(gp)))
        y = [c0 for c0, _, _ in samples]
        fit = None

        def try_fit(act, win, eff, ef, el, Cs_=None, tl=None):
            nonlocal fit
            if Cs_ is None:
                pt = link_tables(act, win, 1.0)[0]
                Cs_ = [max([pt[a_][b_] for a_, b_ in pq] or [0.0]) for _, pq, _ in samples]
            if tl is None:
                tl = link_tables(act, win, eff)
            _, lt_, it_ = tl
            wv = (1.0 + ef, 1.0, 1.0 + el)
            X = []
            for i_, (_, _, gq) in enumerate(samples):
                D_ = max([lt_[r_][h_] + GRAD * wv[e_] * it_[r_][h_] for e_, r_, h_ in gq] or [0.0])
                X.append([Cs_[i_], D_, 1.0])
            w = lstsq3(X, y)
            if w is None or w[0] <= 0 or w[1] <= 0:
                return
            res = sum((w[0] * X[i][0] + w[1] * X[i][1] + w[2] - y[i]) ** 2 for i in range(len(X)))
            if fit is None or res < fit[0] - 1e-9:
                fit = (res, w, (act, win, eff), ef, el)

        EFS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
        ELS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4)

        def fit_stage(act, win, eff):
            pt = link_tables(act, win, 1.0)[0]
            Cs_ = [max([pt[a_][b_] for a_, b_ in pq] or [0.0]) for _, pq, _ in samples]
            tl = link_tables(act, win, eff)
            for ef in EFS:
                for el in ELS:
                    try_fit(act, win, eff, ef, el, Cs_, tl)

        if len(samples) >= 4:
            # coordinate descent: (ef, el) for the nominal link model, then the link model, then (ef, el) again
            fit_stage(ACT, 10e6, 1.0)
            if fit is not None:
                ef0, el0 = fit[3], fit[4]
                for act in (8e6, 8 * 1024 ** 2):
                    for win in (9.75e6, 10e6, 10.25e6, 10.5e6):
                        for eff in (1.0, 0.95, 0.9):
                            try_fit(act, win, eff, ef0, el0)
                fit_stage(*fit[2])
        return fit

    def add_samples(target):
        # more cost_fn values for the model fit: random swaps in good grids move the bottleneck links
        tries = 0
        while sum(1 for c0, _ in scored if c0 < INF) < target and calls < budget // 4 and tries < 4 * target:
            tries += 1
            top = sorted(scored, key=lambda x: x[0])[:8]
            g = [r[:] for r in rng.choice(top)[1]]
            for _ in range(rng.randint(1, 3)):
                d1 = rng.randrange(dp); s1 = rng.randrange(pp); d2 = rng.randrange(dp); s2 = rng.randrange(pp)
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
            scored.append((cost(grid_to_rm(g)), g))

    add_samples(60)
    fit = fit_link_model()
    if fit is None:
        fit = (0, [256.0, 2.0, 0.0], (ACT, 10e6, 1.0), 0.5, 0.0)
    _, (wa, wb, wc), (fit_act, fit_win, fit_eff), fit_ef, fit_el = fit
    pipe, dlat, dinv = link_tables(fit_act, fit_win, fit_eff)
    pipe_vals = sorted({pipe[x][y] for x in range(k) for y in range(k) if pipe[x][y] < INF})
    c_g0 = max(rowmax(r) for r in grid0)
    ci0 = pipe_vals.index(c_g0) if c_g0 in pipe_vals else len(pipe_vals) - 1
    tabs = tables_for(fit_ef, fit_el)
    fit = (fit[0], fit[1], tabs, fit_ef, fit_el)
    _, (wa, wb, wc), tabs, fit_ef, fit_el = fit

    def sa_surrogate(g0, steps, tfrac=0.01, eps=1e-3):
        g = [r[:] for r in g0]
        rmx = [rowmax(r) for r in g]
        cmx = [colmax(g, s_, tabs) for s_ in range(pp)]


        def f(rmx, cmx):
            return wa * max(rmx) + wb * max(cmx) + eps * (wa * sum(rmx) + wb * sum(cmx)) / (dp + pp)

        cur = f(rmx, cmx)
        bestv, bestg = cur, [r[:] for r in g]
        temp0 = tfrac * cur
        for it in range(steps):
            temp = temp0 * (1 - it / steps) + 1e-9
            m = rng.random()
            if m < 0.85:
                d1 = rng.randrange(dp); s1 = rng.randrange(pp)
                d2 = rng.randrange(dp); s2 = rng.randrange(pp)
                a, b = g[d1][s1], g[d2][s2]
                if a == b:
                    continue
                g[d1][s1], g[d2][s2] = b, a
                nr = rmx[:]
                nr[d1] = rowmax(g[d1]); nr[d2] = rowmax(g[d2])
                nc = cmx[:]
                if d1 == 0 or d2 == 0:
                    nc = [colmax(g, s_, tabs) for s_ in range(pp)]
                else:
                    nc[s1] = colmax(g, s1, tabs); nc[s2] = colmax(g, s2, tabs)
                nv = f(nr, nc)
                if nv <= cur or rng.random() < math.exp((cur - nv) / temp):
                    cur, rmx, cmx = nv, nr, nc
                else:
                    g[d1][s1], g[d2][s2] = a, b
            else:
                d2 = rng.randrange(1, dp) if dp > 1 else 0
                if d2 == 0:
                    continue
                g[0], g[d2] = g[d2], g[0]
                nr = rmx[:]
                nr[0], nr[d2] = nr[d2], nr[0]
                nc = [colmax(g, s_, tabs) for s_ in range(pp)]
                nv = f(nr, nc)
                if nv <= cur or rng.random() < math.exp((cur - nv) / temp):
                    cur, rmx, cmx = nv, nr, nc
                else:
                    g[0], g[d2] = g[d2], g[0]
            if cur < bestv - 1e-12:
                bestv, bestg = cur, [r[:] for r in g]
        return bestv, bestg

    # ---- banded constructions: classes laid out column-major along an order of classes, so every
    # pipeline walks the same class order and each stage is (nearly) one class ----
    def fsur(g):
        C_, D_ = parts(g, tabs)
        return wa * C_ + wb * D_

    def banded(order):
        seq = []
        for x in order:
            seq += [x] * cnt[x]
        return [[seq[s_ * dp + d] for s_ in range(pp)] for d in range(dp)]

    orders = []
    if k <= 7:
        import itertools
        orders = [list(o) for o in itertools.permutations(range(k)) if o[0] < o[-1]]
    else:
        for st in range(k):
            o = [st]
            while len(o) < k:
                o.append(min((x for x in range(k) if x not in o), key=lambda x: pipe[o[-1]][x]))
            orders.append(o)
        while len(orders) < 3000:
            o = list(range(k)); rng.shuffle(o); orders.append(o)
    band = []
    for o in orders:
        if time.time() - t_start > time_cap * 0.4:
            break
        g = banded(o)
        band.append((fsur(g), g))
    band.sort(key=lambda x: x[0])
    for _, g in band[:4]:
        scored.append((cost(grid_to_rm(g)), g))
    scored.sort(key=lambda x: x[0])

    starts = []
    for _, g in band[:4]:
        starts.append(g)
    for c0, g in scored:
        if all(g != h for h in starts):
            starts.append(g)
        if len(starts) >= 8:
            break
    runs = 0
    while time.time() - t_start < time_cap * SA_END and runs < MAX_RUNS:
        g0 = starts[runs % len(starts)]
        _, g = sa_surrogate(g0, SA_STEPS, (0.01, 0.03, 0.002)[(runs // len(starts)) % 3], (1e-3, 0.1, 0.03)[runs % 3])
        scored.append((cost(grid_to_rm(g)), g))
        scored.append((cost(grid_to_rm([r[::-1] for r in g])), [r[::-1] for r in g]))
        runs += 1
    scored.sort(key=lambda x: x[0])

    # ---- exact feasibility of thresholds (C, D): see make_solver ----
    NFULL = 1 << k
    popm = [[r for r in range(k) if m >> r & 1] for m in range(NFULL)]

    def feasible_exact(C, D, budget_s, tabs_=None):
        """grid meeting (C, D), None if proved infeasible, "TO" if undecided within budget_s"""
        tb = tabs if tabs_ is None else tabs_
        Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
        Am = [[sum(1 << r for r in range(k) if tb[s_][r][h] <= D) for h in range(k)] for s_ in range(pp)]
        return make_solver(k, cnt, pp, dp, Pm, Am)(max(budget_s, 0.01))

    # ---- repair search: from a grid that meets C (and a looser D), free a few rows (always rows with
    # violations, sometimes the hub row) and re-fill them exactly with the same classes by a column-count
    # DFS; the kept rows fix their cells and restrict the hub. Repeats until no violation is left. ----
    def lns_repair(g0, C, D, budget_s):
        stop = time.time() + budget_s
        Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
        Am = [[sum(1 << r for r in range(k) if tabs[s_][r][h] <= D) for h in range(k)] for s_ in range(pp)]
        g = [r[:] for r in g0]

        def refill(free, with_hub):
            t0 = time.time()
            Rf = len(free)
            kept = [d for d in range(1, dp) if d not in free]
            rem = [0] * k
            for d in free:
                for s_ in range(pp):
                    rem[g[d][s_]] += 1
            if with_hub:
                for s_ in range(pp):
                    rem[g[0][s_]] += 1
            hubopt = []
            for s_ in range(pp):
                if with_hub:
                    hubopt.append([h for h in range(k) if all(Am[s_][h] >> g[d][s_] & 1 for d in kept)])
                else:
                    hubopt.append([g[0][s_]])
            sol = [None] * pp
            fail = set()
            nodes = [0]

            def gen(s_, h, prev):
                amask = Am[s_][h]
                y = [0] * k
                if prev is None:
                    allowed = [r for r in popm[amask] if rem[r] > 0]
                    rng.shuffle(allowed)

                    def rec(i, left):
                        if left == 0:
                            yield y[:]
                            return
                        if i == len(allowed):
                            return
                        r = allowed[i]
                        for v in range(min(left, rem[r]), -1, -1):
                            y[r] = v
                            yield from rec(i + 1, left - v)
                        y[r] = 0
                    yield from rec(0, Rf)
                    return
                src = [a for a in range(k) if prev[a]]
                rng.shuffle(src)
                succ = []
                for a in src:
                    lst = [b for b in popm[Pm[a] & amask] if rem[b] > 0]
                    if not lst:
                        return
                    rng.shuffle(lst)
                    if a in lst and rng.random() < 0.8:
                        lst.remove(a)
                        lst.insert(0, a)
                    succ.append(lst)
                seen = set()

                def rec2(i):
                    if i == len(src):
                        t = tuple(y)
                        if t not in seen:
                            seen.add(t)
                            yield list(t)
                        return
                    lst = succ[i]

                    def dist(j, left):
                        if left == 0:
                            yield from rec2(i + 1)
                            return
                        if j == len(lst):
                            return
                        b = lst[j]
                        lo = left if j == len(lst) - 1 else 0
                        for v in range(min(left, rem[b] - y[b]), lo - 1, -1):
                            y[b] += v
                            yield from dist(j + 1, left - v)
                            y[b] -= v
                    yield from dist(0, prev[src[i]])
                yield from rec2(0)

            def dfs(s_, hprev, yprev):
                if s_ == pp:
                    return True
                nodes[0] += 1
                if nodes[0] & 63 == 0 and time.time() - t0 > 0.05:
                    raise TimeoutError
                key = (s_, hprev, tuple(yprev) if yprev else None, tuple(rem))
                if key in fail:
                    return False
                hs = [h for h in hubopt[s_] if (not with_hub or rem[h] > 0) and (hprev is None or Pm[hprev] >> h & 1)]
                rng.shuffle(hs)
                for h in hs:
                    if with_hub:
                        rem[h] -= 1
                    for y in gen(s_, h, yprev):
                        for r in range(k):
                            rem[r] -= y[r]
                        ok = dfs(s_ + 1, h, y)
                        for r in range(k):
                            rem[r] += y[r]
                        if ok:
                            sol[s_] = (h, y)
                            if with_hub:
                                rem[h] += 1
                            return True
                    if with_hub:
                        rem[h] += 1
                fail.add(key)
                return False

            try:
                if not dfs(0, None, None):
                    return False
            except TimeoutError:
                return False
            for s_ in range(pp):
                g[0][s_] = sol[s_][0]
            col = [r for r in range(k) for _ in range(sol[0][1][r])]
            for i, d in enumerate(free):
                g[d][0] = col[i]
            for s_ in range(1, pp):
                slots = [r for r in range(k) for _ in range(sol[s_][1][r])]
                match = [-1] * Rf

                def aug(i, seen):
                    a = g[free[i]][s_ - 1]
                    for j in range(Rf):
                        if not seen[j] and Pm[a] >> slots[j] & 1:
                            seen[j] = True
                            if match[j] < 0 or aug(match[j], seen):
                                match[j] = i
                                return True
                    return False
                for i in range(Rf):
                    aug(i, [False] * Rf)
                for j in range(Rf):
                    g[free[match[j]]][s_] = slots[j]
            return True

        while time.time() < stop:
            bad = set()
            for d in range(1, dp):
                for s_ in range(pp):
                    if (s_ < pp - 1 and not Pm[g[d][s_]] >> g[d][s_ + 1] & 1) or not Am[s_][g[0][s_]] >> g[d][s_] & 1:
                        bad.add(d)
                        break
            hub_bad = any(not Pm[g[0][s_]] >> g[0][s_ + 1] & 1 for s_ in range(pp - 1))
            if not bad and not hub_bad:
                return g
            free = list(bad)
            rng.shuffle(free)
            free = free[:4]
            others = [d for d in range(1, dp) if d not in free]
            rng.shuffle(others)
            while len(free) < 4 and others:
                free.append(others.pop())
            if not refill(sorted(free), hub_bad or rng.random() < 0.3):
                d1, d2 = rng.choice(free), rng.randrange(dp)
                s1, s2 = rng.randrange(pp), rng.randrange(pp)
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
        return None

    def fsur_cd(g):
        C_, D_ = parts(g, tabs)
        return wa * C_ + wb * D_

    t_dfs = time.time()
    # staircase over (C, D): for each pipeline threshold C (ascending), the smallest gradient threshold
    # D that is feasible, restricted to pairs the fitted surrogate rates better than the best so far.
    # The link model is refitted with all cost_fn values seen so far (the staircase grids are informative
    # samples); if the fit changes, the staircase is redone under the new model.
    if dp > 1:
        stair_end = min(time.time() + DFS_TIME, t_start + hard_cap - 1.0)
        model = None
        for round_ in range(3):
            add_samples(100)
            fit2 = fit_link_model()
            if fit2 is not None:
                if (fit2[2], fit2[3], fit2[4]) == model:
                    break
                model = (fit2[2], fit2[3], fit2[4])
                _, (wa, wb, wc), (fit_act, fit_win, fit_eff), fit_ef, fit_el = fit2
                pipe, dlat, dinv = link_tables(fit_act, fit_win, fit_eff)
                pipe_vals = sorted({pipe[x][y] for x in range(k) for y in range(k) if pipe[x][y] < INF})
                tabs = tables_for(fit_ef, fit_el)
            elif round_ > 0:
                break
            dvals = sorted({t[x][y] for t in tabs for x in range(k) for y in range(k) if t[x][y] < INF})
            cur = min(wa * parts(g, tabs)[0] + wb * parts(g, tabs)[1] for _, g in scored)
            # Passes with growing time per check (cheap proofs and finds first, so a few hard checks cannot use up
            # the window). For each pipeline threshold C (ascending) and the gradient thresholds D the surrogate
            # rates better than the best so far: is the loosest feasible? then bisection for the smallest.
            # Proved-infeasible and found (C, D) pairs are kept across passes.
            inf_d = {}      # C -> largest D proved infeasible
            feas_d = {}     # C -> smallest D with a grid
            for p_i, per0 in enumerate((0.25, 1.0, 4.0)):
                for C in (pipe_vals if p_i == 0 else pipe_vals[::-1]):    # later passes: larger C (near the best grids) first
                    if time.time() > stair_end:
                        break
                    per = min(per0, stair_end - time.time())
                    cand = [D for D in dvals if wa * C + wb * D < cur * SLACK and D > inf_d.get(C, -1.0)
                            and D < feas_d.get(C, INF)]
                    if not cand:
                        if wa * C + wb * dvals[0] >= cur * SLACK and p_i == 0:
                            break
                        continue
                    g = feasible_exact(C, cand[-1], per)
                    print("DBG pass", p_i, "C", round(C, 5), "ncand", len(cand), round(cand[-1], 3), "->", "grid" if isinstance(g, list) else g, "t", round(time.time() - t_start, 2), "best", round(best[0], 3), "cur", round(cur, 3))
                    if g is None:
                        inf_d[C] = cand[-1]
                        continue
                    lo, hi = 0, len(cand) - 1
                    if g == "TO":
                        # undecided loosest D (many walks: hard leaves). Tighter D is often decided faster:
                        # gallop up from the tightest candidate until a grid is found
                        i_, step, g = 0, 1, None
                        while i_ < len(cand) - 1 and time.time() < stair_end:
                            r_ = feasible_exact(C, cand[i_], min(per, stair_end - time.time()))
                            if isinstance(r_, list):
                                g, hi = r_, i_
                                break
                            if r_ is None:
                                inf_d[C] = max(inf_d.get(C, -1.0), cand[i_])
                                lo = i_ + 1
                            i_ += step
                            step *= 2
                        if g is None and p_i == 2:
                            base = [h for _, h in scored if parts(h, tabs)[0] <= C]
                            g = lns_repair(min(base, key=fsur_cd), C, cand[-1], per / 2) if base else None
                            lo, hi = 0, len(cand) - 1
                        if g is None:
                            continue
                    # cand[hi] feasible; find the smallest feasible
                    while lo < hi and time.time() < stair_end:
                        mid_ = (lo + hi) // 2
                        g2 = feasible_exact(C, cand[mid_], min(per, stair_end - time.time()))
                        if g2 == "TO" and p_i == 2:
                            g2 = lns_repair(g, C, cand[mid_], max(0.0, min(per / 2, stair_end - time.time())))
                        if isinstance(g2, list):
                            hi, g = mid_, g2
                        else:
                            if g2 is None:
                                inf_d[C] = max(inf_d.get(C, -1.0), cand[mid_])
                            lo = mid_ + 1
                    feas_d[C] = cand[hi]
                    c1 = cost(grid_to_rm(g))
                    rg = [r[::-1] for r in g]
                    c2 = cost(grid_to_rm(rg))
                    scored.append((c1, g))
                    scored.append((c2, rg))
                    C_, D_ = parts(g, tabs)
                    cur = min(cur, wa * C_ + wb * D_)
            if time.time() > stair_end:
                break
        scored.sort(key=lambda x: x[0])
        # focus the rest of the window on the most common miss: the best grid's C with a smaller D
        g = scored[0][1]
        while time.time() < stair_end - 0.2:
            C_, D_ = parts(g, tabs)
            lower = [D for D in dvals if D < D_ - 1e-12]
            if not lower:
                break
            left = stair_end - time.time()
            g2 = feasible_exact(C_, lower[-1], left / 2)
            if g2 == "TO":
                g2 = lns_repair(g, C_, lower[-1], stair_end - time.time())
            if g2 is None:
                break
            g = g2
            scored.append((cost(grid_to_rm(g)), g))
            rg = [r[::-1] for r in g]
            scored.append((cost(grid_to_rm(rg)), rg))
        scored.sort(key=lambda x: x[0])
        # near-ties: the fitted gradient model can order almost equal gradient links wrongly (e.g. a small
        # output layer on the last stage). Re-solve the best grid's C for the smallest D under nearby
        # hypotheses (ef, el); cost_fn decides.
        ens_end = min(time.time() + ENS_TIME, t_start + hard_cap - 1.0)
        alts = [(fit_ef, fit_el + 0.02), (fit_ef, fit_el + 0.05), (fit_ef + 0.05, fit_el), (fit_ef - 0.05, fit_el),
                (fit_ef, 0.0), (fit_ef, fit_el / 2), (fit_ef + 0.05, fit_el + 0.02), (fit_ef - 0.05, fit_el + 0.02)]
        for ef_a, el_a in alts:
            if ef_a < 0 or el_a < 0 or (ef_a, el_a) == (fit_ef, fit_el) or time.time() > ens_end:
                continue
            tabs_a = tables_for(ef_a, el_a)
            g = scored[0][1]
            C_ = parts(g, tabs_a)[0]
            dv = sorted({t[x][y] for t in tabs_a for x in range(k) for y in range(k) if t[x][y] < INF})
            D_ = parts(g, tabs_a)[1]
            lower = [D for D in dv if D < D_ - 1e-12]
            lo, hi, found = 0, len(lower), None      # smallest feasible D below D_ (bisection, exact)
            while lo < hi and time.time() < ens_end:
                mid_ = (lo + hi) // 2
                r = feasible_exact(C_, lower[mid_], max(0.05, (ens_end - time.time()) / 3), tabs_a)
                if isinstance(r, list):
                    hi, found = mid_, r
                else:
                    lo = mid_ + 1
            if found is not None:
                scored.append((cost(grid_to_rm(found)), found))
                rg = [r[::-1] for r in found]
                scored.append((cost(grid_to_rm(rg)), rg))
                scored.sort(key=lambda x: x[0])
    refine_end = min(time_cap + (time.time() - t_dfs), hard_cap)
    print("DBG before refine", round(time.time() - t_start, 2), "best", best[0], "calls", calls)

    # ---- refinement with cost_fn: class-level swaps, hub-row and column-order moves ----
    def refine(g, c, max_calls):
        g = [r[:] for r in g]
        stop = calls + max_calls
        stall = 0
        while calls < min(stop, budget) and time.time() - t_start < refine_end and stall < 4 * n:
            m = rng.random()
            if m < 0.8:
                d1 = rng.randrange(dp); s1 = rng.randrange(pp)
                d2 = rng.randrange(dp); s2 = rng.randrange(pp)
                if g[d1][s1] == g[d2][s2]:
                    continue
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
                c2 = cost(grid_to_rm(g))
                if c2 < c:
                    c = c2; stall = 0
                else:
                    g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]; stall += 1
            elif m < 0.9:
                d1 = rng.randrange(1, dp) if dp > 1 else 0
                g[0], g[d1] = g[d1], g[0]
                c2 = cost(grid_to_rm(g))
                if c2 < c:
                    c = c2; stall = 0
                else:
                    g[0], g[d1] = g[d1], g[0]; stall += 1
            else:
                d1 = rng.randrange(dp)
                s1, s2 = sorted(rng.sample(range(pp), 2))
                g[d1][s1:s2 + 1] = g[d1][s1:s2 + 1][::-1]
                c2 = cost(grid_to_rm(g))
                if c2 < c:
                    c = c2; stall = 0
                else:
                    g[d1][s1:s2 + 1] = g[d1][s1:s2 + 1][::-1]; stall += 1
        return c, g

    top = scored[:3]
    remaining = budget - calls
    for i, (c, g) in enumerate(top):
        share = remaining // 2 if i == 0 else remaining // 4
        refine(g, c, share)
    if calls < budget:
        refine(rm_to_grid(best[1]), best[0], budget - calls)
    return best[1]
# EVOLVE-BLOCK-END
