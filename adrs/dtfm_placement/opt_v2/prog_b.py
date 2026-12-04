"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

Bottleneck-threshold construction on a class-level grid, then budgeted refinement with cost_fn.

1. GPUs with identical link profiles are grouped into classes (regions); any two GPUs of a class are
   interchangeable, so a placement is an dp x pp grid of class labels (row = replica, column = stage).
2. The iteration time is dominated by two bottlenecks: the slowest pipeline link used by any row
   (paid on every micro-batch) and the slowest gradient link from any GPU of a column to that
   column's hub (row 0). For every pipeline threshold C, a feasibility search (simulated annealing
   on violation counts) finds the smallest DP threshold D that admits a grid; each Pareto point
   (C, D) becomes a candidate.
3. Candidates are scored with cost_fn; the best ones are refined by cost_fn hill climbing over
   swaps between GPUs of different classes (swaps within a class are no-ops and are skipped).
"""
import math
import random
import time

DEBUG = {}


# EVOLVE-BLOCK-START
def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    n = pp * dp
    DEBUG.clear()
    t_start = time.time()
    time_cap = 22.0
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
    GRAD = 300e6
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

    fit = None
    for ef in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
      for el in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        tabs = tables_for(ef, el)
        X, y = [], []
        for c0, g in scored:
            if c0 < INF:
                C_, D_ = parts(g, tabs)
                X.append([C_, D_, 1.0]); y.append(c0)
        if len(X) < 4:
            continue
        w = lstsq3(X, y)
        if w is None or w[0] <= 0 or w[1] <= 0:
            continue
        res = sum((w[0] * X[i][0] + w[1] * X[i][1] + w[2] - y[i]) ** 2 for i in range(len(X)))
        if fit is None or res < fit[0] - 1e-9:
            fit = (res, w, tabs)
            DEBUG["fit"] = (ef, el, round(w[0], 1), round(w[1], 2))
    if fit is None:
        fit = (0, [256.0, 2.0, 0.0], tables_for(0.5, 0.0))
    _, (wa, wb, wc), tabs = fit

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

    # ---- exact-style feasibility search: is there a grid with every pipeline link <= C and every
    # gradient link <= D? Non-hub rows are interchangeable, so a column is (hub class, count vector);
    # columns are filled left to right by DFS. Consecutive columns must admit a perfect matching of
    # rows along allowed pipeline pairs (Hall's condition), and a Hall check on the classes left
    # over against the cells still reachable prunes the rest. Randomized restarts, time-limited. ----
    R = dp - 1
    popm = [[r for r in range(k) if m >> r & 1] for m in range(1 << k)]

    def feas_dfs(C, D, tl, rnd):
        t0 = time.time()
        Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
        Nm = [0] * (1 << k)
        for m in range(1, 1 << k):
            low = m & -m
            Nm[m] = Nm[m ^ low] | Pm[low.bit_length() - 1]
        Am = [[sum(1 << r for r in range(k) if tabs[s_][r][h] <= D) for h in range(k)] for s_ in range(pp)]
        fail = set()
        nodes = [0]
        sol = [None] * pp

        def hall(y0, y1):
            sup = 0
            for r in range(k):
                if y0[r]:
                    sup |= 1 << r
            m = sup
            while m:
                s0 = 0
                for r in popm[m]:
                    s0 += y0[r]
                s1 = 0
                for b in popm[Nm[m]]:
                    s1 += y1[b]
                if s0 > s1:
                    return False
                m = (m - 1) & sup
            return True

        def ok_future(s_, h, ymask, rem):
            fut = pp - 1 - s_
            if fut == 0:
                return not any(rem)
            remmask = 0
            for r in range(k):
                if rem[r]:
                    remmask |= 1 << r
            rows, hubs = ymask | (1 << h), 1 << h
            NA, HB = [], []
            for t in range(1, fut + 1):
                rows = Nm[rows]
                hubs = Nm[hubs] & remmask
                if not hubs:
                    return False
                al = 0
                for h2 in popm[hubs]:
                    al |= Am[s_ + t][h2]
                NA.append(rows & al & remmask)
                HB.append(hubs)
            m = remmask
            while m:
                cap = 0
                for t in range(fut):
                    if m & NA[t]:
                        cap += R
                    if m & HB[t]:
                        cap += 1
                need = 0
                for r in popm[m]:
                    need += rem[r]
                if need > cap:
                    return False
                m = (m - 1) & remmask
            return True

        def gen_cols(s_, h, rem, prev):
            allowed = [r for r in popm[Am[s_][h]] if rem[r] > 0]
            if rnd is not None:
                allowed.sort(key=lambda r: (-(prev[r] if prev else 0) * rnd.random(), -rem[r] * rnd.random()))
            elif prev is not None:
                allowed.sort(key=lambda r: (-prev[r], -rem[r]))
            else:
                allowed.sort(key=lambda r: -rem[r])
            na = len(allowed)
            suf = [0] * (na + 1)
            for i in range(na - 1, -1, -1):
                suf[i] = suf[i + 1] + rem[allowed[i]]
            y = [0] * k

            def rec(i, left):
                if left == 0:
                    yield y[:]
                    return
                if i == na or suf[i] < left:
                    return
                r = allowed[i]
                for v in range(min(left, rem[r]), max(0, left - suf[i + 1]) - 1, -1):
                    y[r] = v
                    yield from rec(i + 1, left - v)
                y[r] = 0
            yield from rec(0, R)

        def dfs(s_, hprev, yprev, rem):
            nodes[0] += 1
            if nodes[0] & 127 == 0 and time.time() - t0 > tl:
                raise TimeoutError
            if s_ == pp:
                return True
            key = (s_, hprev, tuple(yprev) if yprev else None, tuple(rem))
            if key in fail:
                return False
            hubs = [h for h in range(k) if rem[h] > 0 and (hprev is None or Pm[hprev] >> h & 1)]
            if rnd is not None:
                rnd.shuffle(hubs)
                if hprev in hubs and rnd.random() < 0.7:
                    hubs.remove(hprev)
                    hubs.insert(0, hprev)
            else:
                hubs.sort(key=lambda h: (h != hprev, -rem[h]))
            for h in hubs:
                rem[h] -= 1
                for y in gen_cols(s_, h, rem, yprev):
                    if yprev is not None and not hall(yprev, y):
                        continue
                    ym = 0
                    for r in range(k):
                        if y[r]:
                            rem[r] -= y[r]
                            ym |= 1 << r
                    ok = ok_future(s_, h, ym, rem) and dfs(s_ + 1, h, y, rem)
                    for r in range(k):
                        rem[r] += y[r]
                    if ok:
                        sol[s_] = (h, y)
                        rem[h] += 1
                        return True
                rem[h] += 1
            fail.add(key)
            return False

        try:
            if not dfs(0, None, None, list(cnt)):
                return None
        except TimeoutError:
            return None
        # rows from the column counts: match each row's previous class to the next column's slots
        g = [[0] * pp for _ in range(dp)]
        for s_ in range(pp):
            g[0][s_] = sol[s_][0]
        col = [r for r in range(k) for _ in range(sol[0][1][r])]
        for i in range(R):
            g[i + 1][0] = col[i]
        for s_ in range(1, pp):
            slots = [r for r in range(k) for _ in range(sol[s_][1][r])]
            match = [-1] * R

            def aug(i, seen):
                a = g[i + 1][s_ - 1]
                for j in range(R):
                    if not seen[j] and Pm[a] >> slots[j] & 1:
                        seen[j] = True
                        if match[j] < 0 or aug(match[j], seen):
                            match[j] = i
                            return True
                return False
            for i in range(R):
                aug(i, [False] * R)
            for j in range(R):
                g[match[j] + 1][s_] = slots[j]
        return g

    def feasible_exact(C, D, budget_s):
        stop = time.time() + budget_s
        g = feas_dfs(C, D, min(0.15, budget_s), None)
        tries = 0
        while g is None and time.time() < stop:
            tries += 1
            g = feas_dfs(C, D, min(0.1 * (1 + tries // 4), stop - time.time()), rng)
        return g

    # staircase over (C, D): for each pipeline threshold C (ascending), the smallest gradient threshold
    # D that is feasible, restricted to pairs the fitted surrogate rates better than the best so far
    if dp > 1:
        dvals = sorted({t[x][y] for t in tabs for x in range(k) for y in range(k) if t[x][y] < INF})
        cur = min(wa * parts(g, tabs)[0] + wb * parts(g, tabs)[1] for _, g in scored)
        stair_end = t_start + time_cap * 0.5
        DEBUG["stair_start"] = round(time.time() - t_start, 1)
        for C in pipe_vals:
            if time.time() > stair_end:
                break
            cand = [D for D in dvals if wa * C + wb * D < cur - 1e-9]
            if not cand:
                if wa * C + wb * dvals[0] >= cur:
                    break
                continue
            per = max(0.2, (stair_end - time.time()) / 12)
            g = feasible_exact(C, cand[-1], per)
            if g is None:
                continue
            lo, hi = 0, len(cand) - 1     # cand[hi] feasible; find the smallest feasible
            while lo < hi and time.time() < stair_end:
                mid_ = (lo + hi) // 2
                g2 = feasible_exact(C, cand[mid_], per / 2)
                if g2 is not None:
                    hi, g = mid_, g2
                else:
                    lo = mid_ + 1
            c1 = cost(grid_to_rm(g))
            rg = [r[::-1] for r in g]
            c2 = cost(grid_to_rm(rg))
            scored.append((c1, g))
            scored.append((c2, rg))
            C_, D_ = parts(g, tabs)
            cur = min(cur, wa * C_ + wb * D_)
            DEBUG.setdefault("stair", []).append((round(C, 4), round(D_, 2), round(min(c1, c2), 2)))
        scored.sort(key=lambda x: x[0])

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
    while time.time() - t_start < time_cap * 0.75 and runs < MAX_RUNS:
        g0 = starts[runs % len(starts)]
        _, g = sa_surrogate(g0, SA_STEPS, (0.01, 0.03, 0.002)[(runs // len(starts)) % 3], (1e-3, 0.1, 0.03)[runs % 3])
        scored.append((cost(grid_to_rm(g)), g))
        scored.append((cost(grid_to_rm([r[::-1] for r in g])), [r[::-1] for r in g]))
        runs += 1
    scored.sort(key=lambda x: x[0])

    # ---- refinement with cost_fn: class-level swaps, hub-row and column-order moves ----
    def refine(g, c, max_calls):
        g = [r[:] for r in g]
        stop = calls + max_calls
        stall = 0
        while calls < min(stop, budget) and time.time() - t_start < time_cap and stall < 4 * n:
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
