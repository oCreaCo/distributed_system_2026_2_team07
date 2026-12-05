"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

opt_v2 (2026-12-05): agent_cc's program (output/agent_cc/best_program.py) adapted to the corrected simulator, plus
an exact-style threshold search. Bottleneck-threshold construction on a class-level grid, then budgeted refinement.

1. GPUs with identical link profiles are grouped into classes (regions); any two GPUs of a class are
   interchangeable, so a placement is a dp x pp grid of class labels (row = replica, column = stage, row 0 = hub).
2. The iteration time is dominated by two bottlenecks: C, the slowest pipeline link used by any row (paid on every
   micro-batch), and D, the slowest gradient link from a GPU of a column to that column's hub. The gradient size per
   column is not given: the first and the last stage may hold extra parameters (embedding / output layer).
   A threshold search (simulated annealing on violation counts) under three hypotheses (no extra, extra on the first
   stage, extra on the last) gives Pareto candidates (C, D), which are scored with cost_fn.
3. T ~ a*C + b*D + c is fitted to the cost_fn values; the extra gradient fractions of the first and last stage
   (ef, el on a 7 x 7 grid) are chosen by fit residual. Banded constructions and surrogate SA add candidates.
4. Exact-style staircase: for each pipeline threshold C the smallest D is searched with a pure-Python DFS over
   columns (a column = hub class + count vector of the interchangeable non-hub rows; rows move between consecutive
   columns only along allowed pipeline pairs; a Hall check prunes the classes left over), with randomized restarts,
   and with a large-neighbourhood repair (free a few rows, re-fill them exactly) as fallback. The rest of the window
   tries a smaller D at the best grid's C.
5. The remaining budget goes to cost_fn hill climbing (class swaps, hub-row swaps, row segment reversal).
"""
import math
import random
import time


# EVOLVE-BLOCK-START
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
    DFS_TIME = 6.0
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

    # ---- exact-style feasibility search: is there a grid with every pipeline link <= C and every
    # gradient link <= D? Non-hub rows are interchangeable, so a column is (hub class, count vector);
    # columns are filled left to right by DFS. The next column's counts come from moving each row
    # along an allowed pipeline pair (so a row matching exists), and a Hall check on the classes left
    # over against the cells still reachable prunes the rest. Randomized restarts, time-limited. ----
    R = dp - 1
    NFULL = 1 << k
    popm = [[r for r in range(k) if m >> r & 1] for m in range(NFULL)]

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

        def ok_future(s_, h, y, rem):
            # Hall check for the classes still to place against the cells that can take them: a row now
            # in class a can be in column s_+t only in classes within t allowed pipeline steps of a
            fut = pp - 1 - s_
            if fut == 0:
                return not any(rem)
            remmask = 0
            for r in range(k):
                if rem[r]:
                    remmask |= 1 << r
            reach = {a: 1 << a for a in range(k) if y[a]}
            hubs = 1 << h
            f = [0] * NFULL
            W = 0
            for t in range(1, fut + 1):
                hubs = Nm[hubs] & remmask
                if not hubs:
                    return False
                al = 0
                for h2 in popm[hubs]:
                    al |= Am[s_ + t][h2]
                for a in reach:
                    reach[a] = Nm[reach[a]]
                    f[reach[a] & al & remmask] += y[a]
                    W += y[a]
                f[hubs] += 1
                W += 1
            for i in range(k):      # f[m] = weight of the cells whose class set lies inside m
                bit = 1 << i
                for m in range(NFULL):
                    if m & bit:
                        f[m] += f[m ^ bit]
            need = [0] * NFULL
            for m in range(1, NFULL):
                low = m & -m
                need[m] = need[m ^ low] + rem[low.bit_length() - 1]
            m = remmask
            while m:
                if need[m] > W - f[(NFULL - 1) ^ m]:
                    return False
                m = (m - 1) & remmask
            return True

        def gen_cols(s_, h, rem, prev):
            allowed = [r for r in popm[Am[s_][h]] if rem[r] > 0]
            if rnd is not None:
                allowed.sort(key=lambda r: (-(prev[r] if prev else 0) * rnd.random(), -rem[r] * rnd.random()))
            elif prev is not None:
                allowed.sort(key=lambda r: (tabs[s_][r][h], -prev[r], -rem[r]))
            else:
                allowed.sort(key=lambda r: (tabs[s_][r][h], -rem[r]))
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

        def gen_moves(s_, h, rem, prev):
            # count vectors reachable from the previous column by moving each row along an allowed
            # pipeline pair: a perfect row matching exists by construction. Rows prefer their class.
            amask = Am[s_][h]
            src = [a for a in range(k) if prev[a]]
            if rnd is not None:
                rnd.shuffle(src)
            succ = []
            for a in src:
                lst = [b for b in popm[Pm[a] & amask] if rem[b] > 0]
                if not lst:
                    return
                if rnd is not None:
                    rnd.shuffle(lst)
                    if a in lst and rnd.random() < 0.8:
                        lst.remove(a)
                        lst.insert(0, a)
                else:
                    lst.sort(key=lambda b: (tabs[s_][b][h], b != a, -rem[b]))
                succ.append(lst)
            y = [0] * k
            seen = set()

            def rec(i):
                if i == len(src):
                    t = tuple(y)
                    if t not in seen:
                        seen.add(t)
                        yield list(t)
                    return
                lst = succ[i]

                def dist(j, left):
                    if left == 0:
                        yield from rec(i + 1)
                        return
                    if j == len(lst):
                        return
                    b = lst[j]
                    cap = rem[b] - y[b]
                    lo = left if j == len(lst) - 1 else 0
                    for v in range(min(left, cap), lo - 1, -1):
                        y[b] += v
                        yield from dist(j + 1, left - v)
                        y[b] -= v
                yield from dist(0, prev[src[i]])
            yield from rec(0)

        def dfs(s_, hprev, yprev, rem):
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
                for y in (gen_cols(s_, h, rem, None) if yprev is None else gen_moves(s_, h, rem, yprev)):
                    nodes[0] += 1
                    if nodes[0] & 127 == 0 and time.time() - t0 > tl:
                        raise TimeoutError
                    ym = 0
                    for r in range(k):
                        if y[r]:
                            rem[r] -= y[r]
                            ym |= 1 << r
                    ok = ok_future(s_, h, y, rem) and dfs(s_ + 1, h, y, rem)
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
    # D that is feasible, restricted to pairs the fitted surrogate rates better than the best so far
    if dp > 1:
        dvals = sorted({t[x][y] for t in tabs for x in range(k) for y in range(k) if t[x][y] < INF})
        cur = min(wa * parts(g, tabs)[0] + wb * parts(g, tabs)[1] for _, g in scored)
        stair_end = min(time.time() + DFS_TIME, t_start + hard_cap - 1.0)
        # the SA above may have missed the smallest feasible pipeline threshold: bisect below it
        lo, hi = 0, min(ci0, len(pipe_vals) - 1)
        while lo < hi and time.time() < stair_end:
            mid_ = (lo + hi) // 2
            if feasible_exact(pipe_vals[mid_], INF, 0.3) is not None:
                hi = mid_
            else:
                lo = mid_ + 1
        for C in pipe_vals[hi:]:
            if time.time() > stair_end:
                break
            cand = [D for D in dvals if wa * C + wb * D < cur - 1e-9]
            if not cand:
                if wa * C + wb * dvals[0] >= cur:
                    break
                continue
            per = max(0.3, (stair_end - time.time()) / 6)
            g = feasible_exact(C, cand[-1], per / 2)
            if g is None:
                # repair the best grid seen so far that already meets this C
                base = [h for _, h in scored if parts(h, tabs)[0] <= C]
                if base:
                    g = lns_repair(min(base, key=fsur_cd), C, cand[-1], per / 2)
            if g is None:
                continue
            lo, hi = 0, len(cand) - 1     # cand[hi] feasible; find the smallest feasible
            while lo < hi and time.time() < stair_end:
                mid_ = (lo + hi) // 2
                g2 = feasible_exact(C, cand[mid_], per / 2)
                if g2 is None:
                    g2 = lns_repair(g, C, cand[mid_], per / 2)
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
            if g2 is None:
                g2 = lns_repair(g, C_, lower[-1], stair_end - time.time())
            if g2 is None:
                break
            g = g2
            scored.append((cost(grid_to_rm(g)), g))
            rg = [r[::-1] for r in g]
            scored.append((cost(grid_to_rm(rg)), rg))
        scored.sort(key=lambda x: x[0])
    refine_end = min(time_cap + (time.time() - t_dfs), hard_cap)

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

# load2x copy
