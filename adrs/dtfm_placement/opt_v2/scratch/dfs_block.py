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
        for C in pipe_vals[ci0:]:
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
        scored.sort(key=lambda x: x[0])

