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

