"""Prototype v2: column-count DFS with Hall checks + reachability-aware future Hall pruning (bitmasks)."""
import time

def make_feas(k, cnt, pipe, tw, pp, dp):
    R = dp - 1
    FULL = (1 << k) - 1
    popm = [[r for r in range(k) if m >> r & 1] for m in range(1 << k)]

    def feas(C, D, tl=2.0, rng=None):
        t0 = time.time()
        Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
        # neighbourhood of a mask
        Nm = [0] * (1 << k)
        for m in range(1, 1 << k):
            low = m & -m; r = low.bit_length() - 1
            Nm[m] = Nm[m ^ low] | Pm[r]
        Am = [[sum(1 << r for r in range(k) if tw[s][r][h] <= D) for h in range(k)] for s in range(pp)]
        # quick global check: every region must be placeable somewhere
        nodes = [0]
        fail = set()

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
                nm = Nm[m]; s1 = 0
                for b in popm[nm]:
                    s1 += y1[b]
                if s0 > s1:
                    return False
                m = (m - 1) & sup
            return True

        NFULL = 1 << k
        def ok_future(s, h, y, rem):
            fut = pp - 1 - s
            if fut == 0:
                return not any(rem)
            remmask = 0
            for r in range(k):
                if rem[r]:
                    remmask |= 1 << r
            # per current row class a: the classes it can occupy t steps later (and that the hubs allow)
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
                    al |= Am[s + t][h2]
                for a in reach:
                    reach[a] = Nm[reach[a]]
                    f[reach[a] & al & remmask] += y[a]
                    W += y[a]
                f[hubs] += 1
                W += 1
            # f(Y) = weight of items whose mask is inside Y (zeta transform)
            for i in range(k):
                bit = 1 << i
                for m in range(NFULL):
                    if m & bit:
                        f[m] += f[m ^ bit]
            need = [0] * NFULL
            for m in range(1, NFULL):
                low = m & -m
                need[m] = need[m ^ low] + rem[low.bit_length() - 1]
            m = remmask
            full = NFULL - 1
            while m:
                if need[m] > W - f[full ^ m]:
                    return False
                m = (m - 1) & remmask
            return True

        def gen_cols(s, h, rem, prev):
            amask = Am[s][h]
            allowed = [r for r in popm[amask] if rem[r] > 0]
            if rng is not None:
                allowed.sort(key=lambda r: (-(prev[r] if prev else 0) * rng.random(), -rem[r] * rng.random()))
            elif prev is not None:
                allowed.sort(key=lambda r: (-prev[r], -rem[r]))
            else:
                allowed.sort(key=lambda r: -rem[r])
            y = [0] * k
            # suffix capacity for pruning
            na = len(allowed)
            suf = [0] * (na + 1)
            for i in range(na - 1, -1, -1):
                suf[i] = suf[i + 1] + rem[allowed[i]]
            def rec(i, left):
                if left == 0:
                    yield y[:]
                    return
                if i == na or suf[i] < left:
                    return
                r = allowed[i]
                hi = min(left, rem[r])
                lo = max(0, left - suf[i + 1])
                for v in range(hi, lo - 1, -1):
                    y[r] = v
                    yield from rec(i + 1, left - v)
                y[r] = 0
            yield from rec(0, R)

        def gen_moves(s, h, rem, prev):
            """count vectors reachable from the previous column by moving each row along an allowed pipeline pair
            (Hall-feasible by construction); rows prefer to stay in their class. Deduplicated."""
            amask = Am[s][h]
            src = [a for a in range(k) if prev[a]]
            if rng is not None:
                rng.shuffle(src)
            succ = []
            for a in src:
                lst = [b for b in popm[Pm[a] & amask] if rem[b] > 0]
                if rng is not None:
                    rng.shuffle(lst)
                    if a in lst and rng.random() < 0.8:
                        lst.remove(a); lst.insert(0, a)
                else:
                    lst.sort(key=lambda b: (b != a, -rem[b]))
                if not lst:
                    return
                succ.append(lst)
            y = [0] * k
            seen = set()
            ns = len(src)
            def rec(i):
                if i == ns:
                    t = tuple(y)
                    if t not in seen:
                        seen.add(t)
                        yield list(t)
                    return
                a = src[i]; lst = succ[i]
                def dist(j, left):
                    if left == 0:
                        yield from rec(i + 1)
                        return
                    if j == len(lst):
                        return
                    b = lst[j]
                    cap = rem[b] - y[b]
                    if j == len(lst) - 1:
                        if left <= cap:
                            y[b] += left
                            yield from rec(i + 1)
                            y[b] -= left
                        return
                    for v in range(min(left, cap), -1, -1):
                        y[b] += v
                        yield from dist(j + 1, left - v)
                        y[b] -= v
                yield from dist(0, prev[a])
            yield from rec(0)

        sol = [None] * pp

        def dfs(s, hprev, yprev, rem):
            nodes[0] += 1
            if nodes[0] & 255 == 0 and time.time() - t0 > tl:
                raise TimeoutError
            if s == pp:
                return True
            key = (s, hprev, tuple(yprev) if yprev else None, tuple(rem))
            if key in fail:
                return False
            hubs = [h for h in range(k) if rem[h] > 0 and (hprev is None or Pm[hprev] >> h & 1)]
            # hub value ordering: classes whose allowed set covers the most remaining GPUs first (noisy in restarts)
            def cover(h):
                m = Am[s][h]
                return sum(rem[r] for r in range(k) if m >> r & 1)
            if rng is not None:
                hubs.sort(key=lambda h: -cover(h) * (0.7 + 0.6 * rng.random()))
            else:
                hubs.sort(key=lambda h: -cover(h))
            for h in hubs:
                rem[h] -= 1
                for y in (gen_cols(s, h, rem, None) if yprev is None else gen_moves(s, h, rem, yprev)):
                    ym = 0
                    for r in range(k):
                        if y[r]:
                            rem[r] -= y[r]; ym |= 1 << r
                    if ok_future(s, h, y, rem) and dfs(s + 1, h, y, rem):
                        sol[s] = (h, y)
                        for r in range(k):
                            rem[r] += y[r]
                        rem[h] += 1
                        return True
                    for r in range(k):
                        rem[r] += y[r]
                rem[h] += 1
            fail.add(key)
            return False

        try:
            found = dfs(0, None, None, list(cnt))
        except TimeoutError:
            return "timeout", nodes[0]
        if not found:
            return None, nodes[0]
        rows = [[None] * pp for _ in range(dp)]
        for s in range(pp):
            rows[0][s] = sol[s][0]
        cur = []
        for r in range(k):
            cur += [r] * sol[0][1][r]
        for i, r in enumerate(cur):
            rows[i + 1][0] = r
        for s in range(1, pp):
            slots = []
            for r in range(k):
                slots += [r] * sol[s][1][r]
            match = [-1] * len(slots)
            def try_row(i, seen):
                a = rows[i + 1][s - 1]
                for j, b in enumerate(slots):
                    if (Pm[a] >> b & 1) and not seen[j]:
                        seen[j] = True
                        if match[j] == -1 or try_row(match[j], seen):
                            match[j] = i
                            return True
                return False
            for i in range(R):
                assert try_row(i, [False] * len(slots))
            for j, i in enumerate(match):
                rows[i + 1][s] = slots[j]
        return rows, nodes[0]
    return feas
