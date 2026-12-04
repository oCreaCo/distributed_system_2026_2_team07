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
            if rng is not None:
                rng.shuffle(hubs)
                if hprev in hubs and rng.random() < 0.7:
                    hubs.remove(hprev); hubs.insert(0, hprev)
            else:
                hubs.sort(key=lambda h: (h != hprev, -rem[h]))
            for h in hubs:
                rem[h] -= 1
                for y in gen_cols(s, h, rem, yprev):
                    if yprev is not None and not hall(yprev, y):
                        continue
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
