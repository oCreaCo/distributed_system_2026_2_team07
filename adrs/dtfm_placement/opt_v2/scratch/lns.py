"""Prototype: large-neighbourhood search for a grid meeting thresholds (C, D).
Destroy a few rows (always the violating ones, plus random ones; sometimes the hub row), re-solve them exactly with a
column-count DFS (freed non-hub rows are interchangeable; kept rows fix the cells and restrict the hub)."""
import time, random

def make_lns(k, cnt, pipe, tw, pp, dp):
    NF = 1 << k
    popm = [[r for r in range(k) if m >> r & 1] for m in range(NF)]

    def masks(C, D):
        Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
        Nm = [0] * NF
        for m in range(1, NF):
            low = m & -m
            Nm[m] = Nm[m ^ low] | Pm[low.bit_length() - 1]
        # Am[s][h]: classes allowed with hub h in column s
        Am = [[sum(1 << r for r in range(k) if tw[s][r][h] <= D) for h in range(k)] for s in range(pp)]
        return Pm, Nm, Am

    def viol_rows(g, C, D, Pm, Am):
        bad = set()
        for d in range(dp):
            for s in range(pp - 1):
                if not Pm[g[d][s]] >> g[d][s + 1] & 1:
                    bad.add(d)
        hub_bad = False
        for s in range(pp):
            h = g[0][s]
            for d in range(1, dp):
                if not Am[s][h] >> g[d][s] & 1:
                    bad.add(d)
        return bad

    def solve_sub(g, free, with_hub, Pm, Nm, Am, tl, rnd):
        """re-fill rows `free` (non-hub indices) and the hub row if with_hub; return new grid or None."""
        t0 = time.time()
        R = len(free)
        kept = [d for d in range(1, dp) if d not in free]
        rem = [0] * k
        for d in free:
            for s in range(pp):
                rem[g[d][s]] += 1
        if with_hub:
            for s in range(pp):
                rem[g[0][s]] += 1
        # hub options per column: must admit every kept cell of the column
        hubopt = []
        for s in range(pp):
            if with_hub:
                hubopt.append([h for h in range(k) if all(Am[s][h] >> g[d][s] & 1 for d in kept)])
            else:
                hubopt.append([g[0][s]])
        nodes = [0]
        sol = [None] * pp
        fail = set()

        def gen(s, h, prev):
            amask = Am[s][h]
            if prev is None:
                allowed = [r for r in popm[amask] if rem[r] > 0]
                rnd.shuffle(allowed)
                y = [0] * k
                def rec(i, left):
                    if left == 0:
                        yield y[:]; return
                    if i == len(allowed):
                        return
                    r = allowed[i]
                    for v in range(min(left, rem[r]), -1, -1):
                        y[r] = v
                        yield from rec(i + 1, left - v)
                    y[r] = 0
                yield from rec(0, R)
                return
            src = [a for a in range(k) if prev[a]]
            rnd.shuffle(src)
            succ = []
            for a in src:
                lst = [b for b in popm[Pm[a] & amask] if rem[b] > 0]
                if not lst:
                    return
                rnd.shuffle(lst)
                if a in lst and rnd.random() < 0.8:
                    lst.remove(a); lst.insert(0, a)
                succ.append(lst)
            y = [0] * k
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

        def counts_ok(s):
            # cheap check: remaining cells of each class fit in remaining columns
            fut = pp - 1 - s
            tot = sum(rem)
            return tot == fut * (R + (1 if with_hub else 0))

        def dfs(s, hprev, yprev):
            if s == pp:
                return True
            nodes[0] += 1
            if nodes[0] & 63 == 0 and time.time() - t0 > tl:
                raise TimeoutError
            key = (s, hprev, tuple(yprev) if yprev else None, tuple(rem))
            if key in fail:
                return False
            hs = [h for h in hubopt[s] if (not with_hub or rem[h] > 0) and (hprev is None or Pm[hprev] >> h & 1)]
            rnd.shuffle(hs)
            for h in hs:
                if with_hub:
                    rem[h] -= 1
                for y in (gen(s, h, None) if yprev is None else gen(s, h, yprev)):
                    for r in range(k):
                        rem[r] -= y[r]
                    ok = dfs(s + 1, h, y)
                    for r in range(k):
                        rem[r] += y[r]
                    if ok:
                        sol[s] = (h, y)
                        if with_hub:
                            rem[h] += 1
                        return True
                if with_hub:
                    rem[h] += 1
            fail.add(key)
            return False

        if R == 0 and not with_hub:
            return None
        try:
            if R == 0:
                # only the hub row: walk
                pass
            if not dfs(0, None, None):
                return None
        except TimeoutError:
            return None
        ng = [r[:] for r in g]
        for s in range(pp):
            ng[0][s] = sol[s][0]
        col = [r for r in range(k) for _ in range(sol[0][1][r])]
        for i, d in enumerate(free):
            ng[d][0] = col[i]
        for s in range(1, pp):
            slots = [r for r in range(k) for _ in range(sol[s][1][r])]
            match = [-1] * R
            def aug(i, seen):
                a = ng[free[i]][s - 1]
                for j in range(R):
                    if not seen[j] and Pm[a] >> slots[j] & 1:
                        seen[j] = True
                        if match[j] < 0 or aug(match[j], seen):
                            match[j] = i; return True
                return False
            for i in range(R):
                aug(i, [False] * R)
            for j in range(R):
                ng[free[match[j]]][s] = slots[j]
        return ng

    def lns(g0, C, D, tl, rnd, rmax=4):
        t0 = time.time()
        Pm, Nm, Am = masks(C, D)
        g = [r[:] for r in g0]
        it = 0
        while time.time() - t0 < tl:
            it += 1
            bad = sorted(viol_rows(g, C, D, Pm, Am))
            hubbad = any(not Pm[g[0][s]] >> g[0][s + 1] & 1 for s in range(pp - 1))
            if not bad and not hubbad:
                return g, it
            with_hub = hubbad or rnd.random() < 0.3
            cand = [d for d in range(1, dp)]
            free = list(bad)
            rnd.shuffle(free)
            free = free[:rmax]
            others = [d for d in cand if d not in free]
            rnd.shuffle(others)
            while len(free) < rmax and others:
                free.append(others.pop())
            ng = solve_sub(g, sorted(free), with_hub, Pm, Nm, Am, 0.05, rnd)
            if ng is not None:
                g = ng
            else:
                # perturb: swap two random cells among free rows to diversify
                d1, d2 = rnd.choice(free), rnd.randrange(dp)
                s1, s2 = rnd.randrange(pp), rnd.randrange(pp)
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
        return None, it
    return lns, masks


def _solve_sub_for_test(k, cnt, pipe, tw, pp, dp, g, free, with_hub, Pm, Nm, Am, tl, rnd):
    import types
    lns, masks = make_lns(k, cnt, pipe, tw, pp, dp)
    solve_sub = [c.cell_contents for c in lns.__closure__ if callable(c.cell_contents) and c.cell_contents.__name__ == "solve_sub"][0]
    return solve_sub(g, free, with_hub, Pm, Nm, Am, tl, rnd)
