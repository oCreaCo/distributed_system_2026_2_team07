"""Prototype: pure-Python exact feasibility for thresholds (C, D) via column-count DFS with Hall checks.
Grid rows = replicas (row 0 hub), columns = stages. Non-hub rows are interchangeable, so a column is (hub, count vector)."""
import time, itertools

def make_feas(k, cnt, pipe, tw, pp, dp):
    """tw[s][r][h]: gradient link time member r -> hub h for column s. Returns feas(C, D, time_limit) -> grid|None|'timeout'."""
    subsets = [[r for r in range(k) if m >> r & 1] for m in range(1 << k)]

    def feas(C, D, tl=2.0, node_cap=None):
        t0 = time.time()
        P = [[b for b in range(k) if pipe[a][b] <= C] for a in range(k)]
        Pm = [sum(1 << b for b in P[a]) for a in range(k)]
        A = [[[r for r in range(k) if tw[s][r][h] <= D] for h in range(k)] for s in range(pp)]
        nodes = [0]
        fail = set()
        R = dp - 1

        def hall(y0, y1):
            # transport y0 -> y1 along P edges (perfect, totals equal) iff for all X subset supp(y0): y0(X) <= y1(N(X))
            sup = [r for r in range(k) if y0[r]]
            n = len(sup)
            for m in range(1, 1 << n):
                s0 = 0; nm = 0
                for i in range(n):
                    if m >> i & 1:
                        s0 += y0[sup[i]]; nm |= Pm[sup[i]]
                s1 = 0
                for b in range(k):
                    if nm >> b & 1:
                        s1 += y1[b]
                if s0 > s1:
                    return False
            return True

        def ok_future(s, rem):
            # each remaining region must fit into future columns (any hub): count cells it can occupy
            fut = pp - 1 - s
            if fut == 0:
                return all(v == 0 for v in rem)
            for r in range(k):
                if rem[r] > 0:
                    cap = 0
                    for s2 in range(s + 1, pp):
                        if any(r in A[s2][h] or r == h for h in range(k) if cnt[h] > 0):
                            cap += dp
                    if rem[r] > cap:
                        return False
            return True

        def gen_cols(s, h, rem, prev):
            """yield count vectors y (sum R) with support in A[s][h], y <= rem (after hub)."""
            allowed = [r for r in A[s][h] if rem[r] > 0]
            # order: regions used in prev column first (rows continue), then by remaining count
            if prev is not None:
                allowed.sort(key=lambda r: (-prev[r], -rem[r]))
            else:
                allowed.sort(key=lambda r: -rem[r])
            y = [0] * k
            def rec(i, left):
                if left == 0:
                    yield y[:]
                    return
                if i == len(allowed):
                    return
                r = allowed[i]
                hi = min(left, rem[r])
                for v in range(hi, -1, -1):
                    y[r] = v
                    yield from rec(i + 1, left - v)
                y[r] = 0
            yield from rec(0, R)

        sol = [None] * pp

        def dfs(s, hprev, yprev, rem):
            nodes[0] += 1
            if time.time() - t0 > tl:
                raise TimeoutError
            if s == pp:
                return True
            key = (s, hprev, tuple(yprev) if yprev else None, tuple(rem))
            if key in fail:
                return False
            hubs = [h for h in range(k) if rem[h] > 0 and (hprev is None or h in P[hprev])]
            hubs.sort(key=lambda h: (h != hprev, -rem[h]))
            for h in hubs:
                rem[h] -= 1
                for y in gen_cols(s, h, rem, yprev):
                    if yprev is not None and not hall(yprev, y):
                        continue
                    for r in range(k):
                        rem[r] -= y[r]
                    if ok_future(s, rem) and dfs(s + 1, h, y, rem):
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
        # build rows: decompose transports column to column into walks
        rows = [[None] * pp for _ in range(dp)]
        for s in range(pp):
            rows[0][s] = sol[s][0]
        # assign column 0 non-hub
        cur = []
        for r in range(k):
            cur += [r] * sol[0][1][r]
        for i, r in enumerate(cur):
            rows[i + 1][0] = r
        for s in range(1, pp):
            need = sol[s][1][:]
            # bipartite matching rows (with region rows[i][s-1]) -> regions with need, via augmenting paths
            slots = []
            for r in range(k):
                slots += [r] * need[r]
            match = [-1] * len(slots)  # slot -> row
            def try_row(i, seen):
                a = rows[i + 1][s - 1]
                for j, b in enumerate(slots):
                    if b in P[a] and not seen[j]:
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
