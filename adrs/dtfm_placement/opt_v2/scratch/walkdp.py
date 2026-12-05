"""Hub-fixed exact test via walk usage vectors (round 2).

Given the hub row H, non-hub rows are independent walks: column s class in A_s(H_s), consecutive pipe <= C.
Only coupling: total class counts. So: U = set of usage vectors of valid walks; need R vectors of U summing to rem.
Usage vectors are packed SWAR-style (8 bits per class, guard bit 7) so residual - v and the >= 0 test are int ops.
"""
import sys, os, time, random
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)

B = 8


def make(k, pp, dp, Pm, Am):
    R = dp - 1
    GUARD = sum(1 << (B * a + B - 1) for a in range(k))
    unit = [1 << (B * a) for a in range(k)]

    def walk_vectors(H, rem):
        remp = sum(rem[a] << (B * a) for a in range(k))
        # states: class -> set of packed usage
        cur = {}
        m0 = Am[0][H[0]]
        for a in range(k):
            if m0 >> a & 1 and rem[a] > 0:
                cur[a] = {unit[a]}
        for s in range(1, len(H)):
            ms = Am[s][H[s]]
            nxt = {}
            for a, us in cur.items():
                for b in range(k):
                    if Pm[a] >> b & 1 and ms >> b & 1 and rem[b] > 0:
                        ub = unit[b]
                        tgt = nxt.setdefault(b, set())
                        for u in us:
                            v = u + ub
                            if ((remp | GUARD) - v) & GUARD == GUARD:
                                tgt.add(v)
            cur = nxt
            if not cur:
                return []
        out = set()
        for us in cur.values():
            out |= us
        return list(out)

    def solve(H, rem, tl=1.0):
        """returns list of R packed vectors or None (infeasible) or 'TO'."""
        t0 = time.time()
        U = walk_vectors(H, rem)
        if not U:
            return None
        remp = sum(rem[a] << (B * a) for a in range(k))
        # index vectors by the classes they contain
        by = [[u for u in U if (u >> (B * a)) & 0x7F] for a in range(k)]
        fail = set()
        sol = []
        nodes = [0]

        def rec(res, left):
            if left == 0:
                return res == 0
            if res in fail:
                return False
            nodes[0] += 1
            if nodes[0] & 1023 == 0 and time.time() - t0 > tl:
                raise TimeoutError
            # branch on the class with residual > 0 having the fewest candidate vectors
            best = None
            for a in range(k):
                if (res >> (B * a)) & 0x7F:
                    if best is None or len(by[a]) < len(by[best]):
                        best = a
            rg = res | GUARD
            for u in by[best]:
                r2 = rg - u
                if r2 & GUARD == GUARD:
                    sol.append(u)
                    if rec(r2 ^ GUARD, left - 1):
                        return True
                    sol.pop()
            fail.add(res)
            return False
        try:
            ok = rec(remp, R)
        except TimeoutError:
            return "TO"
        return sol if ok else None

    return solve, walk_vectors


if __name__ == "__main__":
    import exact_milp as E, topologies as T, optima
    from cd_analysis import cd
    opt = optima.load()
    nsample = int(os.environ.get("NS", "0"))
    for nm in sys.argv[1:]:
        n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
        k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
        C, D, _, g = cd(topo, opt[nm]["rank_map"]); C *= 1 + 1e-12; D *= 1 + 1e-12
        Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
        Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= D) for h in range(k)] for s in range(pp)]
        solve, wv = make(k, pp, dp, Pm, Am)
        H = list(g[0]); rem = list(cnt)
        for h in H: rem[h] -= 1
        t = time.time(); r = solve(H, rem, 10); U = wv(H, rem)
        print(nm, "k", k, "cnt", cnt, "opt hub", H, "|U|", len(U), "->", "found" if isinstance(r, list) else r, f"{time.time()-t:.3f}s", flush=True)
        if nsample:
            # all hub walks, test each (time each)
            walks = []
            used = [0] * k; w = []
            def rec(s):
                if s == pp:
                    walks.append(tuple(w)); return
                for h in (range(k) if s == 0 else [b for b in range(k) if Pm[w[-1]] >> b & 1]):
                    if used[h] < cnt[h]:
                        used[h] += 1; w.append(h); rec(s + 1); w.pop(); used[h] -= 1
            rec(0)
            rnd = random.Random(0); rnd.shuffle(walks)
            st = {"found": 0, "none": 0, "TO": 0}; t = time.time()
            for W in walks[:nsample]:
                rem = list(cnt)
                for h in W: rem[h] -= 1
                r = solve(list(W), rem, 1.0)
                st["found" if isinstance(r, list) else ("TO" if r == "TO" else "none")] += 1
            print("   walks", len(walks), "sample", nsample, st, f"{(time.time()-t)/nsample*1000:.1f} ms/hub", flush=True)
