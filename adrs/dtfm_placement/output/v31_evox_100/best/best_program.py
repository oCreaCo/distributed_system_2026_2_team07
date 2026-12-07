"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

A placement is a rank_map: rank_map[gpu] = rank, with stage = rank % pp and replica = rank // pp.
GPUs that share a stage form one data-parallel group (gradient sync every iteration); GPUs with the
same replica index form one pipeline (activations flow stage 0 -> 1 -> ... -> pp-1).

Algorithm: structure-aware clustering of GPUs into tight data-parallel stage groups using a
TCP-window-limited link-cost model, nearest-neighbour ordering of stages along the pipeline,
min-max bipartite matching of replicas, and simulated-annealing refinement with stage/replica-
aware moves.
"""
import random
import math


# EVOLVE-BLOCK-START
def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    """Structure-aware construction followed by simulated annealing.

    1. Build link-cost matrices from a TCP-window-limited bandwidth model
       (``min(bw, 10 MB / RTT)``) for the two dominant traffic patterns: the
       8 MB pipeline activation and the ~400 MB data-parallel gradient sync.
       Both patterns are round-trip, so charge the sum of the two one-way
       times (robust to asymmetric links).
    2. Cluster GPUs into ``pp`` balanced stage groups of size ``dp``: hubs are
       spread with farthest-point sampling, GPUs are assigned by distance with
       a size-``dp`` capacity, and the 1-centre / assignment steps are iterated
       so each data-parallel group is tight around its hub (replica 0).  Three
       independent constructions (k-centre, greedy region-growing, chain-split)
       are run from several diverse seeds.
    3. Order the stage groups along a nearest-neighbour path (2-opt refined),
       keep each hub at replica 0 and solve both the bottleneck (min-max) and
       the sum (Hungarian) bipartite matchings of the remaining replicas to the
       previous stage exactly.
    4. Refine with simulated annealing using replica swaps, stage swaps, hub
       swaps, whole-stage block swaps and arbitrary permutations, with
       stall-based restarts.  Small ``n`` also gets a few random permutations
       to avoid construction bias.
    """
    n = pp * dp
    rng = random.Random(12345)
    calls = 0

    def cost(rm):
        nonlocal calls
        calls += 1
        return cost_fn(rm)

    # --- Link cost matrices -------------------------------------------------
    def eff_bw(i, j):
        bw = bandwidth_gbps[i][j] * 125.0  # MB/s
        d = delay_ms[i][j]
        if d <= 0.0:
            d = 0.01
        # TCP window limit: ~10 MB / round-trip time (RTT = 2 * one-way delay)
        return min(bw, 5000.0 / d)

    dp_link = [[0.0] * n for _ in range(n)]
    pipe_link = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            b_ij = max(eff_bw(i, j), 0.01)
            b_ji = max(eff_bw(j, i), 0.01)
            # Both traffic patterns are round-trip: the payload flows i->j and
            # the response flows j->i, so charge the sum of the two one-way
            # times.  This is more faithful to the simulator than a one-way
            # model, especially on asymmetric links.
            dp_link[i][j] = dp_link[j][i] = 400.0 / b_ij + 400.0 / b_ji
            pipe_link[i][j] = pipe_link[j][i] = 8.0 / b_ij + 8.0 / b_ji

    # --- Heuristic construction --------------------------------------------
    # 1) Cluster GPUs into pp balanced stage groups.  The DP gradient sync
    #    funnels through replica 0, so a stage's cost is bounded by its worst
    #    member->hub link (min-max).  Farthest-point sampling spreads the
    #    initial hubs, a capacity-respecting greedy assignment balances the
    #    groups, and the 1-centre / assignment steps are iterated to tighten
    #    each group around its hub.
    centrality = [max(dp_link[i][j] for j in range(n) if j != i) for i in range(n)]

    def balanced_assign(hubs):
        pairs = []
        for g in range(n):
            for si in range(pp):
                pairs.append((dp_link[g][hubs[si]], g, si))
        pairs.sort()
        cap = [dp] * pp
        assign = [-1] * n
        for d, g, si in pairs:
            if assign[g] == -1 and cap[si] > 0:
                assign[g] = si
                cap[si] -= 1
        return assign

    # 2) Order clusters along a nearest-neighbour path.
    def cluster_dist(a, b):
        return sum(pipe_link[i][j] for i in a for j in b) / (len(a) * len(b))

    # 3) Keep each hub at replica 0 and match the remaining replicas to the
    #    previous stage.  The pipeline cost is a max over replicas, so solve
    #    the bottleneck (min-max) bipartite matching exactly with augmenting
    #    paths and a binary search on the threshold.
    def minmax_match(prev, cur, hub):
        m = dp - 1
        if m <= 0:
            return [hub]
        others = [g for g in cur if g != hub]
        cost_m = [[max(pipe_link[prev[i + 1]][others[j]],
                       pipe_link[others[j]][prev[i + 1]])
                   for j in range(m)] for i in range(m)]

        def try_match(t):
            match_r = [-1] * m

            def aug(i, seen):
                for j in range(m):
                    if cost_m[i][j] <= t and not seen[j]:
                        seen[j] = True
                        if match_r[j] == -1 or aug(match_r[j], seen):
                            match_r[j] = i
                            return True
                return False

            for i in range(m):
                if not aug(i, [False] * m):
                    return None
            return match_r

        vals = sorted({cost_m[i][j] for i in range(m) for j in range(m)})
        lo, hi = 0, len(vals) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if try_match(vals[mid]) is not None:
                hi = mid
            else:
                lo = mid + 1
        match_r = try_match(vals[lo])
        ordered = [hub] + [None] * m
        for j in range(m):
            ordered[match_r[j] + 1] = others[j]
        return ordered

    # Sum-minimising replica matching (Hungarian / Kuhn-Munkres): complementary
    # to the bottleneck one, since the simulator also charges the sum of link
    # times along each pipeline hop, not just the worst one.
    def hungarian(mat):
        m = len(mat)
        if m == 0:
            return []
        INF = float('inf')
        u = [0.0] * (m + 1)
        v = [0.0] * (m + 1)
        p = [0] * (m + 1)
        way = [0] * (m + 1)
        for i in range(1, m + 1):
            p[0] = i
            j0 = 0
            minv = [INF] * (m + 1)
            used = [False] * (m + 1)
            while True:
                used[j0] = True
                i0 = p[j0]
                delta = INF
                j1 = 0
                for j in range(1, m + 1):
                    if not used[j]:
                        cur = mat[i0 - 1][j - 1] - u[i0] - v[j]
                        if cur < minv[j]:
                            minv[j] = cur
                            way[j] = j0
                        if minv[j] < delta:
                            delta = minv[j]
                            j1 = j
                for j in range(m + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break
        ans = [-1] * m
        for j in range(1, m + 1):
            if p[j] > 0:
                ans[p[j] - 1] = j - 1
        return ans

    def hungarian_match(prev, cur, hub):
        m = dp - 1
        if m <= 0:
            return [hub]
        others = [g for g in cur if g != hub]
        mat = [[pipe_link[prev[i + 1]][others[j]] + pipe_link[others[j]][prev[i + 1]]
                for j in range(m)] for i in range(m)]
        asg = hungarian(mat)
        ordered = [hub] + [None] * m
        for i in range(m):
            ordered[i + 1] = others[asg[i]]
        return ordered

    def order_and_build(clusters, hubs):
        """Order stage clusters along the pipeline and build all matcher variants.

        A nearest-neighbour path over the clusters is built from every starting
        point, refined with 2-opt under both a total-cost and a bottleneck
        objective, and each ordering is paired with both the min-max and the
        Hungarian replica matcher, giving four candidates.
        """
        cd = [[cluster_dist(clusters[i], clusters[j]) for j in range(pp)] for i in range(pp)]
        cds = [[0.5 * (cd[i][j] + cd[j][i]) for j in range(pp)] for i in range(pp)]

        best_path, best_pc = None, None
        for start in range(pp):
            unvisited = set(range(pp))
            unvisited.discard(start)
            path = [start]
            while unvisited:
                cur = path[-1]
                nxt = min(unvisited, key=lambda c: cds[cur][c])
                path.append(nxt)
                unvisited.discard(nxt)
            pc = sum(cds[path[k]][path[k + 1]] for k in range(pp - 1))
            if best_pc is None or pc < best_pc:
                best_pc, best_path = pc, path

        # Two 2-opt refinements: one minimising total consecutive-stage link
        # cost, one minimising the worst (bottleneck) link.  The pipeline cost
        # is a max over stages, so the bottleneck path is often the better
        # proxy, but we build both and let the simulator decide.
        def two_opt(p, bottleneck):
            if pp < 4:
                return p
            improved = True
            sweeps = 0
            while improved and sweeps < 10:
                improved = False
                sweeps += 1
                for i in range(1, pp - 1):
                    for j in range(i + 1, pp):
                        if bottleneck:
                            cand = p[:i] + p[i:j + 1][::-1] + p[j + 1:]
                            mx_c = max(cds[cand[k]][cand[k + 1]] for k in range(pp - 1))
                            mx_p = max(cds[p[k]][p[k + 1]] for k in range(pp - 1))
                            if mx_c < mx_p - 1e-12:
                                p = cand
                                improved = True
                        else:
                            if j + 1 < pp:
                                delta = (cds[p[i - 1]][p[j]] + cds[p[i]][p[j + 1]]
                                         - cds[p[i - 1]][p[i]] - cds[p[j]][p[j + 1]])
                            else:
                                delta = cds[p[i - 1]][p[j]] - cds[p[i - 1]][p[i]]
                            if delta < -1e-12:
                                p[i:j + 1] = p[i:j + 1][::-1]
                                improved = True
            return p

        path_sum = two_opt(best_path[:], False)
        path_bn = two_opt(best_path[:], True)

        def build(path, matcher):
            cls = [clusters[c] for c in path]
            hbs = [hubs[c] for c in path]
            for s in range(1, pp):
                cls[s] = matcher(cls[s - 1], cls[s], hbs[s])
            rm = [0] * n
            for s in range(pp):
                for r in range(dp):
                    rm[cls[s][r]] = s + r * pp
            return rm

        # Build both orderings with both matchers: the bottleneck matcher is
        # optimal for the max-over-replicas pipeline cost, the Hungarian one
        # for the sum.  The simulator mixes both effects, so score all four.
        return (build(path_sum, minmax_match), build(path_bn, minmax_match),
                build(path_sum, hungarian_match), build(path_bn, hungarian_match))

    def build_from_seed(first_seed):
        """k-centre clustering from a farthest-point seed, then order+build."""
        seeds = [first_seed]
        while len(seeds) < pp:
            best_g, best_d = -1, -1.0
            for g in range(n):
                if g in seeds:
                    continue
                d = min(dp_link[g][s] for s in seeds)
                if d > best_d:
                    best_d, best_g = d, g
            seeds.append(best_g)
        hubs = seeds[:]
        assign = balanced_assign(hubs)
        for _ in range(4):
            new_hubs = []
            for si in range(pp):
                members = [g for g in range(n) if assign[g] == si]
                # 1-centre: minimise the worst link to the hub.
                hub = min(members, key=lambda h: max(dp_link[h][m] for m in members))
                new_hubs.append(hub)
            if new_hubs == hubs:
                break
            hubs = new_hubs
            assign = balanced_assign(hubs)
        clusters = [[] for _ in range(pp)]
        for g in range(n):
            clusters[assign[g]].append(g)
        # Hub first (replica 0), then members ordered by distance to the hub.
        for si in range(pp):
            clusters[si].sort(key=lambda g: dp_link[g][hubs[si]])
        return order_and_build(clusters, hubs)

    def build_from_groups(groups):
        """Turn an arbitrary partition into ``pp`` groups into rank_maps.

        The min-max centre of each group becomes its replica-0 hub; the groups
        are then ordered along the pipeline and matched by ``order_and_build``.
        """
        hbs = []
        for grp in groups:
            if not grp:
                hbs.append(-1)
                continue
            hub = min(grp, key=lambda h: max(dp_link[h][m] for m in grp))
            hbs.append(hub)
        cls = []
        for hub, grp in zip(hbs, groups):
            if not grp:
                cls.append([])
            else:
                cls.append([hub] + [x for x in grp if x != hub])
        return order_and_build(cls, hbs)

    def grow_construct(seed):
        """Greedy region growing: absorb the nearest remaining GPU repeatedly.

        Produces compact, geographically coherent DP groups that differ from
        the k-centre solution, giving the portfolio a genuinely different
        starting partition.
        """
        groups = []
        remaining = set(range(n))
        cur_seed = seed
        for _s in range(pp):
            if not remaining:
                groups.append([])
                continue
            if cur_seed not in remaining:
                cur_seed = next(iter(remaining))
            grp = [cur_seed]
            remaining.discard(cur_seed)
            while len(grp) < dp and remaining:
                best_g = min(remaining, key=lambda g: min(dp_link[g][m] for m in grp))
                grp.append(best_g)
                remaining.discard(best_g)
            groups.append(grp)
            if remaining:
                chosen = [x for gg in groups for x in gg]
                cur_seed = max(remaining, key=lambda g: min(dp_link[g][c] for c in chosen))
        return groups

    def chain_construct():
        """Split a nearest-neighbour path over all GPUs into ``pp`` groups.

        Respects the pipeline structure directly: consecutive stages end up on
        adjacent GPUs along a low-cost path, which is a good starting point
        when activation transfers dominate the cost.
        """
        ssum = [sum(pipe_link[i][j] for j in range(n)) for i in range(n)]
        start = min(range(n), key=lambda i: ssum[i])
        unv = set(range(n)) - {start}
        pth = [start]
        while unv:
            cur = pth[-1]
            nxt = min(unv, key=lambda c: pipe_link[cur][c])
            pth.append(nxt)
            unv.discard(nxt)
        return [pth[s * dp:(s + 1) * dp] for s in range(pp)]

    # Diverse starting seeds via farthest-point sampling over the most
    # central GPUs, so the candidates are spread across regions.
    order = sorted(range(n), key=lambda i: centrality[i])
    target = max(1, min(n, 2 * pp))
    cand_seeds = [order[0]]
    while len(cand_seeds) < target:
        best_g, best_d = -1, -1.0
        for g in order:
            if g in cand_seeds:
                continue
            d = min(dp_link[g][s] for s in cand_seeds)
            if d > best_d:
                best_d, best_g = d, g
        if best_g < 0:
            break
        cand_seeds.append(best_g)

    # Cheap closed-form proxy (max adjacent pipeline link + per-stage DP
    # radius) used to generate extra candidates without spending cost_fn
    # budget; the promising ones are then verified with cost_fn.
    def surrogate_scalar(rm):
        pos = [[-1] * dp for _ in range(pp)]
        for gpu in range(n):
            s = rm[gpu] % pp
            r = rm[gpu] // pp
            pos[s][r] = gpu
        dp_term = 0.0
        for s in range(pp):
            grp = pos[s]
            mx = 0.0
            for i in range(dp):
                for j in range(i + 1, dp):
                    c = dp_link[grp[i]][grp[j]]
                    if c > mx:
                        mx = c
            dp_term += mx
        pipe_term = 0.0
        for s in range(pp - 1):
            mx = 0.0
            for r in range(dp):
                c = pipe_link[pos[s][r]][pos[s + 1][r]]
                if c > mx:
                    mx = c
            pipe_term += mx
        return pipe_term + dp_term

    def surrogate_descent(rm, steps):
        cur = rm[:]
        cur_s = surrogate_scalar(cur)
        for _ in range(steps):
            i, j = rng.sample(range(n), 2)
            cur[i], cur[j] = cur[j], cur[i]
            s = surrogate_scalar(cur)
            if s < cur_s - 1e-15:
                cur_s = s
            else:
                cur[i], cur[j] = cur[j], cur[i]
        return cur

    best_rm = None
    best_cost = float('inf')
    scored = []

    def try_candidate(rm):
        nonlocal best_rm, best_cost
        if calls >= budget:
            return
        c = cost(rm)
        scored.append((c, rm))
        if c < best_cost:
            best_cost = c
            best_rm = rm[:]

    # k-centre clustering from many diverse seeds ...
    for cs in cand_seeds:
        for rm in build_from_seed(cs):
            try_candidate(rm)
    # ... greedy region-growing from a few diverse seeds ...
    for cs in cand_seeds[:max(1, min(len(cand_seeds), 3))]:
        for rm in build_from_groups(grow_construct(cs)):
            try_candidate(rm)
    # ... and a chain-split construction that respects the pipeline path.
    for rm in build_from_groups(chain_construct()):
        try_candidate(rm)

    # Surrogate-descent extra candidates (cheap, then verified).
    scored.sort(key=lambda x: x[0])
    # Deduplicate identical placements so the SA restart pool contains
    # genuinely diverse basins instead of repeated copies of the same one
    # (the same construction can be produced by several seeds).
    _seen = set()
    _uniq = []
    for _c, _rm in scored:
        _key = tuple(_rm)
        if _key not in _seen:
            _seen.add(_key)
            _uniq.append((_c, _rm))
    scored = _uniq
    for k in range(min(5, len(scored))):
        if calls >= budget - 2:
            break
        rm1 = surrogate_descent(scored[k][1], max(500, 30 * n))
        c1 = cost(rm1)
        if c1 < best_cost:
            best_cost = c1
            best_rm = rm1[:]

    # For small n, try random permutations as well.
    if n <= 16:
        for _ in range(min(20, budget - calls)):
            rm = list(range(n))
            rng.shuffle(rm)
            c = cost(rm)
            if c < best_cost:
                best_cost = c
                best_rm = rm[:]

    # --- Simulated annealing ------------------------------------------------
    # Exponential cooling from a moderately hot start; the move set mixes
    # replica reassignment, stage reassignment, hub swaps, whole-stage block
    # swaps and full permutations so both the DP groups and the pipeline
    # ordering can be repaired.  Stall-based restarts re-heat the search and
    # avoid burning the remaining budget inside a deep local optimum.  A
    # slice of the budget is reserved for a deterministic polish pass that
    # greedily covers pairs the stochastic sampler may have missed.
    polish_budget = min(budget // 4, max(10, budget // 8))
    sa_budget = max(1, budget - polish_budget)
    cur_rm = best_rm[:]
    cur_cost = best_cost
    cur_s = surrogate_scalar(cur_rm)
    T0 = max(best_cost * 0.08, 1e-6)
    Tend = max(best_cost * 0.001, 1e-9)
    stall = 0
    stall_limit = max(100, 5 * n)

    while calls < sa_budget:
        if stall >= stall_limit:
            # Occasionally restart from a diverse top candidate instead of
            # always from the global best, so the search does not collapse
            # onto a single basin.
            if scored and rng.random() < 0.3:
                k = rng.randrange(min(5, len(scored)))
                cur_cost, cur_rm = scored[k]
                cur_rm = cur_rm[:]
            else:
                cur_rm = best_rm[:]
                cur_cost = best_cost
            cur_s = surrogate_scalar(cur_rm)
            stall = 0

        frac = calls / sa_budget
        T = T0 * (Tend / T0) ** frac
        # Temperature-aware move set.  Disruptive moves (whole-stage block
        # swaps and full permutations) are only useful while the search is
        # still hot; once it cools they are almost always rejected, and every
        # rejected proposal still burns one cost_fn call.  Gating them off in
        # the cold phase lets the fixed budget be spent on local swaps that
        # actually move the search forward, which is a pure efficiency gain.
        hot = frac < 0.4

        move = rng.random()
        if hot and pp >= 2 and move < 0.08:
            # block swap: exchange the entire contents of two pipeline stages
            s1, s2 = rng.sample(range(pp), 2)
            pairs = [(s1 + r * pp, s2 + r * pp) for r in range(dp)]
        elif dp >= 2 and move < 0.28:
            # within-stage swap: reassign replicas inside a stage
            s = rng.randrange(pp)
            r1, r2 = rng.sample(range(dp), 2)
            pairs = [(s + r1 * pp, s + r2 * pp)]
        elif pp >= 2 and move < 0.48:
            # cross-stage swap at the same replica index
            r = rng.randrange(dp)
            s1, s2 = rng.sample(range(pp), 2)
            pairs = [(s1 + r * pp, s2 + r * pp)]
        elif pp >= 2 and dp >= 2 and move < 0.63:
            # swap the hubs (replica 0) of two stages
            s1, s2 = rng.sample(range(pp), 2)
            pairs = [(s1, s2)]
        elif pp >= 2 and dp >= 2 and move < 0.88:
            # swap between arbitrary (stage, replica) positions
            s1, r1 = rng.randrange(pp), rng.randrange(dp)
            s2, r2 = rng.randrange(pp), rng.randrange(dp)
            i = s1 + r1 * pp
            j = s2 + r2 * pp
            if i == j:
                j = (j + 1) % n
            pairs = [(i, j)]
        elif hot:
            i, j = rng.sample(range(n), 2)
            pairs = [(i, j)]
        else:
            # Cold phase: a local swap between two arbitrary (stage, replica)
            # positions, which is much more likely to be accepted than a full
            # permutation and therefore does not waste a cost_fn call.
            s1, r1 = rng.randrange(pp), rng.randrange(dp)
            s2, r2 = rng.randrange(pp), rng.randrange(dp)
            i = s1 + r1 * pp
            j = s2 + r2 * pp
            if i == j:
                j = (j + 1) % n
            pairs = [(i, j)]

        for i, j in pairs:
            cur_rm[i], cur_rm[j] = cur_rm[j], cur_rm[i]
        # Surrogate pre-screen: in the cold phase the Metropolis criterion
        # almost always rejects large uphill moves, so evaluating them with
        # cost_fn wastes budget.  Skip the call for moves that make the
        # surrogate much worse; the saved budget is spent on moves that
        # actually move the search forward.
        if not hot:
            s_new = surrogate_scalar(cur_rm)
            if s_new > cur_s * 1.5 + 1e-6 and rng.random() < 0.75:
                for i, j in reversed(pairs):
                    cur_rm[i], cur_rm[j] = cur_rm[j], cur_rm[i]
                continue
        c = cost(cur_rm)
        delta = c - cur_cost
        if delta < 0 or rng.random() < math.exp(-delta / T):
            cur_cost = c
            cur_s = surrogate_scalar(cur_rm)
            if c < best_cost:
                best_cost = c
                best_rm = cur_rm[:]
                stall = 0
            else:
                stall += 1
        else:
            for i, j in reversed(pairs):
                cur_rm[i], cur_rm[j] = cur_rm[j], cur_rm[i]
            stall += 1

    # --- Polish: surrogate-guided pairwise-swap local search ----------------
    # After SA, run first-improvement passes over pairs of (stage, replica)
    # positions.  For small n the pair space is small enough to sweep
    # exhaustively (shuffled).  For large n the pair space is far larger than
    # the remaining budget, so we rank pairs by the surrogate delta under the
    # swap and try the most promising ones first, plus a random sample to
    # escape the surrogate's blind spots.  This focuses the limited cost_fn
    # budget on swaps that are likely to reduce the true cost, instead of
    # wasting it on random pairs.  We stop after two consecutive non-improving
    # sweeps to avoid wasting the remaining budget.
    no_improve = 0
    while calls < budget and no_improve < 2:
        if n <= 16:
            pair_list = [(i, j) for i in range(n) for j in range(i + 1, n)]
            rng.shuffle(pair_list)
        else:
            base_s = surrogate_scalar(best_rm)
            pair_scores = []
            for i in range(n):
                for j in range(i + 1, n):
                    best_rm[i], best_rm[j] = best_rm[j], best_rm[i]
                    s = surrogate_scalar(best_rm)
                    best_rm[i], best_rm[j] = best_rm[j], best_rm[i]
                    pair_scores.append((s - base_s, i, j))
            pair_scores.sort()
            top_k = min(len(pair_scores), max(100, budget // 3))
            pair_list = [(i, j) for _, i, j in pair_scores[:top_k]]
            # Add a random sample for diversity (interleaved so a few
            # random probes are tried even if the surrogate ranking is off).
            all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
            rng.shuffle(all_pairs)
            random_pairs = all_pairs[:max(50, budget // 10)]
            merged = []
            ri = 0
            for k, p in enumerate(pair_list):
                merged.append(p)
                if k % 5 == 4 and ri < len(random_pairs):
                    merged.append(random_pairs[ri])
                    ri += 1
            while ri < len(random_pairs):
                merged.append(random_pairs[ri])
                ri += 1
            pair_list = merged
        improved = False
        for i, j in pair_list:
            if calls >= budget:
                break
            best_rm[i], best_rm[j] = best_rm[j], best_rm[i]
            c = cost(best_rm)
            if c < best_cost - 1e-12:
                best_cost = c
                improved = True
            else:
                best_rm[i], best_rm[j] = best_rm[j], best_rm[i]
        if improved:
            no_improve = 0
        else:
            no_improve += 1

    return best_rm
# EVOLVE-BLOCK-END
