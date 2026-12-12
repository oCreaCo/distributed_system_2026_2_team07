"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

A placement is a rank_map: rank_map[gpu] = rank, with stage = rank % pp and replica = rank // pp.
GPUs that share a stage form one data-parallel group (gradient sync every iteration); GPUs with the
same replica index form one pipeline (activations flow stage 0 -> 1 -> ... -> pp-1).

Seed algorithm: a structure-aware genetic algorithm that embeds GPUs into a dp x pp grid, guided by
a cheap network-only proxy of the calibrated step-time simulator, with a bottleneck-aware per-stage
DP-chain coordinate descent (exact Held-Karp for small dp, Or-opt/2-opt for large dp) plus a
Hungarian complement.
"""
import math
import random


# EVOLVE-BLOCK-START
def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    """Structure-aware GPU placement for pipeline + data parallelism.

    Embeds GPUs into a dp x pp grid (rows = data-parallel replicas, columns =
    pipeline stages) instead of searching over permutations blindly.  A cheap
    network-only proxy of the simulator guides many grid moves (cell / row /
    column swaps) so the calibrated cost_fn is spent only on promising
    candidates.  Seeds come from greedy grid construction that minimises hop
    latency along pipeline edges and DP-chain edges (including the wrap-around
    link D-1 -> 0 of the reduction chain), plus spectral (Fiedler) embedding
    seeds of the affinity graph for a globally structure-aware grid.  A
    grid-aware crossover keeps whole rows (pipelines) or whole columns (stage
    DP-groups) from one parent and fills the remainder from the other,
    preserving the structural blocks the proxy rewards.  A bottleneck-aware
    coordinate descent re-solves each stage's DP-reduction cycle -- the true
    objective is max link transfer time + sum of link delays, dominated by the
    slowest (min-bandwidth) link -- exactly with Held-Karp for small dp and
    with Or-opt + 2-opt + bottleneck repair for large dp, complemented by the
    Hungarian assignment on the combined pipeline/chain cost.  A complementary
    min-max (Bottleneck Assignment Problem) sweep re-solves each stage's
    GPU-to-slot assignment with a threshold binary search plus bipartite
    perfect matching, directly targeting the worst-replica bottleneck that the
    simulator's outer max takes.  The reserved tail of the budget is spent on a
    proxy-guided best-of-k true-cost hill climb.  The final intensification is
    Late Acceptance Hill Climbing (LAHC): a circular history of the last L
    accepted costs is maintained and a move is accepted whenever its true cost
    is no worse than the cost recorded L iterations ago (or the current cost),
    which escapes plateaus and shallow local minima without any temperature
    tuning while always tracking the best-ever placement separately.
    """
    n = pp * dp
    if n <= 1:
        return list(range(n))
    rng = random.Random(0x5EED)
    calls = 0
    _samples = []      # (feature_vector, true_cost) pairs collected from cost_fn
    _model = None      # (means, stds, w, ymean) of the fitted linear surrogate
    _last_fit = 0      # sample count at the last surrogate refit

    def cost(rm):
        nonlocal calls
        calls += 1
        c = cost_fn(rm)
        # Every true evaluation is a training sample for the online surrogate.
        _samples.append((_feat(rm_to_grid(rm)), c))
        # Refit more frequently (~every 10 new samples) now that the feature
        # set is richer and the dominant proxy feature already captures most
        # of the signal: the corrections converge quickly.
        if len(_samples) >= 15 and len(_samples) - _last_fit >= 10:
            _refit()
        return c

    def lw(i, j):
        b = bandwidth_gbps[i][j]
        t = 64.0 / b if b > 1e-9 else 1e6   # 8 MB transfer time (ms)
        return t + 2.0 * delay_ms[i][j]

    def proxy(grid):
        # network-only estimate of the iteration time (same units as cost_fn)
        pipe = 0.0
        for r in range(dp):
            row = grid[r]
            cmax = 0.0
            dsum = 0.0
            for s in range(pp):
                comp = 1.0 if 0 < s < pp - 1 else 1.3
                if s > 0:
                    comp += lw(row[s - 1], row[s])
                if s < pp - 1:
                    a, b = row[s], row[s + 1]
                    comp += lw(a, b)
                    dsum += delay_ms[a][b]
                if comp > cmax:
                    cmax = comp
            v = cmax + 14.0 * dsum
            if v > pipe:
                pipe = v
        dpt = 0.0
        if dp > 1:
            order = list(range(1, dp)) + [0] + list(range(1, dp))
            for s in range(pp):
                minb = float('inf')
                dsum = 0.0
                for k in range(len(order) - 1):
                    a = grid[order[k]][s]
                    b = grid[order[k + 1]][s]
                    bw = bandwidth_gbps[a][b]
                    if bw < minb:
                        minb = bw
                    dsum += delay_ms[a][b]
                t = (2048.0 / minb if minb > 1e-9 else 1e6) + dsum
                if t > dpt:
                    dpt = t
        return pipe + dpt

    # ---- online-calibrated linear surrogate -------------------------------
    # Every cost_fn call yields a (placement, true cost) pair.  From the
    # network matrices alone we build a short feature vector that mirrors the
    # simulator's structure: the pipeline bottleneck (slowest stage cycle), the
    # pipeline fill (slowest replica's hop-delay sum), the DP-chain bottleneck
    # (gradient bytes / slowest chain bandwidth) and the DP chain delay sum.
    # A ridge-regularised least-squares fit cost ~= F . w + b is refit every
    # ~15 calls; the fitted model then screens moves, ranks seeds and picks
    # candidates in place of the hand-tuned proxy, automatically correcting its
    # systematic errors (fill factor, window-limited transfer, asymmetric
    # links, pipeline-vs-DP balance) per topology.
    def _feat(grid):
        """Network-only feature vector of a dp x pp placement grid.

        Augmented feature set (breakthrough): the true simulator cost is
        max_r(cmax_r + 14*dsum_r) + max_s(dp_s), so the coupled max structure
        cannot be reconstructed from separate maxes.  We therefore make the
        hand-tuned proxy value the dominant feature and add the components
        that the four separate maxes lose.

        [0] proxy: the hand-tuned network-only estimate (max-replica period +
            max-stage DP chain cost) -- the dominant feature, since the true
            cost is essentially this quantity plus small corrections.
        [1] pipeline bottleneck: max over replicas of the slowest stage cycle.
        [2] pipeline fill: max over replicas of the sum of hop delays.
        [3] DP-chain bottleneck: max over stages of gradient_bytes / min chain
            bandwidth (2048 Mb of gradients, window-limited transfer).
        [4] DP-chain delay: max over stages of the reduction-chain delay sum.
        [5] second-worst replica period: captures the max structure that a
            single max feature loses when the bottleneck replica is tied.
        [6] worst per-stage DP chain cost (transfer + delay of the slowest
            stage's gradient reduction).
        [7] interaction pipe_fill * dp_delay: prices the joint pipeline-fill /
            reduction-delay effect the simulator adds.
        [8] interaction proxy * dp_bottleneck: prices how the DP bottleneck
            scales the whole step cost.
        """
        replica_costs = []
        pipe_cycle = 0.0
        pipe_fill = 0.0
        for r in range(dp):
            row = grid[r]
            cmax = 0.0
            dsum = 0.0
            for s in range(pp):
                comp = 1.0 if 0 < s < pp - 1 else 1.3
                if s > 0:
                    comp += lw(row[s - 1], row[s])
                if s < pp - 1:
                    a, b = row[s], row[s + 1]
                    comp += lw(a, b)
                    dsum += delay_ms[a][b]
                if comp > cmax:
                    cmax = comp
            replica_costs.append(cmax + 14.0 * dsum)
            if cmax > pipe_cycle:
                pipe_cycle = cmax
            if dsum > pipe_fill:
                pipe_fill = dsum
        replica_costs.sort(reverse=True)
        worst_rep = replica_costs[0] if replica_costs else 0.0
        second_rep = replica_costs[1] if len(replica_costs) > 1 else worst_rep
        dp_bw = 0.0
        dp_delay = 0.0
        worst_stage = 0.0
        if dp > 1:
            order = list(range(1, dp)) + [0] + list(range(1, dp))
            for s in range(pp):
                minb = float('inf')
                dsum = 0.0
                for k in range(len(order) - 1):
                    a = grid[order[k]][s]
                    b = grid[order[k + 1]][s]
                    bw = bandwidth_gbps[a][b]
                    if bw < minb:
                        minb = bw
                    dsum += delay_ms[a][b]
                t = (2048.0 / minb if minb > 1e-9 else 1e6)
                if t > dp_bw:
                    dp_bw = t
                if dsum > dp_delay:
                    dp_delay = dsum
                sc = t + dsum
                if sc > worst_stage:
                    worst_stage = sc
        p = worst_rep + worst_stage
        return [p, pipe_cycle, pipe_fill, dp_bw, dp_delay,
                second_rep, worst_stage,
                pipe_fill * dp_delay, p * dp_bw]

    def _solve(A, bvec):
        """Gaussian elimination with partial pivoting for the small (k x k,
        k <= 4) ridge normal equations; returns None if the system is
        numerically singular so the caller can keep the previous model."""
        m = len(A)
        M = [A[i][:] + [bvec[i]] for i in range(m)]
        for col in range(m):
            piv = col
            for r in range(col + 1, m):
                if abs(M[r][col]) > abs(M[piv][col]):
                    piv = r
            if piv != col:
                M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            if abs(pv) < 1e-12:
                return None
            for r in range(col + 1, m):
                f = M[r][col] / pv
                if f == 0.0:
                    continue
                Mr = M[r]
                Mc = M[col]
                for c in range(col, m + 1):
                    Mr[c] -= f * Mc[c]
        x = [0.0] * m
        for i in range(m - 1, -1, -1):
            s = M[i][m]
            for j in range(i + 1, m):
                s -= M[i][j] * x[j]
            x[i] = s / M[i][i]
        return x

    def _refit():
        """Refit cost ~= F . w + b by ridge-regularised least squares.

        The feature vector now has 9 entries whose first (the hand-tuned proxy)
        is dominant; the remaining entries are max-structure components and
        interaction terms that correct the proxy's systematic bias.  Features
        are standardised to unit variance (degenerate/constant columns get
        std 1) and the target is centred, so the normal equations are well
        conditioned even with the extra columns.  A ridge term lam = 0.1 * m
        guards against overfitting when only a handful of cost_fn evaluations
        are available.  The solution is obtained with the pure-Python Gaussian
        elimination below (the standard-library stand-in for
        numpy.linalg.lstsq on the ridge normal equations).
        """
        nonlocal _model, _last_fit
        m = len(_samples)
        if m < 15:
            return
        k = len(_samples[0][0])
        means = [0.0] * k
        for f, _y in _samples:
            for i in range(k):
                means[i] += f[i]
        for i in range(k):
            means[i] /= m
        stds = [0.0] * k
        for f, _y in _samples:
            for i in range(k):
                d = f[i] - means[i]
                stds[i] += d * d
        for i in range(k):
            stds[i] = math.sqrt(stds[i] / m)
            if stds[i] < 1e-12:
                stds[i] = 1.0
        ymean = 0.0
        for _f, y in _samples:
            ymean += y
        ymean /= m
        A = [[0.0] * k for _ in range(k)]
        bvec = [0.0] * k
        for f, y in _samples:
            z = [(f[i] - means[i]) / stds[i] for i in range(k)]
            ry = y - ymean
            for i in range(k):
                bvec[i] += z[i] * ry
                Ai = A[i]
                for j in range(k):
                    Ai[j] += z[i] * z[j]
        lam = 0.1 * m
        for i in range(k):
            A[i][i] += lam
        w = _solve(A, bvec)
        if w is None:
            return
        _model = (means, stds, w, ymean)
        _last_fit = m

    def surrogate(grid):
        """Screening score of a placement: the fitted online linear model when
        it exists, otherwise the hand-tuned network proxy."""
        if _model is None:
            return proxy(grid)
        means, stds, w, ymean = _model
        f = _feat(grid)
        s = ymean
        for i in range(len(w)):
            s += w[i] * (f[i] - means[i]) / stds[i]
        return s

    def grid_to_rm(grid):
        rm = [0] * n
        for r in range(dp):
            for s in range(pp):
                rm[grid[r][s]] = r * pp + s
        return rm

    def rm_to_grid(rm):
        grid = [[-1] * pp for _ in range(dp)]
        for g in range(n):
            rank = rm[g]
            grid[rank // pp][rank % pp] = g
        return grid

    def greedy_grid(order, jitter):
        placed = [False] * n
        grid = [[-1] * pp for _ in range(dp)]
        if order == 'row':
            cells = [(r, s) for r in range(dp) for s in range(pp)]
        else:
            cells = [(r, s) for s in range(pp) for r in range(dp)]
        for (r, s) in cells:
            best, bestc = -1, float('inf')
            for g in range(n):
                if placed[g]:
                    continue
                c = 0.0
                if s > 0 and grid[r][s - 1] >= 0:
                    c += lw(grid[r][s - 1], g)
                if r > 0 and grid[r - 1][s] >= 0:
                    c += lw(grid[r - 1][s], g)
                # The DP reduction chain is a cycle (replica dp-1 feeds back
                # into replica 0), so the wrap-around link is a real hop that
                # the greedy construction must pay for as well.
                if r == dp - 1 and dp > 1 and grid[0][s] >= 0:
                    c += lw(g, grid[0][s])
                if jitter:
                    c += rng.random() * 1e-3
                if c < bestc:
                    bestc, best = c, g
            grid[r][s] = best
            placed[best] = True
        return grid_to_rm(grid)

    def swap_cells(grid, rm, r1, s1, r2, s2):
        g1, g2 = grid[r1][s1], grid[r2][s2]
        grid[r1][s1], grid[r2][s2] = g2, g1
        rm[g1], rm[g2] = r2 * pp + s2, r1 * pp + s1

    def swap_rows(grid, rm, r1, r2):
        for s in range(pp):
            g1, g2 = grid[r1][s], grid[r2][s]
            grid[r1][s], grid[r2][s] = g2, g1
            rm[g1], rm[g2] = r2 * pp + s, r1 * pp + s

    def swap_cols(grid, rm, s1, s2):
        for r in range(dp):
            g1, g2 = grid[r][s1], grid[r][s2]
            grid[r][s1], grid[r][s2] = g2, g1
            rm[g1], rm[g2] = r * pp + s2, r * pp + s1

    def local_search(rm, c, max_tries):
        """Proxy-guided hill climb on the dp x pp grid.

        Moves are pre-screened with the online-calibrated surrogate (cell /
        row / column swaps) so the expensive cost_fn is spent only on promising
        candidates, but a move is kept only if the TRUE cost strictly improves:
        the incumbent can therefore never get worse than the seed it started
        from, no matter how inaccurate the surrogate is.
        """
        grid = rm_to_grid(rm)
        pc = surrogate(grid)
        for _ in range(max_tries):
            if calls >= budget:
                break
            u = rng.random()
            if u < 0.55:
                r1, s1 = rng.randrange(dp), rng.randrange(pp)
                r2, s2 = rng.randrange(dp), rng.randrange(pp)
                if r1 == r2 and s1 == s2:
                    continue
                swap_cells(grid, rm, r1, s1, r2, s2)
                p2 = surrogate(grid)
                if p2 < pc or rng.random() < 0.25:
                    c2 = cost(rm)
                    if c2 < c:
                        c = c2
                        pc = p2
                    else:
                        swap_cells(grid, rm, r1, s1, r2, s2)
                else:
                    swap_cells(grid, rm, r1, s1, r2, s2)
            elif u < 0.8 and dp > 1:
                r1, r2 = rng.randrange(dp), rng.randrange(dp)
                if r1 == r2:
                    continue
                swap_rows(grid, rm, r1, r2)
                p2 = surrogate(grid)
                if p2 < pc or rng.random() < 0.25:
                    c2 = cost(rm)
                    if c2 < c:
                        c = c2
                        pc = p2
                    else:
                        swap_rows(grid, rm, r1, r2)
                else:
                    swap_rows(grid, rm, r1, r2)
            elif pp > 1:
                s1, s2 = rng.randrange(pp), rng.randrange(pp)
                if s1 == s2:
                    continue
                swap_cols(grid, rm, s1, s2)
                p2 = surrogate(grid)
                if p2 < pc or rng.random() < 0.25:
                    c2 = cost(rm)
                    if c2 < c:
                        c = c2
                        pc = p2
                    else:
                        swap_cols(grid, rm, s1, s2)
                else:
                    swap_cols(grid, rm, s1, s2)
        return rm, c

    def grid_crossover(ma, mb):
        # keep whole rows (pipelines) or whole columns (stage DP-groups) from
        # parent A, fill the remainder from parent B, preserving the structural
        # blocks that the proxy rewards.
        ga = rm_to_grid(ma)
        gb = rm_to_grid(mb)
        if dp >= 2 and pp >= 2 and rng.random() < 0.5:
            k = rng.randint(1, pp - 1)
            cols_a = set(rng.sample(range(pp), k))
            child = [[None] * pp for _ in range(dp)]
            used = set()
            for s in cols_a:
                for r in range(dp):
                    child[r][s] = ga[r][s]
                    used.add(ga[r][s])
            unused = [gb[r][s] for s in range(pp) for r in range(dp)
                      if gb[r][s] not in used]
            k2 = 0
            for s in range(pp):
                if s in cols_a:
                    continue
                for r in range(dp):
                    child[r][s] = unused[k2]
                    k2 += 1
            return grid_to_rm(child)
        if dp >= 2:
            k = rng.randint(1, dp - 1)
            rows_a = set(rng.sample(range(dp), k))
            child = [[None] * pp for _ in range(dp)]
            used = set()
            for r in rows_a:
                child[r] = ga[r][:]
                used.update(ga[r])
            unused = [g for r in range(dp) for g in gb[r] if g not in used]
            k2 = 0
            for r in range(dp):
                if r in rows_a:
                    continue
                for s in range(pp):
                    child[r][s] = unused[k2]
                    k2 += 1
            return grid_to_rm(child)
        # single row: order crossover on the pipeline
        a, b = ga[0], gb[0]
        if pp >= 2:
            i, j = sorted(rng.sample(range(pp), 2))
        else:
            i, j = 0, pp
        child_row = [None] * pp
        child_row[i:j] = a[i:j]
        seg = set(a[i:j])
        rest = [x for x in b if x not in seg]
        k = 0
        for idx in list(range(0, i)) + list(range(j, pp)):
            child_row[idx] = rest[k]
            k += 1
        return grid_to_rm([child_row])

    def _hungarian(cost):
        """Exact minimum-cost square assignment (Kuhn-Munkres shortest
        augmenting path, O(m^3)) in pure Python.

        This is the pure-standard-library stand-in for
        scipy.optimize.linear_sum_assignment.  Returns ``assign`` with
        ``assign[i] == column assigned to row i``.  It is the exact
        sub-problem solver for the per-stage coordinate descent: given a
        stage s, the dp GPUs currently in that stage must be permuted among
        the dp replica slots, and the best permutation is the minimum-cost
        assignment of GPUs to slots under the proxy cost matrix.
        """
        m = len(cost)
        if m == 0:
            return []
        if m == 1:
            return [0]
        INF = float('inf')
        u = [0.0] * (m + 1)
        v = [0.0] * (m + 1)
        p = [0] * (m + 1)        # p[j] = row assigned to column j (1-indexed)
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
                j1 = -1
                row = cost[i0 - 1]
                for j in range(1, m + 1):
                    if not used[j]:
                        cur = row[j - 1] - u[i0] - v[j]
                        if cur < minv[j]:
                            minv[j] = cur
                            way[j] = j0
                        if minv[j] < delta:
                            delta = minv[j]
                            j1 = j
                if j1 < 0:
                    break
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
        assign = [-1] * m
        for j in range(1, m + 1):
            assign[p[j] - 1] = j - 1
        return assign

    def _kuhn_match(adj, m):
        """Maximum-cardinality bipartite matching (Kuhn augmenting paths).

        Pure-standard-library stand-in for scipy.sparse.csgraph.maximum_
        bipartite_matching.  ``adj[i]`` lists the columns row i may match.
        Returns ``assign`` with ``assign[i]`` = column matched to row i, or
        None when no perfect matching (every row matched) exists.
        """
        match_col = [-1] * m   # match_col[j] = row currently matched to col j

        def try_augment(i, seen):
            for j in adj[i]:
                if seen[j]:
                    continue
                seen[j] = True
                if match_col[j] == -1 or try_augment(match_col[j], seen):
                    match_col[j] = i
                    return True
            return False

        for i in range(m):
            seen = [False] * m
            if not try_augment(i, seen):
                return None
        assign = [-1] * m
        for j in range(m):
            assign[match_col[j]] = j
        return assign

    def _bottleneck_assign(cost):
        """Exact Bottleneck Assignment Problem (minimise the maximum cell).

        The simulator's iteration time is a MAX over replicas, so the relevant
        per-stage objective is the largest incident cost, not the sum that the
        Hungarian method minimises.  This solves
            min over permutations pi  max_i cost[i][pi(i)]
        exactly by binary-searching a threshold T over the sorted candidate
        costs and testing feasibility with a bipartite perfect matching on the
        0/1 thresholded matrix (Kuhn augmenting paths).  Returns ``assign``
        with ``assign[i]`` = column assigned to row i.
        """
        m = len(cost)
        if m == 0:
            return []
        if m == 1:
            return [0]
        vals = sorted(set(c for row in cost for c in row))
        lo = 0
        hi = len(vals) - 1
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            T = vals[mid]
            adj = []
            ok = True
            for i in range(m):
                row = [j for j in range(m) if cost[i][j] <= T]
                if not row:
                    ok = False
                    break
                adj.append(row)
            if not ok:
                lo = mid + 1
                continue
            assign = _kuhn_match(adj, m)
            if assign is not None:
                best = assign
                hi = mid - 1
            else:
                lo = mid + 1
        if best is None:
            return list(range(m))
        return best

    def _dp_link(a, b):
        """Cost of one DP-reduction-chain link a -> b (a 2048 Mb gradient
        transfer plus the link delay)."""
        bw = bandwidth_gbps[a][b]
        t = 2048.0 / bw if bw > 1e-9 else 1e6
        return t + delay_ms[a][b]

    # ---- bottleneck-aware DP-chain ordering -------------------------------
    # The DP gradient reduction of a stage visits the replica slots in the
    # fixed cycle order 0 -> 1 -> ... -> dp-1 -> 0, so its cost is
    #     grad_bytes / (min link bandwidth along the cycle) + sum(link delays)
    # which is dominated by the single slowest (min-bandwidth) link.  The
    # Hungarian assignment linearises the two incident links of the *current*
    # neighbours, which does not enforce the true adjacent-pair path structure.
    # Instead we solve the ordering directly: exact Held-Karp DP over
    # (subset of placed GPUs, last placed GPU) for small dp, and Or-opt + 2-opt
    # (with a targeted bottleneck-repair move) for large dp.
    HK_MAX = 11   # 2^11 * 11^2 ~ 250k states, cheap in pure Python

    def _chain_link_td(a, b):
        """(transfer_ms, delay_ms) of a directed DP-reduction-chain link a->b."""
        bw = bandwidth_gbps[a][b]
        t = 2048.0 / bw if bw > 1e-9 else 1e6
        return t, delay_ms[a][b]

    def _cycle_cost(order):
        """(bottleneck transfer, delay sum) of the DP cycle over `order`."""
        m = len(order)
        if m <= 1:
            return 0.0, 0.0
        maxt = 0.0
        dsum = 0.0
        for k in range(m):
            t, d = _chain_link_td(order[k], order[(k + 1) % m])
            if t > maxt:
                maxt = t
            dsum += d
        return maxt, dsum

    def _held_karp_order(gpus):
        """Bottleneck-aware shortest Hamiltonian cycle over `gpus`.

        Two-phase Held-Karp dynamic programming over (subset, last placed GPU):
          * phase 1 minimises the maximum link transfer time (the bottleneck),
            giving B*;
          * phase 2 restricts links to t <= B* and minimises the summed link
            delays, so the returned cycle is optimal for the true
            (bottleneck + sum-of-delays) chain objective whenever the optimum
            attains B*.
        Returns the cycle order (list of GPU ids) or None when m > HK_MAX.
        """
        m = len(gpus)
        if m <= 2:
            return list(gpus)
        if m > HK_MAX:
            return None
        t = [[0.0] * m for _ in range(m)]
        d = [[0.0] * m for _ in range(m)]
        for i in range(m):
            gi = gpus[i]
            for j in range(m):
                if i != j:
                    t[i][j], d[i][j] = _chain_link_td(gi, gpus[j])
        full = (1 << m) - 1
        INF = float('inf')
        # phase 1: bottleneck (min over cycles of the max link transfer time)
        bdp = [[INF] * m for _ in range(1 << m)]
        bdp[1][0] = 0.0
        for mask in range(1, 1 << m):
            row = bdp[mask]
            for last in range(m):
                cur = row[last]
                if cur == INF:
                    continue
                tl = t[last]
                for nxt in range(m):
                    bit = 1 << nxt
                    if mask & bit:
                        continue
                    e = tl[nxt]
                    val = cur if cur > e else e
                    nm = mask | bit
                    if val < bdp[nm][nxt]:
                        bdp[nm][nxt] = val
        B = INF
        for last in range(1, m):
            v = bdp[full][last]
            if v == INF:
                continue
            e = t[last][0]
            if e > v:
                v = e
            if v < B:
                B = v
        if B == INF:
            return None
        # phase 2: min summed delay among cycles whose bottleneck is <= B
        eps = 1e-9
        ddp = [[INF] * m for _ in range(1 << m)]
        par = [[-1] * m for _ in range(1 << m)]
        ddp[1][0] = 0.0
        for mask in range(1, 1 << m):
            row = ddp[mask]
            for last in range(m):
                cur = row[last]
                if cur == INF:
                    continue
                tl = t[last]
                dl = d[last]
                for nxt in range(m):
                    bit = 1 << nxt
                    if mask & bit:
                        continue
                    if tl[nxt] > B + eps:
                        continue
                    val = cur + dl[nxt]
                    nm = mask | bit
                    if val < ddp[nm][nxt]:
                        ddp[nm][nxt] = val
                        par[nm][nxt] = last
        best = INF
        best_last = -1
        for last in range(1, m):
            cur = ddp[full][last]
            if cur == INF or t[last][0] > B + eps:
                continue
            val = cur + d[last][0]
            if val < best:
                best = val
                best_last = last
        if best_last < 0:
            return None
        order = []
        mask = full
        last = best_last
        while last != -1:
            order.append(gpus[last])
            pl = par[mask][last]
            mask ^= (1 << last)
            last = pl
        order.reverse()
        return order

    def _or_opt_order(order):
        """Or-opt + 2-opt improvement of a DP-chain cycle (large dp).

        Minimises the true chain objective (max link transfer time + sum of
        link delays).  2-opt segment reversals and Or-opt relocations of 1..2
        consecutive GPUs explore the cycle neighbourhood; a targeted
        bottleneck-repair move swaps the GPU at the slowest link with every
        other GPU to try to raise the minimum-bandwidth edge.
        """
        m = len(order)
        if m <= 3:
            return order[:]
        best = order[:]

        def ccost(cyc):
            bt = _cycle_cost(cyc)
            return bt[0] + bt[1]

        bcost = ccost(best)
        improved = True
        passes = 0
        while improved and passes < 6:
            improved = False
            passes += 1
            # 2-opt segment reversals
            for i in range(m - 1):
                for j in range(i + 1, m):
                    cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                    cc = ccost(cand)
                    if cc < bcost - 1e-12:
                        best = cand
                        bcost = cc
                        improved = True
            # Or-opt relocations of 1..2 consecutive GPUs
            for seg_len in (1, 2):
                if seg_len >= m:
                    continue
                for i in range(m - seg_len + 1):
                    seg = best[i:i + seg_len]
                    rest = best[:i] + best[i + seg_len:]
                    for pos in range(len(rest) + 1):
                        if pos == i:
                            continue
                        cand = rest[:pos] + seg + rest[pos:]
                        cc = ccost(cand)
                        if cc < bcost - 1e-12:
                            best = cand
                            bcost = cc
                            improved = True
                            break
            # bottleneck repair: try to break the slowest link
            maxt = 0.0
            bidx = -1
            for k in range(m):
                t, _d = _chain_link_td(best[k], best[(k + 1) % m])
                if t > maxt:
                    maxt = t
                    bidx = k
            if bidx >= 0:
                j2 = (bidx + 1) % m
                for k in range(m):
                    if k == bidx or k == j2:
                        continue
                    cand = best[:]
                    cand[j2], cand[k] = cand[k], cand[j2]
                    cc = ccost(cand)
                    if cc < bcost - 1e-12:
                        best = cand
                        bcost = cc
                        improved = True
                        break
        return best

    def _best_rotation_slots(order, s, grid):
        """Choose the rotation of the DP cycle `order` minimising the proxy.

        The chain cost is rotation-invariant, so the choice of which cycle
        element sits in slot 0 only affects the pipeline hops of stage s; the
        proxy (which prices those hops) therefore selects the best rotation.
        """
        m = len(order)
        if m <= 1:
            return order[:]
        best = None
        bestv = float('inf')
        for shift in range(m):
            rot = order[shift:] + order[:shift]
            ng = [rw[:] for rw in grid]
            for r in range(m):
                ng[r][s] = rot[r]
            v = proxy(ng)
            if v < bestv:
                bestv = v
                best = rot
        return best

    def _stage_cost_matrix(grid, s):
        """Build the dp x dp assignment cost matrix for stage s.

        Rows are the GPUs currently placed in stage s, columns are the replica
        slots 0..dp-1.  ``C[gi][r]`` is the summed proxy cost of putting GPU
        ``stage_gpus[gi]`` into cell ``(r, s)``:
          * the two adjacent pipeline hops (transfer + 2*delay) plus the 14x
            pipeline-fill delay term,
          * the two incident DP-reduction-chain links (r-1 -> r and r -> r+1)
            of the gradient cycle (the reduction chain is a directed cycle
            0 -> 1 -> ... -> dp-1 -> 0).
        The simulator objective is a max over replicas, so this summed cost is
        only a guide; the caller verifies each accepted sweep with cost_fn.
        """
        stage_gpus = [grid[r][s] for r in range(dp)]
        C = [[0.0] * dp for _ in range(dp)]
        for gi in range(dp):
            g = stage_gpus[gi]
            for r in range(dp):
                c = 0.0
                if s > 0:
                    a = grid[r][s - 1]
                    c += lw(a, g) + 14.0 * delay_ms[a][g]
                if s < pp - 1:
                    b = grid[r][s + 1]
                    c += lw(g, b) + 14.0 * delay_ms[g][b]
                if dp > 1:
                    a = grid[(r - 1) % dp][s]
                    b = grid[(r + 1) % dp][s]
                    c += _dp_link(a, g) + _dp_link(g, b)
                C[gi][r] = c
        return C, stage_gpus

    def _stage_bottleneck_matrix(grid, s):
        """Per-cell MAX incident cost for stage s (Bottleneck Assignment).

        Same incident components as ``_stage_cost_matrix`` but combined with
        ``max`` instead of ``sum``: the two adjacent pipeline hops (transfer +
        2*delay + 14x fill) and the two incident DP-reduction-chain links.
        Minimising the maximum such cell is the Bottleneck Assignment Problem,
        which directly targets the worst-replica bottleneck that the
        simulator's outer max takes.
        """
        stage_gpus = [grid[r][s] for r in range(dp)]
        C = [[0.0] * dp for _ in range(dp)]
        for gi in range(dp):
            g = stage_gpus[gi]
            for r in range(dp):
                c = 0.0
                if s > 0:
                    a = grid[r][s - 1]
                    v = lw(a, g) + 14.0 * delay_ms[a][g]
                    if v > c:
                        c = v
                if s < pp - 1:
                    b = grid[r][s + 1]
                    v = lw(g, b) + 14.0 * delay_ms[g][b]
                    if v > c:
                        c = v
                if dp > 1:
                    a = grid[(r - 1) % dp][s]
                    b = grid[(r + 1) % dp][s]
                    v = _dp_link(a, g)
                    if v > c:
                        c = v
                    v = _dp_link(g, b)
                    if v > c:
                        c = v
                C[gi][r] = c
        return C, stage_gpus

    def _global_cost_matrix(grid):
        """Full N x N assignment cost matrix for the global Hungarian sweep.

        Rows are GPUs, columns are grid cells (column index = r*pp + s).  The
        entry for GPU g and cell (r, s) is the summed proxy cost of placing g
        there given the CURRENT stage neighbours grid[r][s-1], grid[r][s+1] and
        the CURRENT DP-chain neighbours grid[r-1][s], grid[r+1][s]:
          * the two adjacent pipeline hops (transfer + 2*delay) plus the 14x
            pipeline-fill delay term,
          * the two incident DP-reduction-chain links of the gradient cycle.
        Unlike the per-stage Hungarian this lets a GPU move between stages in
        one coordinated step; the caller verifies the result with cost_fn.
        """
        C = [[0.0] * n for _ in range(n)]
        for g in range(n):
            Cg = C[g]
            for r in range(dp):
                base = r * pp
                for s in range(pp):
                    c = 0.0
                    if s > 0:
                        a = grid[r][s - 1]
                        c += lw(a, g) + 14.0 * delay_ms[a][g]
                    if s < pp - 1:
                        b = grid[r][s + 1]
                        c += lw(g, b) + 14.0 * delay_ms[g][b]
                    if dp > 1:
                        a = grid[(r - 1) % dp][s]
                        b = grid[(r + 1) % dp][s]
                        c += _dp_link(a, g) + _dp_link(g, b)
                    Cg[base + s] = c
        return C

    def _rcost(row):
        """Proxy pipeline cost of one replica row: max stage cycle + 14x fill.

        Mirrors the simulator's per-replica period (a stage's compute plus the
        incoming and outgoing hop latency) plus the 14x pipeline-fill delay
        term.  The row coordinate descent reorders a whole pipeline with 2-opt
        segment reversals to shrink the bottleneck replica, which alone decides
        the iteration time.
        """
        cmax = 0.0
        dsum = 0.0
        for s in range(pp):
            comp = 1.0 if 0 < s < pp - 1 else 1.3
            if s > 0:
                comp += lw(row[s - 1], row[s])
            if s < pp - 1:
                a, b = row[s], row[s + 1]
                comp += lw(a, b)
                dsum += delay_ms[a][b]
            if comp > cmax:
                cmax = comp
        return cmax + 14.0 * dsum

    def _jacobi_eigh(A, m, max_sweeps=12):
        """Cyclic Jacobi eigenvalue decomposition of a small symmetric matrix.

        Returns (eigenvalues, eigenvectors-as-columns).  Pure standard library;
        O(m^3) per sweep and converges in a handful of sweeps for the dense
        normalised Laplacian, so it is cheap for N <= 64.
        """
        a = [row[:] for row in A]
        v = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
        for _ in range(max_sweeps):
            off = 0.0
            for p in range(m):
                ap = a[p]
                for q in range(p + 1, m):
                    off += ap[q] * ap[q]
            if off < 1e-18:
                break
            for p in range(m):
                for q in range(p + 1, m):
                    apq = a[p][q]
                    if apq == 0.0:
                        continue
                    theta = (a[q][q] - a[p][p]) / (2.0 * apq)
                    if theta >= 0.0:
                        t = 1.0 / (theta + math.sqrt(theta * theta + 1.0))
                    else:
                        t = -1.0 / (-theta + math.sqrt(theta * theta + 1.0))
                    c = 1.0 / math.sqrt(t * t + 1.0)
                    s = t * c
                    app = a[p][p]
                    aqq = a[q][q]
                    a[p][p] = app - t * apq
                    a[q][q] = aqq + t * apq
                    a[p][q] = 0.0
                    a[q][p] = 0.0
                    for k in range(m):
                        if k == p or k == q:
                            continue
                        akp = a[k][p]
                        akq = a[k][q]
                        nkp = c * akp - s * akq
                        nkq = s * akp + c * akq
                        a[k][p] = nkp
                        a[p][k] = nkp
                        a[k][q] = nkq
                        a[q][k] = nkq
                    for k in range(m):
                        vkp = v[k][p]
                        vkq = v[k][q]
                        v[k][p] = c * vkp - s * vkq
                        v[k][q] = s * vkp + c * vkq
        return [a[i][i] for i in range(m)], v

    def spectral_seeds():
        """Spectral (Fiedler) embedding of the network affinity graph.

        Builds a symmetric affinity W from the delay/bandwidth matrices, forms
        the normalised Laplacian L = I - D^-1/2 W D^-1/2 and extracts its two
        smallest nontrivial eigenvectors with the pure-Python Jacobi solver.
        The two coordinates give a 2D spectral layout in which Euclidean
        distance approximates network affinity.  After normalising both
        coordinates to unit variance, the layout is rotated by several angles
        (axis-aligned orientations plus a 45-degree blend when the grid is not
        square) so the row/column assignment can adapt to the dp vs pp aspect
        ratio.  For each rotation, GPUs are sorted by the first coordinate and
        cut into dp contiguous blocks of pp (rows = pipelines); each block is
        sorted by the second coordinate (columns = stages).  Both a serpentine
        (boustrophedon) and a straight fill are emitted so the GA can pick
        whichever the calibrated simulator prefers.  Falls back to a 1D sort
        when pp == 1 or dp == 1 and is skipped for N <= 4.
        """
        if n <= 4:
            return []
        pos = []
        for i in range(n):
            di = delay_ms[i]
            for j in range(n):
                if i != j and di[j] > 0.0:
                    pos.append(di[j])
        if pos:
            pos.sort()
            sigma = pos[len(pos) // 2]
        else:
            sigma = 1.0
        if sigma <= 1e-12:
            sigma = 1.0
        bw_max = 0.0
        for i in range(n):
            bi = bandwidth_gbps[i]
            for j in range(n):
                if i != j and bi[j] > bw_max:
                    bw_max = bi[j]
        if bw_max <= 1e-12:
            bw_max = 1.0
        W = [[0.0] * n for _ in range(n)]
        for i in range(n):
            Wi = W[i]
            for j in range(i + 1, n):
                d = 0.5 * (delay_ms[i][j] + delay_ms[j][i])
                b = 0.5 * (bandwidth_gbps[i][j] + bandwidth_gbps[j][i])
                w = math.exp(-d / sigma) + b / bw_max + 1e-9
                Wi[j] = w
                W[j][i] = w
        deg = [0.0] * n
        for i in range(n):
            deg[i] = sum(W[i])
        L = [[0.0] * n for _ in range(n)]
        for i in range(n):
            L[i][i] = 1.0
        for i in range(n):
            Li = L[i]
            for j in range(i + 1, n):
                if deg[i] > 1e-12 and deg[j] > 1e-12:
                    val = -W[i][j] / math.sqrt(deg[i] * deg[j])
                    Li[j] = val
                    L[j][i] = val
        evals, evecs = _jacobi_eigh(L, n)
        order = sorted(range(n), key=lambda k: evals[k])
        # order[0] is the trivial constant eigenvector; a (numerically)
        # disconnected affinity graph would make order[1] ~ 0 as well.
        if evals[order[1]] < 1e-12:
            return []
        v1 = [evecs[i][order[1]] for i in range(n)]
        v2 = [evecs[i][order[2]] for i in range(n)]
        # Eigenvector signs are arbitrary: fix each so its mean is positive.
        if sum(v1) < 0.0:
            v1 = [-x for x in v1]
        if sum(v2) < 0.0:
            v2 = [-x for x in v2]
        if pp == 1 or dp == 1:
            idx = sorted(range(n), key=lambda i: v1[i])
            grid = [[-1] * pp for _ in range(dp)]
            if pp == 1:
                for r in range(dp):
                    grid[r][0] = idx[r]
            else:
                for s in range(pp):
                    grid[0][s] = idx[s]
            return [grid_to_rm(grid)]
        # Normalise the two spectral coordinates to unit variance so rotations
        # mix them on equal footing (eigenvector scale is arbitrary).  Rotating
        # the 2D spectral layout by different angles yields different row /
        # column assignments; the grid aspect ratio (dp vs pp) decides how much
        # shear is useful, so we try the axis-aligned orientations plus a
        # 45-degree blend whenever the grid is not square.  The Fiedler
        # direction is therefore not hard-wired to the replica axis: both
        # orientations are explored and the calibrated simulator chooses.
        def _unit(vec):
            m = sum(vec) / n
            var = sum((x - m) * (x - m) for x in vec) / n
            s = math.sqrt(var) if var > 1e-18 else 1.0
            return [(x - m) / s for x in vec]

        nv1 = _unit(v1)
        nv2 = _unit(v2)
        angles = [0.0, math.pi / 2.0]
        if dp != pp:
            angles.append(math.pi / 4.0)
        out = []
        for theta in angles:
            ct = math.cos(theta)
            st = math.sin(theta)
            u1 = [ct * a + st * b for a, b in zip(nv1, nv2)]
            u2 = [-st * a + ct * b for a, b in zip(nv1, nv2)]
            by_u1 = sorted(range(n), key=lambda i: u1[i])
            for serp in (True, False):
                grid = [[-1] * pp for _ in range(dp)]
                for r in range(dp):
                    block = by_u1[r * pp:(r + 1) * pp]
                    block.sort(key=lambda i: u2[i])
                    if serp and (r % 2 == 1):
                        block.reverse()
                    for s in range(pp):
                        grid[r][s] = block[s]
                out.append(grid_to_rm(grid))
        return out

    def _upgma_cluster(d, n, k):
        """Agglomerative average-linkage (UPGMA) hierarchical clustering.

        Pure standard-library stand-in for scipy.cluster.hierarchy.linkage
        with method='average'.  Repeatedly merges the two closest clusters and
        updates inter-cluster distances by the size-weighted average of the
        members' distances until k clusters remain (O(n^3), cheap for n<=64).
        """
        clusters = {i: [i] for i in range(n)}
        active = list(range(n))
        D = {}
        for i in range(n):
            for j in range(i + 1, n):
                D[(i, j)] = d[i][j]
        next_id = n
        while len(active) > k:
            best = None
            bestd = float('inf')
            for ii in range(len(active)):
                a = active[ii]
                for jj in range(ii + 1, len(active)):
                    b = active[jj]
                    key = (a, b) if a < b else (b, a)
                    dd = D[key]
                    if dd < bestd:
                        bestd = dd
                        best = (a, b)
            a, b = best
            new = next_id
            next_id += 1
            sa = len(clusters[a])
            sb = len(clusters[b])
            for c in active:
                if c == a or c == b:
                    continue
                kac = (a, c) if a < c else (c, a)
                kbc = (b, c) if b < c else (c, b)
                nd = (sa * D[kac] + sb * D[kbc]) / (sa + sb)
                D[(new, c) if new < c else (c, new)] = nd
            clusters[new] = clusters[a] + clusters[b]
            active.remove(a)
            active.remove(b)
            active.append(new)
        return [clusters[c] for c in active]

    def _rebalance(clusters, d, target):
        """Force every cluster to exactly `target` members.

        UPGMA cuts are rarely balanced, but the dp x pp grid needs exactly dp
        members per stage (or pp per replica).  While a cluster is over-full,
        its member farthest (average distance) from the rest is moved into the
        nearest under-filled cluster.
        """
        k = len(clusters)
        for _ in range(n * 4):
            sizes = [len(c) for c in clusters]
            over = [i for i in range(k) if sizes[i] > target]
            under = [i for i in range(k) if sizes[i] < target]
            if not over:
                break
            oi = max(over, key=lambda i: sizes[i])
            cl = clusters[oi]
            best_m = None
            best_d = -1.0
            for m in cl:
                dm = sum(d[m][o] for o in cl if o != m) / max(1, len(cl) - 1)
                if dm > best_d:
                    best_d = dm
                    best_m = m
            ui = under[0]
            ui_d = float('inf')
            for i in under:
                cl2 = clusters[i]
                if not cl2:
                    ui = i
                    break
                di = min(d[best_m][o] for o in cl2)
                if di < ui_d:
                    ui_d = di
                    ui = i
            clusters[oi].remove(best_m)
            clusters[ui].append(best_m)
        return clusters

    def _tsp_path(points, dfun):
        """Nearest-neighbour construction + 2-opt for a shortest Hamiltonian
        path over `points` under distance `dfun`."""
        m = len(points)
        if m <= 2:
            return list(points)
        best_path = None
        best_len = float('inf')
        starts = list(range(m)) if m <= 8 else rng.sample(range(m), 4)
        for start in starts:
            unvisited = set(range(m))
            path = [start]
            unvisited.remove(start)
            cur = start
            while unvisited:
                nxt = min(unvisited, key=lambda j: dfun(points[cur], points[j]))
                path.append(nxt)
                unvisited.remove(nxt)
                cur = nxt
            improved = True
            passes = 0
            while improved and passes < 20:
                improved = False
                passes += 1
                for i in range(m - 1):
                    a = path[i]
                    b = path[i + 1]
                    for j in range(i + 2, m):
                        cc = path[j]
                        dd = path[j + 1] if j + 1 < m else None
                        cur_e = dfun(points[a], points[b])
                        new_e = dfun(points[a], points[cc])
                        if dd is not None:
                            cur_e += dfun(points[cc], points[dd])
                            new_e += dfun(points[b], points[dd])
                        if new_e < cur_e - 1e-12:
                            path[i + 1:j + 1] = path[i + 1:j + 1][::-1]
                            improved = True
            L = 0.0
            for i in range(m - 1):
                L += dfun(points[path[i]], points[path[i + 1]])
            if L < best_len:
                best_len = L
                best_path = path
        return [points[i] for i in best_path]

    def _cluster_dist_matrix():
        """Single symmetric delay/bandwidth distance matrix.

        d = delay + 64/bw (both ms for an 8 MB hop), symmetrised with
        d = min(d, d^T) as required for hierarchical clustering.
        """
        d = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                bij = bandwidth_gbps[i][j]
                t = 64.0 / bij if bij > 1e-9 else 1e6
                d[i][j] = delay_ms[i][j] + t
        for i in range(n):
            for j in range(i + 1, n):
                v = d[i][j] if d[i][j] < d[j][i] else d[j][i]
                d[i][j] = v
                d[j][i] = v
        return d

    def _cluster_centroids(clusters, d):
        """Average distance vector of each cluster (cheap geometric stand-in)."""
        cents = []
        for cl in clusters:
            m = len(cl)
            cx = [0.0] * n
            for i in cl:
                di = d[i]
                for j in range(n):
                    cx[j] += di[j]
            cents.append([x / m for x in cx])
        return cents

    def _centroid_dist(cents):
        def f(i, j):
            ci = cents[i]
            cj = cents[j]
            s = 0.0
            for k in range(n):
                diff = ci[k] - cj[k]
                s += diff * diff
            return s ** 0.5
        return f

    def _build_grid_stage_major(clusters, d):
        """Order stage-clusters along a path (pipeline) and their members
        along a path (replica assignment)."""
        cdist = _centroid_dist(_cluster_centroids(clusters, d))
        corder = _tsp_path(list(range(len(clusters))), cdist)
        grid = [[-1] * pp for _ in range(dp)]
        for s_idx, c_idx in enumerate(corder):
            mo = _tsp_path(clusters[c_idx], lambda a, b: d[a][b])
            for r in range(dp):
                grid[r][s_idx] = mo[r]
        return grid_to_rm(grid)

    def _build_grid_replica_major(clusters, d):
        """Order replica-clusters along a path (DP chain) and their members
        along a path (stage assignment)."""
        cdist = _centroid_dist(_cluster_centroids(clusters, d))
        corder = _tsp_path(list(range(len(clusters))), cdist)
        grid = [[-1] * pp for _ in range(dp)]
        for r_idx, c_idx in enumerate(corder):
            mo = _tsp_path(clusters[c_idx], lambda a, b: d[a][b])
            for s in range(pp):
                grid[r_idx][s] = mo[s]
        return grid_to_rm(grid)

    def clustering_seeds():
        """Region-aware 'cluster-then-order' construction.

        Builds one symmetric delay/bandwidth distance matrix, runs pure-Python
        UPGMA (average-linkage) clustering, cuts the dendrogram into pp
        stage-clusters or dp replica-clusters, rebalances the clusters to the
        required size, then orders clusters and members with nearest-neighbour
        + 2-opt TSP paths.  Committing whole network regions to whole stages
        before ordering is fundamentally different from the cell-by-cell
        greedy fill.
        """
        if n <= 4:
            return []
        d = _cluster_dist_matrix()
        out = []
        if pp >= 2:
            cl = _rebalance(_upgma_cluster(d, n, pp), d, dp)
            if len(cl) == pp and all(len(c) == dp for c in cl):
                out.append(_build_grid_stage_major(cl, d))
        if dp >= 2:
            cl = _rebalance(_upgma_cluster(d, n, dp), d, pp)
            if len(cl) == dp and all(len(c) == pp for c in cl):
                out.append(_build_grid_replica_major(cl, d))
        return out

    pop_size = max(8, min(16, budget // 20 + 1))
    seeds = [greedy_grid('row', False), greedy_grid('col', False),
             greedy_grid('row', True), greedy_grid('col', True)]
    seeds.extend(clustering_seeds())
    seeds.extend(spectral_seeds())
    while len(seeds) < pop_size:
        rm = list(range(n))
        rng.shuffle(rm)
        seeds.append(rm)
    population = []
    for rm in seeds:
        if calls >= budget:
            break
        population.append((cost(rm), rm))
    if not population:
        return list(range(n))
    population.sort(key=lambda t: t[0])

    rm, c = local_search(population[0][1][:], population[0][0], max_tries=8 * n)
    population[0] = (c, rm)
    population.sort(key=lambda t: t[0])

    # Reserve budget for the bottleneck-aware DP-chain descent, the Hungarian
    # combined (pipeline + chain) descent, and the final intensification.
    hk_budget = max(4, budget // 7)
    cd_budget = max(4, budget // 9)
    bap_budget = max(4, budget // 9)
    row_budget = max(4, budget // 9)
    reserve = max(2, budget // 10)
    ga_limit = budget - reserve - hk_budget - cd_budget - bap_budget - row_budget
    if ga_limit < 0:
        ga_limit = 0
    while len(population) >= 2 and calls < ga_limit:
        (_, a), (_, b) = rng.sample(population, 2)
        child = grid_crossover(a, b)
        c = cost(child)
        child, c = local_search(child, c, max_tries=2 * n)
        worst = max(range(len(population)), key=lambda k: population[k][0])
        if c < population[worst][0]:
            population[worst] = (c, child)

    bc, bg = min(population, key=lambda t: t[0])
    bg = bg[:]

    # ---- bottleneck-aware DP-chain coordinate descent ---------------------
    # Fix every stage except s and re-solve the ordering of stage s's dp GPUs
    # against the dp replica slots by minimising the TRUE chain objective
    # (max link transfer time + sum of link delays) instead of the Hungarian's
    # sum-linearisation.  Small dp is solved exactly with Held-Karp; large dp
    # uses Or-opt + 2-opt with a bottleneck-repair move.  The resulting cycle
    # is rotated to the slot assignment the proxy likes best (the chain cost is
    # rotation-invariant, so this only tunes the pipeline hops).  A stage's
    # reordering is accepted only if the calibrated cost_fn value strictly
    # improves, so the incumbent can never get worse.
    hk_limit = budget - reserve - cd_budget - bap_budget - row_budget
    sweeps = 0
    while calls < hk_limit and sweeps < 8:
        sweeps += 1
        improved = False
        stages = list(range(pp))
        rng.shuffle(stages)
        for s in stages:
            if calls >= hk_limit:
                break
            if dp <= 1:
                continue
            grid = rm_to_grid(bg)
            stage_gpus = [grid[r][s] for r in range(dp)]
            order = _held_karp_order(stage_gpus)
            if order is None:
                order = _or_opt_order(stage_gpus)
            order = _best_rotation_slots(order, s, grid)
            new_grid = [row[:] for row in grid]
            for r in range(dp):
                new_grid[r][s] = order[r]
            new_rm = grid_to_rm(new_grid)
            c2 = cost(new_rm)
            if c2 < bc:
                bc = c2
                bg = new_rm
                improved = True
        if not improved:
            break

    # ---- exact per-stage coordinate descent (Hungarian complement) ---------
    # Complementary sweep that re-solves each stage's slot assignment with the
    # Hungarian assignment on the combined (pipeline hops + linearised DP
    # links) cost matrix.  It reaches coordinated multi-swap moves the chain
    # descent alone misses, and like it is accepted only on a strict cost_fn
    # improvement, so the incumbent stays monotone.
    cd_limit = budget - reserve - bap_budget - row_budget
    sweeps = 0
    while calls < cd_limit and sweeps < 6:
        sweeps += 1
        improved = False
        stages = list(range(pp))
        rng.shuffle(stages)
        for s in stages:
            if calls >= cd_limit:
                break
            grid = rm_to_grid(bg)
            C, stage_gpus = _stage_cost_matrix(grid, s)
            assign = _hungarian(C)
            new_grid = [row[:] for row in grid]
            for gi in range(dp):
                new_grid[assign[gi]][s] = stage_gpus[gi]
            new_rm = grid_to_rm(new_grid)
            c2 = cost(new_rm)
            if c2 < bc:
                bc = c2
                bg = new_rm
                improved = True
        if not improved:
            break

    # ---- bottleneck (min-max) per-stage assignment sweep ------------------
    # BREAKTHROUGH: the simulator's iteration time is a MAX over replicas, so
    # the relevant per-stage objective is the largest incident cost, not the
    # sum the Hungarian method minimises (which can lower the average while
    # leaving the bottleneck replica untouched).  This complementary sweep
    # re-solves each stage's GPU-to-slot assignment with the exact Bottleneck
    # Assignment Problem -- threshold binary search over the sorted candidate
    # costs plus a bipartite perfect matching (Kuhn augmenting paths) -- which
    # directly targets the worst-replica bottleneck.  Accepted only on a strict
    # cost_fn improvement, so the incumbent stays monotone.  The number of
    # sweeps is capped so the O(dp^3 log dp) matching cost stays within budget.
    bap_limit = budget - reserve - row_budget
    sweeps = 0
    while calls < bap_limit and sweeps < 4:
        sweeps += 1
        improved = False
        stages = list(range(pp))
        rng.shuffle(stages)
        for s in stages:
            if calls >= bap_limit:
                break
            if dp <= 1:
                continue
            grid = rm_to_grid(bg)
            C, stage_gpus = _stage_bottleneck_matrix(grid, s)
            assign = _bottleneck_assign(C)
            new_grid = [row[:] for row in grid]
            for gi in range(dp):
                new_grid[assign[gi]][s] = stage_gpus[gi]
            new_rm = grid_to_rm(new_grid)
            c2 = cost(new_rm)
            if c2 < bc:
                bc = c2
                bg = new_rm
                improved = True
        if not improved:
            break

    # ---- pipeline (row) coordinate descent --------------------------------
    # The Hungarian sweep re-solves each stage's DP ordering exactly; this
    # complementary sweep fixes the DP groups and re-solves each replica's
    # pipeline ordering -- which stage each of its pp GPUs occupies.  A
    # replica's period is a max over stages of (compute + incoming/outgoing hop
    # latency) plus a 14x fill term, so a row's cost is a path-like objective
    # that 2-opt segment reversals minimise.  A reordered row is accepted only
    # if the calibrated simulator agrees, so the incumbent can never get worse.
    row_limit = budget - reserve
    r_sweeps = 0
    while calls < row_limit and r_sweeps < 6:
        r_sweeps += 1
        improved = False
        rows = list(range(dp))
        rng.shuffle(rows)
        for r in rows:
            if calls >= row_limit:
                break
            grid = rm_to_grid(bg)
            row = grid[r][:]
            best_row = row[:]
            best_rc = _rcost(best_row)
            changed = True
            while changed:
                changed = False
                for i in range(pp - 1):
                    for j in range(i + 1, pp):
                        cand = best_row[:i] + best_row[i:j + 1][::-1] + best_row[j + 1:]
                        cc = _rcost(cand)
                        if cc < best_rc - 1e-12:
                            best_row = cand
                            best_rc = cc
                            changed = True
            if best_row != row:
                new_grid = [rw[:] for rw in grid]
                new_grid[r] = best_row
                new_rm = grid_to_rm(new_grid)
                c2 = cost(new_rm)
                if c2 < bc:
                    bc = c2
                    bg = new_rm
                    improved = True
        if not improved:
            break

    # ---- global (all-cell) Hungarian descent ------------------------------
    # The per-stage Hungarian reorders one stage's DP group at a time and the
    # row descent reorders one replica's pipeline at a time; neither can move a
    # GPU from one stage to another.  This complementary sweep builds the full
    # N x N assignment cost matrix (pipeline hops to the current stage
    # neighbours plus the incident DP-chain links) and solves it exactly with
    # the Hungarian method, proposing a whole coordinated re-assignment in one
    # shot.  It is accepted only on a strict cost_fn improvement, so the
    # incumbent stays monotone, and it costs one cost_fn call per sweep.
    g_limit = budget - reserve
    g_sweeps = 0
    while calls < g_limit and g_sweeps < 6:
        g_sweeps += 1
        grid = rm_to_grid(bg)
        C = _global_cost_matrix(grid)
        assign = _hungarian(C)
        new_grid = [[-1] * pp for _ in range(dp)]
        for g in range(n):
            cell = assign[g]
            new_grid[cell // pp][cell % pp] = g
        new_rm = grid_to_rm(new_grid)
        c2 = cost(new_rm)
        if c2 < bc:
            bc = c2
            bg = new_rm
        else:
            break

    # Final intensification: a proxy-guided best-of-k true-cost hill climb.
    # Each step samples k random moves, keeps the one the cheap network proxy
    # likes best, and accepts it only if the calibrated simulator agrees.  The
    # move set is richer than plain swaps: besides cell / row / column swaps it
    # includes 2-opt segment reversals of a whole pipeline (row) or a whole
    # stage DP-group (column) -- coordinated reorderings of the DP chain and
    # the pipeline that single swaps rarely reach -- and a targeted move that
    # always touches the replica with the worst proxy pipeline cost, so the
    # bottleneck replica (which alone decides the iteration time) gets the most
    # attention.  Exactly one cost_fn call per step is made, so no budget is
    # left unused, and the best placement is tracked separately from the
    # wandering current placement (iterated-local-search restarts when the walk
    # stalls), so the returned answer can never get worse.
    def reverse_row(grid, rm, r, i, j):
        seg = grid[r][i:j + 1]
        seg.reverse()
        for k, g in enumerate(seg):
            grid[r][i + k] = g
            rm[g] = r * pp + (i + k)

    def reverse_col(grid, rm, s, i, j):
        seg = [grid[r][s] for r in range(i, j + 1)]
        seg.reverse()
        for k, g in enumerate(seg):
            grid[i + k][s] = g
            rm[g] = (i + k) * pp + s

    def worst_replica(grid):
        wr = 0
        wv = -1.0
        for r in range(dp):
            row = grid[r]
            cmax = 0.0
            dsum = 0.0
            for s in range(pp):
                comp = 1.0 if 0 < s < pp - 1 else 1.3
                if s > 0:
                    comp += lw(row[s - 1], row[s])
                if s < pp - 1:
                    a, b = row[s], row[s + 1]
                    comp += lw(a, b)
                    dsum += delay_ms[a][b]
                if comp > cmax:
                    cmax = comp
            v = cmax + 14.0 * dsum
            if v > wv:
                wv = v
                wr = r
        return wr

    def worst_stage(grid):
        """Stage whose DP-reduction chain is the proxy bottleneck.

        The DP reduction cost of a stage is (gradient bytes / slowest chain
        bandwidth) + sum of chain delays, so the stage with the largest such
        value is the one the targeted move should try to break up.
        """
        if dp <= 1:
            return 0
        ws = 0
        wv = -1.0
        order = list(range(1, dp)) + [0] + list(range(1, dp))
        for s in range(pp):
            minb = float('inf')
            dsum = 0.0
            for k in range(len(order) - 1):
                a = grid[order[k]][s]
                b = grid[order[k + 1]][s]
                bw = bandwidth_gbps[a][b]
                if bw < minb:
                    minb = bw
                dsum += delay_ms[a][b]
            t = (2048.0 / minb if minb > 1e-9 else 1e6) + dsum
            if t > wv:
                wv = t
                ws = s
        return ws

    def one_move(grid, rm):
        """Apply one random structural move in place; True if a move was made."""
        u = rng.random()
        if u < 0.40:
            r1, s1 = rng.randrange(dp), rng.randrange(pp)
            r2, s2 = rng.randrange(dp), rng.randrange(pp)
            if r1 == r2 and s1 == s2:
                return False
            swap_cells(grid, rm, r1, s1, r2, s2)
            return True
        if u < 0.52 and dp > 1:
            r1, r2 = rng.randrange(dp), rng.randrange(dp)
            if r1 == r2:
                return False
            swap_rows(grid, rm, r1, r2)
            return True
        if u < 0.64 and pp > 1:
            s1, s2 = rng.randrange(pp), rng.randrange(pp)
            if s1 == s2:
                return False
            swap_cols(grid, rm, s1, s2)
            return True
        if u < 0.78 and pp >= 3:
            r = rng.randrange(dp)
            i = rng.randrange(pp - 1)
            j = rng.randrange(i + 1, pp)
            reverse_row(grid, rm, r, i, j)
            return True
        if u < 0.92 and dp >= 3:
            s = rng.randrange(pp)
            i = rng.randrange(dp - 1)
            j = rng.randrange(i + 1, dp)
            reverse_col(grid, rm, s, i, j)
            return True
        if dp > 1 and rng.random() < 0.5:
            wr = worst_replica(grid)
            r2 = rng.randrange(dp)
            if r2 == wr:
                return False
            s1 = rng.randrange(pp)
            s2 = rng.randrange(pp)
            swap_cells(grid, rm, wr, s1, r2, s2)
            return True
        if dp > 1:
            ws = worst_stage(grid)
            s2 = rng.randrange(pp)
            if s2 == ws:
                return False
            r1 = rng.randrange(dp)
            r2 = rng.randrange(dp)
            swap_cells(grid, rm, r1, ws, r2, s2)
            return True
        return False

    # Final intensification: Late Acceptance Hill Climbing (LAHC).
    # A circular history of the last L accepted true costs is maintained; a
    # candidate move is accepted whenever its true cost is no worse than the
    # cost recorded L iterations ago OR no worse than the current cost.  This
    # escapes plateaus and shallow local minima without any temperature tuning
    # (unlike simulated annealing) and empirically matches or beats SA on many
    # combinatorial layouts.  Moves are proposed by the surrogate (best-of-k
    # cell/row/column swaps, reversals and worst-replica/worst-stage targeted
    # moves) and each iteration spends exactly one cost_fn call.  The best-ever
    # placement is tracked separately, so the returned answer never regresses.
    # L is scaled as sqrt(remaining budget), clamped to [4, 50].  The history
    # is seeded with the incumbent cost from the coordinate descents.
    best_rm = bg[:]
    best_c = bc
    cur_rm = bg[:]
    cur_c = bc
    k_moves = max(3, min(14, n // 2 + 2))
    remaining = budget - calls
    L = max(4, min(50, int(math.sqrt(max(1, remaining)))))
    history = [bc] * L
    v = 0
    while calls < budget:
        bgrid = rm_to_grid(cur_rm)
        cand_rm = None
        cand_p = float('inf')
        for _ in range(k_moves):
            grid = [row[:] for row in bgrid]
            rm = cur_rm[:]
            if not one_move(grid, rm):
                continue
            p = surrogate(grid)
            if p < cand_p:
                cand_p = p
                cand_rm = rm
        if cand_rm is None:
            break
        c2 = cost(cand_rm)
        # LAHC acceptance: no worse than the cost recorded L iterations ago,
        # or no worse than the current cost.
        if c2 <= cur_c or c2 <= history[v]:
            cur_c = c2
            cur_rm = cand_rm[:]
            if c2 < best_c:
                best_c = c2
                best_rm = cand_rm[:]
        history[v] = cur_c
        v = (v + 1) % L

    return best_rm
# EVOLVE-BLOCK-END
