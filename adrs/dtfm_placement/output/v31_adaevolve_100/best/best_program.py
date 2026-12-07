"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

A placement is a rank_map: rank_map[gpu] = rank, with stage = rank % pp and replica = rank // pp.
GPUs that share a stage form one data-parallel group (gradient sync every iteration); GPUs with the
same replica index form one pipeline (activations flow stage 0 -> 1 -> ... -> pp-1).

Structure-aware algorithm: estimate link costs from the network matrices (accounting for the TCP
window limit), cluster GPUs into data-parallel groups by region, order the groups into a cheap
pipeline path, align replicas across groups, then refine with random-swap local search.
"""
import random
import math


# EVOLVE-BLOCK-START
def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    """Return a rank_map (a permutation of 0..pp*dp-1) with low predicted iteration time.

    delay_ms[i][j], bandwidth_gbps[i][j]: link from GPU i to GPU j.
    cost_fn(rank_map) -> predicted seconds per training iteration. Each call counts toward `budget`;
    calling it more than `budget` times raises an error, so stop before that.

    Structure-aware construction forms data-parallel groups three ways -- spectral Fiedler
    bisection + KL refinement, farthest-point greedy growth, and bottom-up agglomerative
    hierarchical clustering (complete/average/Ward linkage via Lance-Williams updates) on
    the effective-bandwidth-aware 200MB DP cost matrix -- orders each grouping into a cheap
    pipeline path (Held-Karp bottleneck DP + 2-opt + spectral seriation), aligns replicas by
    exact Hungarian assignment under both minimax and minsum hub selection, and refines with
    a multi-start iterated local search guided by a ridge least-squares cost surrogate.
    """
    n = pp * dp
    if n <= 0:
        return []
    if n == 1:
        return [0]
    calls = 0
    rng = random.Random(0)
    default_rm = list(range(n))
    rng.shuffle(default_rm)
    best_rm = default_rm
    best_c = float('inf')

    history = []

    def cost(rm):
        nonlocal calls, best_c, best_rm
        if calls >= budget:
            return float('inf')
        calls += 1
        c = cost_fn(rm)
        history.append((list(rm), c))
        if c < best_c:
            best_c = c
            best_rm = list(rm)
        return c

    def eff_bw(i, j):
        d = delay_ms[i][j]
        bw = bandwidth_gbps[i][j]
        if bw <= 1e-9:
            return 1e-9
        rtt = 2.0 * d / 1000.0
        if rtt > 1e-9:
            bw = min(bw, 0.08 / rtt)
        return bw

    def link_time(i, j, size_mb):
        bw = eff_bw(i, j)
        t = size_mb * 0.008 / bw
        return delay_ms[i][j] / 1000.0 + t

    DP_SIZE = 200.0
    PIPE_SIZE = 8.0

    def dp_sc(i, j):
        return link_time(i, j, DP_SIZE) + link_time(j, i, DP_SIZE)

    def pipe_sc(i, j):
        return link_time(i, j, PIPE_SIZE) + link_time(j, i, PIPE_SIZE)

    DP = [[dp_sc(i, j) for j in range(n)] for i in range(n)]
    PIPE = [[pipe_sc(i, j) for j in range(n)] for i in range(n)]

    # ---- spectral graph partitioning for DP groups ----
    # Build a symmetric affinity matrix W where W[i][j] reflects how cheap it is to keep
    # i and j in the same DP group (large ~200MB gradient-sync transfers). We use the
    # effective-bandwidth-aware DP link cost and convert to affinity via exp(-cost/scale).
    # The Fiedler vector of the normalised Laplacian gives a min-normalised-cut relaxation;
    # recursive spectral bisection yields DP groups close to the min-cut optimum.
    def fiedler_vector(nodes, W):
        """Pure-Python Fiedler vector (second-smallest eigenvector of the normalised
        Laplacian L = I - D^{-1/2} W D^{-1/2}) via deflated power iteration on
        A = 2I - L.  Returns a list of length len(nodes)."""
        m = len(nodes)
        if m <= 1:
            return [0.0] * m
        # Extract submatrix
        Wsub = [[0.0] * m for _ in range(m)]
        for a in range(m):
            row_a = W[nodes[a]]
            for b in range(m):
                Wsub[a][b] = row_a[nodes[b]]
        # Degrees
        d = [0.0] * m
        for a in range(m):
            s = 0.0
            row = Wsub[a]
            for b in range(m):
                s += row[b]
            d[a] = s if s > 1e-12 else 1e-12
        D_inv_sqrt = [1.0 / (d[a] ** 0.5) for a in range(m)]
        # First eigenvector of L_sym: v0[a] = sqrt(d[a]) / ||sqrt(d)||
        norm_v0 = sum(d[a] for a in range(m)) ** 0.5
        if norm_v0 < 1e-12:
            return [0.0] * m
        v0 = [(d[a] ** 0.5) / norm_v0 for a in range(m)]
        # Deterministic initial vector orthogonal to v0
        rng_local = random.Random(12345)
        v = [rng_local.gauss(0.0, 1.0) for _ in range(m)]
        dot = sum(v[a] * v0[a] for a in range(m))
        for a in range(m):
            v[a] -= dot * v0[a]
        norm = sum(v[a] * v[a] for a in range(m)) ** 0.5
        if norm < 1e-12:
            return [0.0] * m
        v = [v[a] / norm for a in range(m)]
        # Power iteration on A = I + D^{-1/2} W D^{-1/2}, deflating v0
        for _ in range(100):
            u = [D_inv_sqrt[a] * v[a] for a in range(m)]
            wu = [0.0] * m
            for a in range(m):
                s = 0.0
                row = Wsub[a]
                for b in range(m):
                    s += row[b] * u[b]
                wu[a] = s
            newv = [v[a] + D_inv_sqrt[a] * wu[a] for a in range(m)]
            dot = sum(newv[a] * v0[a] for a in range(m))
            for a in range(m):
                newv[a] -= dot * v0[a]
            norm = sum(newv[a] * newv[a] for a in range(m)) ** 0.5
            if norm < 1e-12:
                break
            v = [newv[a] / norm for a in range(m)]
        return v

    def spectral_partition(nodes, num_clusters, W, dp_size):
        """Recursively bisect `nodes` using the Fiedler vector until `num_clusters`
        groups of exactly `dp_size` nodes are produced."""
        if num_clusters <= 1:
            return [list(nodes)]
        k1 = num_clusters // 2
        k2 = num_clusters - k1
        size1 = k1 * dp_size
        # Compute Fiedler vector on the induced subgraph
        fied = fiedler_vector(nodes, W)
        # Handle degenerate (zero-variance) Fiedler vector
        if max(fied) - min(fied) < 1e-9:
            order = list(range(len(nodes)))
        else:
            order = sorted(range(len(nodes)), key=lambda i: fied[i])
        part1 = [nodes[i] for i in order[:size1]]
        part2 = [nodes[i] for i in order[size1:]]
        return spectral_partition(part1, k1, W, dp_size) + spectral_partition(part2, k2, W, dp_size)

    def kl_refine(groups, max_passes=8):
        """Kernighan-Lin refinement of a DP grouping. Starting from a (spectral or greedy)
        partition, repeatedly swap the pair of GPUs in different groups whose exchange most
        reduces the total inter-group gradient-sync cost, keeping every group's size fixed at
        dp. Uses the symmetric effective-bandwidth-aware DP cost (200MB transfers) so heavy
        links stay inside a group. This turns the Fiedler relaxation into a locally
        min-cut-optimal partition (the classic KL step).

        delta(a in i, b in j) = D[a][i] - D[a][j] + D[b][j] - D[b][i] + 2*sym(a,b)
        where D[x][k] = sum_{y in groups[k]} sym(x, y)."""
        pp_ = len(groups)
        if pp_ <= 1 or dp <= 1:
            return [list(g) for g in groups]
        groups = [list(g) for g in groups]
        D = [[0.0] * pp_ for _ in range(n)]
        for x in range(n):
            Dx = D[x]
            for k in range(pp_):
                s = 0.0
                for y in groups[k]:
                    s += 0.5 * (DP[x][y] + DP[y][x])
                Dx[k] = s
        for _ in range(max_passes):
            best_delta = -1e-12
            best = None
            for i in range(pp_):
                for j in range(i + 1, pp_):
                    for a in groups[i]:
                        Dai = D[a][i]
                        Daj = D[a][j]
                        for b in groups[j]:
                            sym_ab = 0.5 * (DP[a][b] + DP[b][a])
                            delta = (Dai - Daj) + (D[b][j] - D[b][i]) + 2.0 * sym_ab
                            if delta < best_delta:
                                best_delta = delta
                                best = (i, j, a, b)
            if best is None:
                break
            i, j, a, b = best
            groups[i].remove(a)
            groups[i].append(b)
            groups[j].remove(b)
            groups[j].append(a)
            for x in range(n):
                sxa = 0.5 * (DP[x][a] + DP[a][x])
                sxb = 0.5 * (DP[x][b] + DP[b][x])
                D[x][i] += sxb - sxa
                D[x][j] += sxa - sxb
        return groups

    def order_groups_spectral(groups):
        """Order clusters into a pipeline path by spectral seriation of the
        cluster-to-cluster 8MB activation-transfer distance matrix."""
        pp_ = len(groups)
        if pp_ <= 1:
            return list(range(pp_))
        dist = [[0.0] * pp_ for _ in range(pp_)]
        for i in range(pp_):
            for j in range(pp_):
                if i != j:
                    dist[i][j] = min(PIPE[a][b] for a in groups[i] for b in groups[j])
        vals = [dist[i][j] for i in range(pp_) for j in range(pp_) if i != j]
        if vals:
            vals.sort()
            scale = vals[len(vals) // 2]
            if scale < 1e-12:
                scale = 1.0
        else:
            scale = 1.0
        Wc = [[0.0] * pp_ for _ in range(pp_)]
        for i in range(pp_):
            for j in range(pp_):
                if i != j:
                    Wc[i][j] = math.exp(-dist[i][j] / scale)
        fied = fiedler_vector(list(range(pp_)), Wc)
        order = sorted(range(pp_), key=lambda i: fied[i])
        return order

    # ---- least-squares cost surrogate ----
    # The true simulator cost is dominated by (a) the slowest adjacent pipeline link
    # (which bounds every micro-batch) and (b) the per-stage gradient-sync cost. We model
    # cost as a linear function of a small feature vector computed directly from the
    # network matrices, fit it to the observed cost_fn values with ridge-regularised
    # normal equations (stdlib Gaussian elimination, no numpy), and use it to pre-screen
    # large candidate pools for free. This turns the limited cost_fn budget into a much
    # broader effective search and adapts the DP-vs-pipeline weighting to the simulator
    # instead of relying on the hard-coded DP_SIZE / PIPE_SIZE constants.
    NFEAT = 7
    LAM = 1e-2

    def features(rm):
        """phi(rm) = [1, max pipeline link time, mean pipeline link time, max per-stage
        DP hub sync time, mean DP sync time, #slow pipeline links, #stages whose
        bottleneck exceeds a threshold]. rm[gpu] = rank, stage = rank % pp, replica =
        rank // pp."""
        inv = [0] * n
        for g in range(n):
            inv[rm[g]] = g
        pipe_links = []
        stage_bn = []
        for s in range(pp):
            mx = 0.0
            if s + 1 < pp:
                for r in range(dp):
                    a = inv[r * pp + s]
                    b = inv[r * pp + s + 1]
                    t = PIPE[a][b]
                    pipe_links.append(t)
                    if t > mx:
                        mx = t
            stage_bn.append(mx)
        dp_links = []
        for s in range(pp):
            hub = inv[s]
            for r in range(1, dp):
                a = inv[r * pp + s]
                dp_links.append(DP[a][hub])
        max_pipe = max(pipe_links) if pipe_links else 0.0
        mean_pipe = (sum(pipe_links) / len(pipe_links)) if pipe_links else 0.0
        max_dp = max(dp_links) if dp_links else 0.0
        mean_dp = (sum(dp_links) / len(dp_links)) if dp_links else 0.0
        slow_pipe = float(sum(1 for t in pipe_links if t > 0.01))
        slow_stage = float(sum(1 for t in stage_bn if t > 0.01))
        return [1.0, max_pipe, mean_pipe, max_dp, mean_dp, slow_pipe, slow_stage]

    def fit_surrogate():
        """Ridge least-squares fit of cost ~ beta . phi(rm) on standardized features,
        solved via normal equations + Gaussian elimination with partial pivoting.
        Returns (beta, mu, sd) or None when there are too few observations."""
        if len(history) < NFEAT + 2:
            return None
        recent = history[-300:] if len(history) > 300 else history
        X = [features(rm) for rm, _c in recent]
        y = [c for _rm, c in recent]
        m = len(X)
        k = NFEAT
        mu = [0.0] * k
        for xi in X:
            for a in range(k):
                mu[a] += xi[a]
        for a in range(k):
            mu[a] /= m
        sd = [0.0] * k
        for xi in X:
            for a in range(k):
                d = xi[a] - mu[a]
                sd[a] += d * d
        for a in range(k):
            sd[a] = (sd[a] / m) ** 0.5
            if sd[a] < 1e-12:
                sd[a] = 1.0
        XtX = [[0.0] * k for _ in range(k)]
        Xty = [0.0] * k
        for i in range(m):
            xi = X[i]
            yi = y[i]
            for a in range(k):
                za = (xi[a] - mu[a]) / sd[a]
                Xty[a] += za * yi
                for b in range(a, k):
                    zb = (xi[b] - mu[b]) / sd[b]
                    XtX[a][b] += za * zb
        for a in range(k):
            for b in range(a):
                XtX[a][b] = XtX[b][a]
            XtX[a][a] += LAM
        A = [XtX[i][:] + [Xty[i]] for i in range(k)]
        for col in range(k):
            piv = col
            maxv = abs(A[col][col])
            for r in range(col + 1, k):
                if abs(A[r][col]) > maxv:
                    maxv = abs(A[r][col])
                    piv = r
            if maxv < 1e-15:
                continue
            A[col], A[piv] = A[piv], A[col]
            pv = A[col][col]
            for cc in range(col, k + 1):
                A[col][cc] /= pv
            for r in range(k):
                if r != col and abs(A[r][col]) > 1e-15:
                    f = A[r][col]
                    for cc in range(col, k + 1):
                        A[r][cc] -= f * A[col][cc]
        beta = [A[i][k] for i in range(k)]
        return (beta, mu, sd)

    def predict(model, rm):
        """Surrogate cost prediction for a placement (used only to rank candidates)."""
        beta, mu, sd = model
        phi = features(rm)
        return sum(beta[i] * (phi[i] - mu[i]) / sd[i] for i in range(NFEAT))

    def grow(seed, avail, size):
        group = [seed]
        avail = set(avail)
        avail.discard(seed)
        while len(group) < size and avail:
            best_g, best_v = None, float('inf')
            for g in avail:
                v = max(DP[g][h] for h in group)
                if v < best_v:
                    best_v, best_g = v, g
            group.append(best_g)
            avail.discard(best_g)
        return group, avail

    # Generate candidate groupings
    groupings = []
    sums = [sum(DP[i][j] for j in range(n) if j != i) for i in range(n)]
    central_order = sorted(range(n), key=lambda i: sums[i])

    # Farthest-point seed selection: seeds spread across the network produce genuinely
    # diverse DP groupings, whereas random seeds often cluster nearby and are redundant.
    seeds_to_try = [central_order[0]]
    while len(seeds_to_try) < min(10, n):
        best_g, best_v = None, -1.0
        for g in range(n):
            if g in seeds_to_try:
                continue
            v = min(DP[g][s] for s in seeds_to_try)
            if v > best_v:
                best_v, best_g = v, g
        if best_g is None:
            break
        seeds_to_try.append(best_g)

    for first_seed in seeds_to_try:
        groups = []
        avail = list(range(n))
        ok = True
        for c in range(pp):
            if not avail:
                ok = False
                break
            if c == 0:
                s = first_seed
            else:
                s = min(avail, key=lambda i: sum(DP[i][j] for j in avail))
            group, avail = grow(s, avail, dp)
            if len(group) < dp:
                ok = False
                break
            groups.append(group)
        if ok and len(groups) == pp:
            groupings.append(groups)

    # ---- spectral partitioning groupings ----
    vals = [DP[i][j] for i in range(n) for j in range(n) if i != j]
    if vals:
        vals.sort()
        scales = [vals[len(vals) // 2], vals[len(vals) // 4], vals[3 * len(vals) // 4]]
    else:
        scales = [1.0]
    spectral_groupings = []
    for scale in scales:
        if scale < 1e-12:
            scale = 1.0
        W = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    W[i][j] = math.exp(-DP[i][j] / scale)
        # Symmetrise (DP is already symmetric, but guard against numerical noise)
        for i in range(n):
            for j in range(i + 1, n):
                val = 0.5 * (W[i][j] + W[j][i])
                W[i][j] = val
                W[j][i] = val
        try:
            spec_groups = spectral_partition(list(range(n)), pp, W, dp)
            if len(spec_groups) == pp and all(len(g) == dp for g in spec_groups):
                spectral_groupings.append(spec_groups)
                # Locally min-cut-optimal refinement of the Fiedler relaxation.
                refined = kl_refine(spec_groups)
                if len(refined) == pp and all(len(g) == dp for g in refined):
                    spectral_groupings.append(refined)
        except Exception:
            pass
    # ---- agglomerative hierarchical clustering groupings ----
    # A genuinely different grouping mechanism from Fiedler+KL: bottom-up agglomerative
    # hierarchical clustering on the effective-bandwidth-aware DP cost matrix (the same
    # TCP-window-limited 200MB gradient-sync cost used everywhere else). Complete linkage
    # bounds the worst intra-group link (matching the simulator's max-over-links structure
    # for gradient sync through the hub); average linkage minimises the total intra-group
    # cost; Ward linkage minimises the increase in within-cluster variance. Because every
    # group must have exactly dp members, any size mismatch is repaired by moving the
    # member with the largest sum of intra-group DP cost to an under-full group, so heavy
    # links stay inside a group. Each grouping is fed into the existing chain_align /
    # Hungarian replica-alignment pipeline as an extra seed family, and also refined by
    # the existing KL step for locally min-cut-optimal variants.
    def agglomerative_grouping(dist, method, num_clusters):
        """Bottom-up agglomerative clustering producing exactly `num_clusters` groups.

        dist[i][j] is the symmetric DP link cost. method in {'complete','average','ward'}.
        Uses standard Lance-Williams updates on the inter-cluster distance matrix, so the
        merge cost is recomputed exactly for each linkage rule (no O(n^4) recomputation).
        Returns a list of `num_clusters` lists of GPU indices; sizes may differ from dp,
        so the caller repairs them.
        """
        members = [[i] for i in range(n)]
        D = [[dist[i][j] for j in range(n)] for i in range(n)]
        active = list(range(n))
        size = {i: 1 for i in range(n)}
        while len(active) > num_clusters:
            best_i, best_j, best_d = -1, -1, float('inf')
            for ii in range(len(active)):
                i = active[ii]
                for jj in range(ii + 1, len(active)):
                    j = active[jj]
                    d = D[i][j]
                    if d < best_d:
                        best_d = d
                        best_i, best_j = i, j
            ni = size[best_i]
            nj = size[best_j]
            dij = D[best_i][best_j]
            new_size = ni + nj
            for k in active:
                if k == best_i or k == best_j:
                    continue
                if method == 'complete':
                    nd = D[best_i][k] if D[best_i][k] > D[best_j][k] else D[best_j][k]
                elif method == 'average':
                    nd = (ni * D[best_i][k] + nj * D[best_j][k]) / new_size
                else:  # ward
                    nk = size[k]
                    nd = ((ni + nk) * D[best_i][k] + (nj + nk) * D[best_j][k]
                          - nk * dij) / new_size
                D[best_i][k] = nd
                D[k][best_i] = nd
            size[best_i] = new_size
            members[best_i] = members[best_i] + members[best_j]
            active.remove(best_j)
        return [members[i] for i in active]

    def repair_sizes(clusters, target):
        """Repair cluster sizes to exactly `target` by moving the worst member of each
        over-full cluster to an under-full cluster. The member with the largest sum of
        intra-cluster DP cost is moved first, so heavy gradient-sync links stay inside a
        group. Terminates because the total excess strictly decreases each move."""
        clusters = [list(c) for c in clusters]
        for _ in range(n * 2):
            over = [i for i, c in enumerate(clusters) if len(c) > target]
            under = [i for i, c in enumerate(clusters) if len(c) < target]
            if not over or not under:
                break
            oi = over[0]
            ui = under[0]
            best_m = None
            best_v = -1.0
            for m in clusters[oi]:
                v = sum(DP[m][o] for o in clusters[oi] if o != m)
                if v > best_v:
                    best_v = v
                    best_m = m
            clusters[oi].remove(best_m)
            clusters[ui].append(best_m)
        return clusters

    agglomerative_groupings = []
    for method in ('complete', 'average', 'ward'):
        try:
            cls = agglomerative_grouping(DP, method, pp)
            cls = repair_sizes(cls, dp)
            if len(cls) == pp and all(len(g) == dp for g in cls):
                agglomerative_groupings.append(cls)
                # Locally min-cut-optimal refinement of the agglomerative partition.
                refined = kl_refine(cls)
                if len(refined) == pp and all(len(g) == dp for g in refined):
                    agglomerative_groupings.append(refined)
        except Exception:
            pass
    # Put agglomerative and spectral groupings first so the most promising structure-aware
    # seeds are evaluated before the (usually weaker) greedy growth groupings.
    groupings = agglomerative_groupings + spectral_groupings + groupings

    def order_groups(groups):
        pp_ = len(groups)
        if pp_ <= 1:
            return list(range(pp_))
        dist = [[0.0] * pp_ for _ in range(pp_)]
        for i in range(pp_):
            for j in range(pp_):
                if i == j:
                    continue
                dist[i][j] = min(PIPE[a][b] for a in groups[i] for b in groups[j])
        start = min(range(pp_), key=lambda i: sum(dist[i][j] for j in range(pp_) if j != i))
        order = [start]
        visited = {start}
        while len(order) < pp_:
            cur = order[-1]
            nxt = min((j for j in range(pp_) if j not in visited), key=lambda j: dist[cur][j])
            order.append(nxt)
            visited.add(nxt)
        return order

    def order_groups_bottleneck(groups):
        """Minimise the maximum edge along the pipeline path. The simulator bounds every
        micro-batch by the slowest adjacent link, so minimising the bottleneck can beat the
        nearest-neighbour path. Exact Held-Karp DP for small pp, nearest-neighbour otherwise."""
        pp_ = len(groups)
        if pp_ <= 1:
            return list(range(pp_))
        dist = [[0.0] * pp_ for _ in range(pp_)]
        for i in range(pp_):
            for j in range(pp_):
                if i != j:
                    dist[i][j] = min(PIPE[a][b] for a in groups[i] for b in groups[j])
        if pp_ > 12:
            # Greedy bottleneck path for large pp (Held-Karp is exponential). Try every
            # possible start node, extend the path by the unvisited node that keeps the
            # running maximum edge as small as possible, and keep the path with the
            # smallest final bottleneck (ties broken by the total edge cost). Trying all
            # starts costs O(pp^3) but removes the dependence on a single heuristic
            # endpoint choice, which matters most for the pure-pipeline topologies
            # (dp == 1) where the bottleneck ordering is the dominant cost term.
            def greedy_from(start):
                order = [start]
                visited = {start}
                cur_bn = 0.0
                while len(order) < pp_:
                    cur = order[-1]
                    best_j = None
                    best_v = float('inf')
                    for j in range(pp_):
                        if j in visited:
                            continue
                        v = dist[cur][j] if dist[cur][j] > cur_bn else cur_bn
                        if v < best_v:
                            best_v = v
                            best_j = j
                    if best_j is None:
                        break
                    order.append(best_j)
                    visited.add(best_j)
                    cur_bn = best_v
                return order

            best_order = None
            best_key = None
            for start in range(pp_):
                order = greedy_from(start)
                mx = 0.0
                sm = 0.0
                for k in range(len(order) - 1):
                    d = dist[order[k]][order[k + 1]]
                    sm += d
                    if d > mx:
                        mx = d
                key = (mx, sm)
                if best_key is None or key < best_key:
                    best_key = key
                    best_order = order
            return best_order if best_order is not None else list(range(pp_))
        full = (1 << pp_) - 1
        INF = float('inf')
        dpv = [[INF] * pp_ for _ in range(1 << pp_)]
        for i in range(pp_):
            dpv[1 << i][i] = 0.0
        for mask in range(1 << pp_):
            row = dpv[mask]
            for i in range(pp_):
                cur = row[i]
                if cur == INF:
                    continue
                for j in range(pp_):
                    if mask & (1 << j):
                        continue
                    nm = mask | (1 << j)
                    v = cur if cur > dist[i][j] else dist[i][j]
                    if v < dpv[nm][j]:
                        dpv[nm][j] = v
        end = min(range(pp_), key=lambda i: dpv[full][i])
        order = [end]
        mask = full
        cur = end
        while mask != (1 << cur):
            target = dpv[mask][cur]
            prev = None
            for i in range(pp_):
                if i == cur or not (mask & (1 << i)):
                    continue
                pm = mask ^ (1 << cur)
                if dpv[pm][i] != INF and max(dpv[pm][i], dist[i][cur]) == target:
                    prev = i
                    break
            if prev is None:
                break
            mask ^= (1 << cur)
            cur = prev
            order.append(cur)
        order.reverse()
        return order

    def order_2opt_bottleneck(groups, order):
        """2-opt refinement of a pipeline ordering on the BOTTLENECK objective: reverse
        segments of the path to reduce the maximum consecutive 8MB activation-transfer
        cost (the quantity the simulator actually bounds every micro-batch by). Ties on
        the bottleneck are broken by the sum, so a path that is no worse on the max but
        better on the total is still accepted. Pure Python, O(pp^3) per pass."""
        pp_ = len(order)
        if pp_ <= 2:
            return list(order)
        dist = [[0.0] * pp_ for _ in range(pp_)]
        for i in range(pp_):
            for j in range(pp_):
                if i != j:
                    dist[i][j] = min(PIPE[a][b] for a in groups[i] for b in groups[j])

        def pc(o):
            mx = 0.0
            sm = 0.0
            for k in range(len(o) - 1):
                d = dist[o[k]][o[k + 1]]
                sm += d
                if d > mx:
                    mx = d
            return (mx, sm)

        order = list(order)
        cur = pc(order)
        improved = True
        while improved:
            improved = False
            for i in range(pp_ - 1):
                for j in range(i + 1, pp_):
                    new = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                    nc = pc(new)
                    if nc < cur:
                        order = new
                        cur = nc
                        improved = True
        return order

    def order_2opt(groups, order):
        """2-opt refinement of a pipeline ordering: reverse segments of the path to reduce
        the total consecutive 8MB activation-transfer cost (a lower bound on the true
        pipeline cost). Pure Python, O(pp^3) per pass, pp is small."""
        pp_ = len(order)
        if pp_ <= 2:
            return list(order)
        dist = [[0.0] * pp_ for _ in range(pp_)]
        for i in range(pp_):
            for j in range(pp_):
                if i != j:
                    dist[i][j] = min(PIPE[a][b] for a in groups[i] for b in groups[j])

        def pc(o):
            return sum(dist[o[k]][o[k + 1]] for k in range(len(o) - 1))

        order = list(order)
        cur = pc(order)
        improved = True
        while improved:
            improved = False
            for i in range(pp_ - 1):
                for j in range(i + 1, pp_):
                    new = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                    nc = pc(new)
                    if nc < cur - 1e-12:
                        order = new
                        cur = nc
                        improved = True
        return order

    def hungarian(cost):
        """Exact O(m^3) Hungarian algorithm for the square linear assignment problem
        (minimisation). Pure-Python e-maxx formulation with potentials. Returns assign
        where assign[i] = j means row i is matched to column j."""
        m = len(cost)
        if m == 0:
            return []
        if m == 1:
            return [0]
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
            if p[j] != 0:
                assign[p[j] - 1] = j - 1
        return assign

    def max_bipartite_matching(adj, n_left, n_right):
        """Hopcroft-Karp maximum bipartite matching (pure Python, stdlib only).

        adj[i] lists the right nodes adjacent to left node i. Returns (pair_u, pair_v)
        where pair_u[i] is the right node matched to left i (-1 if free) and pair_v[j]
        is the left node matched to right j. This is the feasibility oracle for the
        bottleneck (min-max) assignment: a perfect matching using only edges of cost
        <= t exists iff every node is matched at threshold t."""
        from collections import deque
        INF = float('inf')
        pair_u = [-1] * n_left
        pair_v = [-1] * n_right
        dist = [0] * n_left

        def bfs():
            q = deque()
            for u in range(n_left):
                if pair_u[u] == -1:
                    dist[u] = 0
                    q.append(u)
                else:
                    dist[u] = INF
            found = False
            while q:
                u = q.popleft()
                for v in adj[u]:
                    pu = pair_v[v]
                    if pu == -1:
                        found = True
                    elif dist[pu] == INF:
                        dist[pu] = dist[u] + 1
                        q.append(pu)
            return found

        def dfs(u):
            for v in adj[u]:
                pu = pair_v[v]
                if pu == -1 or (dist[pu] == dist[u] + 1 and dfs(pu)):
                    pair_u[u] = v
                    pair_v[v] = u
                    return True
            dist[u] = INF
            return False

        while bfs():
            for u in range(n_left):
                if pair_u[u] == -1:
                    dfs(u)
        return pair_u, pair_v

    def bottleneck_assignment(cost, n_left=None, n_right=None):
        """Exact linear bottleneck (min-max) assignment by threshold search + maximum
        bipartite matching (Lawler's algorithm). Binary-search the sorted distinct edge
        costs; at each candidate threshold build a 0/1 bipartite graph containing only
        edges of cost <= threshold and test for a perfect matching with Hopcroft-Karp.
        The smallest feasible threshold yields the assignment that minimises the MAXIMUM
        edge cost -- the correct objective when the simulator's per-micro-batch time is
        bounded by the slowest adjacent link, where the sum-minimising Hungarian solution
        can be arbitrarily bad. Returns assign[i] = j, or None when no perfect matching
        exists (the caller then falls back to the sum-based Hungarian match)."""
        if n_left is None:
            n_left = len(cost)
        if n_right is None:
            n_right = len(cost[0]) if cost else 0
        if n_left == 0 or n_right == 0:
            return []
        if n_left != n_right:
            return None
        vals = sorted({cost[i][j] for i in range(n_left) for j in range(n_right)})
        lo, hi = 0, len(vals) - 1
        best_v = None
        while lo <= hi:
            mid = (lo + hi) // 2
            thr = vals[mid]
            adj = [[j for j in range(n_right) if cost[i][j] <= thr]
                   for i in range(n_left)]
            _pu, pv = max_bipartite_matching(adj, n_left, n_right)
            if all(pv[j] != -1 for j in range(n_right)):
                best_v = pv
                hi = mid - 1
            else:
                lo = mid + 1
        if best_v is None:
            return None
        assign = [-1] * n_left
        for j in range(n_right):
            if best_v[j] != -1:
                assign[best_v[j]] = j
        return assign

    def chain_align(groups, order=None, hub_mode='minimax', align_mode='sum'):
        if order is None:
            order = order_groups(groups)
        ordered = [groups[i] for i in order]

        # Choose the best DP hub for each group as replica 0. Two modes: 'minimax'
        # minimises the worst DP link from the hub (bounds gradient-sync latency),
        # 'minsum' minimises the total DP link cost. Because the exact replica matching
        # below makes the two modes genuinely different placements, trying both yields
        # extra diverse seeds at zero additional cost_fn cost.
        hubs = []
        rest = []
        for group in ordered:
            if len(group) == 1:
                hubs.append(group[0])
                rest.append([])
            else:
                if hub_mode == 'minsum':
                    hub = min(group, key=lambda g: sum(DP[g][o] for o in group if o != g))
                else:
                    hub = min(group, key=lambda g: max(DP[g][o] for o in group if o != g))
                hubs.append(hub)
                rest.append([g for g in group if g != hub])

        # Align remaining replicas with an EXACT bipartite matching on PIPE costs.
        # Replica r of stage s-1 must be matched to a distinct GPU of stage s so that
        # the total 8MB activation-link cost is minimised. This is a square linear
        # assignment problem solved exactly by the Hungarian algorithm (O(dp^3)); it
        # strictly dominates greedy matching for dp >= 3 (dp=2 reduces to the same
        # answer, so there is no regression).
        if dp > 1:
            g0_rest = sorted(rest[0], key=lambda g: sum(PIPE[g][o] for o in rest[0] if o != g))
        else:
            g0_rest = []
        assignments_rest = [g0_rest]
        for s in range(1, pp):
            prev = assignments_rest[-1]
            cur = rest[s]
            if not cur or not prev:
                assignments_rest.append([])
                continue
            k = len(cur)
            cost_m = [[0.0] * k for _ in range(k)]
            for r in range(k):
                pr = prev[r] if r < len(prev) else None
                for g in range(k):
                    cost_m[r][g] = PIPE[pr][cur[g]] if pr is not None else 1e9
            # Bottleneck (min-max) alignment via threshold search + maximum bipartite
            # matching minimises the slowest consecutive-stage activation link; the
            # sum-minimising Hungarian match minimises the total activation cost. The
            # bottleneck objective is the one the simulator actually bounds on, so it
            # is tried first and falls back to the sum match only when no perfect
            # matching exists (never, for a complete cost matrix).
            match = None
            if align_mode == 'bottleneck':
                match = bottleneck_assignment(cost_m, k, k)
            if match is None:
                match = hungarian(cost_m)
            assign = [cur[match[r]] for r in range(k)]
            assignments_rest.append(assign)

        rm = [0] * n
        for s in range(pp):
            rm[hubs[s]] = s  # replica 0
            for r, gpu in enumerate(assignments_rest[s]):
                rm[gpu] = (r + 1) * pp + s
        return rm

    def full_assignment_seed(template_rm, align_mode='sum'):
        """Global GPU-to-slot assignment via the Hungarian algorithm on a linearised cost.

        Each GPU i is assigned to a slot (s, r); the cost combines the DP-sync cost to the
        stage hub (weighted for r == 0, where i would become the hub) and the pipeline
        activation cost to the neighbouring stages. The template placement fixes the hubs
        and the neighbouring-stage GPUs, so the cost becomes a linear n x n assignment
        problem solved exactly in O(n^3). The result is only a seed -- the refinement phase
        always improves it with further cost_fn evaluations."""
        inv = [0] * n
        for g in range(n):
            inv[template_rm[g]] = g
        hubs = [inv[s] for s in range(pp)]
        members = [[] for _ in range(pp)]
        for g in range(n):
            members[template_rm[g] % pp].append(g)
        cost_m = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for s in range(pp):
                hub = hubs[s]
                hub_cost = sum(DP[i][j] for j in members[s] if j != i)
                for r in range(dp):
                    slot = s * dp + r
                    if r == 0:
                        cost_m[i][slot] = hub_cost
                    else:
                        c = DP[i][hub]
                        if s > 0:
                            c += PIPE[i][inv[r * pp + (s - 1)]]
                        if s + 1 < pp:
                            c += PIPE[i][inv[r * pp + (s + 1)]]
                        cost_m[i][slot] = c
        match = None
        if align_mode == 'bottleneck':
            match = bottleneck_assignment(cost_m, n, n)
        if match is None:
            match = hungarian(cost_m)
        rm = [0] * n
        for i in range(n):
            slot = match[i]
            s = slot // dp
            r = slot % dp
            rm[i] = r * pp + s
        return rm

    # Evaluate candidates (bottleneck, spectral, 2-opt, nearest-neighbour orderings).
    # Keep every evaluated placement in seed_pool so refinement can restart from diverse
    # structure-aware building blocks, not just the single best one. Each ordering is
    # combined with both hub-selection modes (minimax / minsum) because the exact replica
    # matching makes the two modes genuinely different placements at no extra cost_fn cost.
    seed_pool = []
    eval_limit = max(1, min(len(groupings) * 12, budget // 3))
    count = 0
    # The simulator bounds every micro-batch by the slowest adjacent pipeline link, so
    # the correct replica-alignment objective is the MAXIMUM 8MB activation-link cost,
    # not the sum. For dp > 1 we therefore try the exact bottleneck (min-max) alignment
    # first -- solved by threshold search over the sorted distinct link costs plus a
    # maximum bipartite matching feasibility test (Lawler's algorithm) -- and the
    # sum-minimising Hungarian alignment second. For dp == 1 there is no replica
    # alignment so the two objectives coincide and only the sum mode is used.
    align_modes = ('bottleneck', 'sum') if dp > 1 else ('sum',)
    for groups in groupings:
        o_nn = order_groups(groups)
        o_bn = order_groups_bottleneck(groups)
        o_spec = order_groups_spectral(groups)
        o_2opt = order_2opt(groups, o_nn)
        o_bn2 = order_2opt(groups, o_bn)
        # Evaluate the most promising orderings first (bottleneck + spectral + 2-opt),
        # then the nearest-neighbour path. 2-opt refinements of both the nearest-neighbour
        # and bottleneck paths give extra diversity at zero cost_fn cost (orderings are
        # computed from the network matrices alone).
        o_bn3 = order_2opt_bottleneck(groups, o_bn)
        for order in (o_bn, o_bn3, o_bn2, o_spec, o_2opt, o_nn, list(reversed(o_nn))):
            for hub_mode in ('minimax', 'minsum'):
                for align_mode in align_modes:
                    if count >= eval_limit or calls >= budget:
                        break
                    rm = chain_align(groups, order=order, hub_mode=hub_mode,
                                     align_mode=align_mode)
                    c = cost(rm)
                    seed_pool.append((c, list(rm)))
                    count += 1
                if count >= eval_limit or calls >= budget:
                    break
            if count >= eval_limit or calls >= budget:
                break
        if count >= eval_limit or calls >= budget:
            break

    # Bottleneck-aligned seeds (additive to the sum-based seeds above). For dp >= 2 the
    # replica alignment can target either the SUM of consecutive-stage activation links
    # (Hungarian) or their MAXIMUM (threshold search + maximum bipartite matching). The
    # simulator bounds every micro-batch by the slowest adjacent link, so the bottleneck
    # alignment is the correct objective for bottleneck-limited topologies. These seeds
    # are only generated when dp > 1 (for dp == 1 there is no replica alignment and the
    # two objectives coincide, so the seeds would be duplicates).
    if dp > 1:
        bn_limit = max(1, min(len(groupings) * 6, budget // 10))
        bn_count = 0
        for groups in groupings:
            o_bn = order_groups_bottleneck(groups)
            o_bn2 = order_2opt(groups, o_bn)
            o_bn3 = order_2opt_bottleneck(groups, o_bn)
            o_spec = order_groups_spectral(groups)
            for order in (o_bn, o_bn3, o_bn2, o_spec):
                for hub_mode in ('minimax', 'minsum'):
                    if bn_count >= bn_limit or calls >= budget:
                        break
                    rm = chain_align(groups, order=order, hub_mode=hub_mode,
                                     align_mode='bottleneck')
                    c = cost(rm)
                    seed_pool.append((c, list(rm)))
                    bn_count += 1
                if bn_count >= bn_limit or calls >= budget:
                    break
            if bn_count >= bn_limit or calls >= budget:
                break

    # Additional seeds: exact global GPU-to-slot assignment on a linearised cost, using
    # the best few structured seeds as templates. The Hungarian assignment itself is free
    # (no cost_fn calls), so we can afford to try a couple of templates.
    if seed_pool and calls < budget:
        templates = sorted(seed_pool, key=lambda t: t[0])[:2]
        for _tc, base in templates:
            # The global assignment is solved under both objectives: sum (Hungarian)
            # and bottleneck (threshold search + maximum bipartite matching). Only the
            # bottleneck variant is added for dp >= 2, where the two differ.
            modes = ('bottleneck', 'sum') if dp > 1 else ('sum',)
            for align_mode in modes:
                if calls >= budget:
                    break
                try:
                    rm = full_assignment_seed(base, align_mode=align_mode)
                    c = cost(rm)
                    seed_pool.append((c, list(rm)))
                except Exception:
                    pass

    # Refinement: multi-start iterated local search with structure-preserving moves.
    # For large N each GA iteration would cost n+1 evals, so spend the budget on cheap
    # 1-eval moves: uniform swaps, structure-preserving swaps (same stage -> pipeline
    # link fix, same replica -> DP group rebalance), hub re-optimisation (move a stage's
    # best hub into replica 0, targeting the dominant gradient-sync cost), and stage
    # relabel moves that reorder the pipeline without disturbing the DP groupings.
    pool = sorted(seed_pool, key=lambda t: t[0]) if seed_pool else [(best_c, list(best_rm))]
    K = max(2, min(len(pool), max(2, budget // 80)))
    starts = [list(t[1]) for t in pool[:K]]
    while len(starts) < K + 2 and calls < budget:
        rm0 = list(range(n))
        rng.shuffle(rm0)
        cost(rm0)
        starts.append(rm0)

    def make_move(base):
        """One structure-aware perturbation of a placement (stage relabel, hub move,
        uniform swap, or structure-preserving swap). Returns None if the move is a no-op."""
        new = list(base)
        roll = rng.random()
        if pp >= 2 and roll < 0.09:
            # Stage relabel: swap the labels of two pipeline stages.
            s1, s2 = rng.sample(range(pp), 2)
            for g in range(n):
                r = new[g]
                if r % pp == s1:
                    new[g] = r - s1 + s2
                elif r % pp == s2:
                    new[g] = r - s2 + s1
        elif pp >= 3 and roll < 0.17:
            # Pipeline segment reverse: reverse a contiguous range of stages (the 2-opt
            # move on the stage ordering). Explores pipeline paths that single stage
            # swaps cannot reach and directly targets the slowest adjacent link, which
            # the simulator uses to bound every micro-batch.
            s1, s2 = sorted(rng.sample(range(pp), 2))
            for g in range(n):
                s = new[g] % pp
                if s1 <= s <= s2:
                    new[g] = new[g] - s + (s1 + s2 - s)
        elif roll < 0.20:
            # Hub move: put the stage's best hub into replica 0 (the gradient-sync hub),
            # directly targeting the dominant DP cost.
            s = rng.randrange(pp)
            members = [g for g in range(n) if new[g] % pp == s]
            cur_hub = None
            for g in members:
                if new[g] // pp == 0:
                    cur_hub = g
                    break
            if len(members) >= 2 and cur_hub is not None:
                best_hub = min(members, key=lambda g: max(DP[g][o] for o in members if o != g))
                if best_hub != cur_hub:
                    new[best_hub], new[cur_hub] = new[cur_hub], new[best_hub]
                else:
                    return None
            else:
                return None
        elif pp >= 2 and roll < 0.30:
            # BOTTLENECK-REPAIR move: locate the single slowest adjacent pipeline link in
            # the current placement (the edge the simulator bounds every micro-batch by)
            # and swap one of its endpoints with the same-stage GPU that minimises the
            # resulting worst adjacent activation link. Evaluating every candidate
            # replacement (instead of picking one at random) turns this into a targeted
            # descent step on the dominant term of the predicted iteration time.
            inv = [0] * n
            for g in range(n):
                inv[new[g]] = g
            worst = None
            worst_v = -1.0
            for s in range(pp - 1):
                for r in range(dp):
                    a = inv[r * pp + s]
                    b = inv[r * pp + s + 1]
                    t = PIPE[a][b]
                    if t > worst_v:
                        worst_v = t
                        worst = (a, b, s, r)
            if worst is None:
                return None
            a, b, s, r = worst

            def bottleneck_after(sw):
                x, y = sw
                rx = new[x]
                ry = new[y]
                inv2 = list(inv)
                inv2[rx] = y
                inv2[ry] = x
                mx = 0.0
                for ss in range(pp - 1):
                    for rr in range(dp):
                        aa = inv2[rr * pp + ss]
                        bb = inv2[rr * pp + ss + 1]
                        t = PIPE[aa][bb]
                        if t > mx:
                            mx = t
                return mx

            best_swap = None
            best_score = worst_v
            for endpoint, s_ep in ((a, s), (b, s + 1)):
                members = [g for g in range(n)
                           if new[g] % pp == s_ep and g != endpoint]
                for repl in members:
                    sc = bottleneck_after((endpoint, repl))
                    if sc < best_score:
                        best_score = sc
                        best_swap = (endpoint, repl)
            if best_swap is None:
                return None
            x, y = best_swap
            new[x], new[y] = new[y], new[x]
        elif dp > 2 and roll < 0.38:
            # Replica rotation: cyclic shift of the non-hub replicas within a stage.
            # Changes the stage's incoming/outgoing pipeline links (and hence the
            # pipeline bottleneck) while keeping the DP hub fixed, so it explores a
            # different axis of the placement space than the swap moves.
            s = rng.randrange(pp)
            non_hub = [g for g in range(n) if new[g] % pp == s and new[g] // pp != 0]
            if len(non_hub) >= 2:
                ranks = sorted(new[g] for g in non_hub)
                offset = rng.randrange(1, len(ranks))
                rotated = ranks[offset:] + ranks[:offset]
                for g, r in zip(non_hub, rotated):
                    new[g] = r
            else:
                return None
        else:
            if roll < 0.62:
                x, y = rng.sample(range(n), 2)
            else:
                x = rng.randrange(n)
                rx = new[x]
                cand = [g for g in range(n) if g != x and
                        (new[g] % pp == rx % pp or new[g] // pp == rx // pp)]
                if cand:
                    y = rng.choice(cand)
                else:
                    y = rng.randrange(n)
                    while y == x:
                        y = rng.randrange(n)
            new[x], new[y] = new[y], new[x]
        return new

    rm = list(best_rm)
    c = best_c
    stale = 0
    stale_limit = max(50, budget // 8)
    sidx = 0
    iter_count = 0
    # Simulated-annealing acceptance: improving moves are always taken; worsening moves
    # are taken with probability exp(-delta / T), where T = tau * best_c decays
    # geometrically over the refinement budget. The relative temperature tau makes the
    # schedule scale-free (the absolute cost scale is unknown a priori) and lets the
    # search escape shallow local optima between restarts without ever losing the global
    # best (which cost() tracks separately).
    tau0, tau1 = 0.010, 1e-4

    def accept(c2, cur_c):
        """SA acceptance: take improving moves always; take worsening moves with
        probability exp((cur_c - c2) / T), T = tau * best_c decaying over the budget."""
        if c2 <= cur_c:
            return True
        prog = calls / float(budget) if budget > 0 else 1.0
        tau = tau0 * ((tau1 / tau0) ** prog)
        scale = best_c if 0.0 < best_c < float('inf') else 1.0
        T = tau * scale
        if T <= 1e-15:
            return False
        return rng.random() < math.exp((cur_c - c2) / T)

    while calls < budget:
        iter_count += 1
        did_batch = False
        # Surrogate-guided batch: periodically generate a large pool of candidate moves,
        # rank them all with the ridge least-squares cost surrogate (free -- no cost_fn
        # calls), and spend cost_fn only on the most promising few. This widens the
        # effective search per cost_fn call and adapts the DP-vs-pipeline weighting to
        # the true simulator. The surrogate is refit from the growing observation history.
        if (iter_count % 25 == 0 and len(history) >= NFEAT + 4
                and calls + 12 < budget):
            model = fit_surrogate()
            if model is not None:
                cands = []
                for _ in range(240):
                    cand = make_move(rm)
                    if cand is not None:
                        cands.append(cand)
                if cands:
                    cands.sort(key=lambda cc: predict(model, cc))
                    best_cand = None
                    best_cand_c = c
                    # Evaluate only the top-ranked candidates; the surrogate is fitted
                    # on the observed cost_fn values, so ranking is free and we spend
                    # the scarce cost_fn budget on the most promising moves.
                    for cand in cands[:10]:
                        if calls >= budget:
                            break
                        c2 = cost(cand)
                        if c2 < best_cand_c:
                            best_cand_c = c2
                            best_cand = cand
                    if best_cand is not None:
                        c = best_cand_c
                        rm = best_cand
                        stale = 0
                    else:
                        stale += 1
                    did_batch = True
        if not did_batch:
            new = make_move(rm)
            if new is not None:
                c2 = cost(new)
                if c2 < c:
                    c = c2
                    rm = new
                    stale = 0
                elif accept(c2, c):
                    c = c2
                    rm = new
                    stale += 1
                else:
                    stale += 1
            else:
                stale += 1
        if stale > stale_limit and starts:
            # Escape the current basin: restart from a diverse seed, perturbed a little.
            # Near the end of the budget, restart from the global best instead so the
            # final evaluations are spent polishing the best placement rather than
            # exploring fresh basins.
            if budget - calls < stale_limit:
                rm = list(best_rm)
                c = best_c
                for _ in range(max(1, n // 8)):
                    x, y = rng.sample(range(n), 2)
                    rm[x], rm[y] = rm[y], rm[x]
                c = cost(rm)
            else:
                rm = list(starts[sidx % len(starts)])
                sidx += 1
                for _ in range(max(1, n // 16)):
                    x, y = rng.sample(range(n), 2)
                    rm[x], rm[y] = rm[y], rm[x]
                c = cost(rm)
            stale = 0

    return best_rm
# EVOLVE-BLOCK-END
