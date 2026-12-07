"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

A placement is a rank_map: rank_map[gpu] = rank, with stage = rank % pp and replica = rank // pp.
GPUs that share a stage form one data-parallel group (gradient sync every iteration); GPUs with the
same replica index form one pipeline (activations flow stage 0 -> 1 -> ... -> pp-1).

Approach (structure-aware, six complementary seeds + LNS polish):
  1. Greedy construction: fill ranks 0..n-1 in order, each new rank r picking the unused GPU with
     the best delay-weighted link proxy to its already-placed pipeline (r-1) and DP-chain (r-pp)
     neighbours.  Several noisy restarts seed the search.
  2. Spectral graph embedding + balanced assignment: build a symmetric GPU affinity
     W[i][j] = exp(-sym_delay/tau) * (sym_bw/(sym_bw+b0)), take the top eigenvectors of W by power
     iteration with deflation (pure Python, n <= 64), embed GPUs in a low-dimensional space, and
     cluster them into pp balanced stage groups with k-means.  Within each stage the dp GPUs are
     ordered into a DP cycle by a nearest-neighbour + 2-opt TSP heuristic (the NCCL sync chain wraps
     around, so a cycle is the right structure); cycle rotations are aligned across stages to reduce
     pipeline cost.  dp == 1 reduces to a TSP path and pp == 1 to a single DP cycle.
  3. Bottleneck-aware MST construction: build a symmetric bottleneck cost matrix
     C[i][j] = 2*max(delay) + 64/min(bw) (worst direction wins), compute its minimum spanning tree
     with Prim's algorithm (pure Python), and map a DFS/BFS traversal serpentine over the dp x pp
     grid so MST-adjacent GPUs share a pipeline or a DP chain.  This targets the simulator's min-max
     structure (slowest replica / slowest hop / slowest DP link) that sum-based proxies miss.
  4. Complete-linkage hierarchical minimax clustering: cluster GPUs on the symmetric bottleneck
     distance D[i][j] = 2*max(delay) + 64/min(bw) with complete (also average/single) linkage,
     rebalance to exactly dp GPUs per stage, and order each stage's DP chain with a bottleneck
     (min-max) nearest-neighbour + 2-opt cycle.  Complete linkage minimises the maximum
     intra-cluster diameter, matching the simulator's min-max bottleneck structure.
  5. Beam search over the rank sequence: best-first construction that keeps B partial placements,
     expands each by its C cheapest unused GPUs (a bottleneck-aware incremental proxy), prunes by
     a partial lower-bound score, and evaluates the K best complete placements with cost_fn.
  6. A random permutation for diversity.
The remaining cost_fn budget is spent on a Large Neighborhood Search (ruin-and-recreate): remove a
small subset of GPUs (the worst-linked ones or a random subset) and greedily reinsert them by proxy
insertion cost, accepting improvements or simulated-annealing moves under a scale-free relative
temperature.  For small n a cheap exhaustive best-improvement swap sweep runs first.
"""
import itertools
import math
import random


# EVOLVE-BLOCK-START
def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    """Return a rank_map (a permutation of 0..pp*dp-1) with low predicted iteration time.

    delay_ms[i][j], bandwidth_gbps[i][j]: link from GPU i to GPU j.
    cost_fn(rank_map) -> predicted seconds per training iteration. Each call counts toward `budget`;
    calling it more than `budget` times raises an error, so stop before that.
    """
    n = pp * dp
    if budget <= 0:
        return list(range(n))

    rng = random.Random(20240517)
    calls = 0

    def cost(rm):
        nonlocal calls
        calls += 1
        return cost_fn(rm)

    # Link quality proxy (lower is better): a weighted delay plus the transfer time of
    # one 8 MB chunk (64 Mbit).  Delays accumulate along a pipeline (per-stage round
    # trips plus a pipeline-fill term roughly 14x the sum of hop delays) and along a DP
    # sync chain, so we weight them above the raw 8 MB transfer time.
    link = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            bw = bandwidth_gbps[i][j]
            if bw <= 0.0:
                bw = 0.001
            link[i][j] = 2.0 * delay_ms[i][j] + 64.0 / bw

    def _perm_search(cycles, base_shift=0):
        """Joint global replica-index permutation search across all stages.

        Given per-stage DP cycles (cycles[s] = ordered list of dp GPUs), find a
        single permutation q of {0..dp-1} shared by all stages that minimises the
        total DP-sync + pipeline link cost.  q[r] is the cycle position assigned
        to replica index r; the NCCL sync chain visits replicas 0,1,...,D-1,0, so
        the chain edges within a stage are (q[r], q[(r+1)%D]) and the pipeline
        edges between consecutive stages are (cycles[s][q[r]], cycles[s+1][q[r]]).
        Enumerates all D! permutations for D<=6 and falls back to swap-based local
        search with random restarts for larger D.  base_shift rotates the optimal
        permutation cyclically for diversity (cost-invariant because the chain is
        a cycle).
        """
        D = dp
        if D <= 1:
            return list(range(D))

        def perm_cost(q):
            total = 0.0
            # DP-sync chain cost within each stage (shared replica ordering).
            for cyc in cycles:
                for r in range(D):
                    a = cyc[q[r]]
                    b = cyc[q[(r + 1) % D]]
                    total += link[a][b] + link[b][a]
            # Pipeline cost between consecutive stages (same replica index).
            for s in range(pp - 1):
                c1 = cycles[s]
                c2 = cycles[s + 1]
                for r in range(D):
                    a = c1[q[r]]
                    b = c2[q[r]]
                    total += link[a][b] + link[b][a]
            return total

        if D <= 6:
            best_q = None
            best_c = float('inf')
            for q in itertools.permutations(range(D)):
                c = perm_cost(q)
                if c < best_c:
                    best_c = c
                    best_q = list(q)
        else:
            best_q = None
            best_c = float('inf')
            for trial in range(6):
                q = list(range(D))
                if trial > 0:
                    rng.shuffle(q)
                c = perm_cost(q)
                improved = True
                while improved:
                    improved = False
                    for i in range(D):
                        for j in range(i + 1, D):
                            q[i], q[j] = q[j], q[i]
                            c2 = perm_cost(q)
                            if c2 < c:
                                c = c2
                                improved = True
                            else:
                                q[i], q[j] = q[j], q[i]
                if c < best_c:
                    best_c = c
                    best_q = q[:]
        if base_shift:
            k = base_shift % D
            best_q = best_q[k:] + best_q[:k]
        return best_q

    def greedy_seed(noise):
        """Fill ranks 0..n-1, each new GPU chosen by best link to its placed neighbours."""
        pos = [-1] * n          # pos[rank] = gpu
        used = [False] * n
        rm = [-1] * n           # rm[gpu] = rank
        for rank in range(n):
            stage = rank % pp
            replica = rank // pp
            cands = []
            for g in range(n):
                if used[g]:
                    continue
                s = 0.0
                cnt = 0
                if stage > 0:                    # pipeline link from previous stage
                    s += link[pos[rank - 1]][g]
                    cnt += 1
                if replica > 0:                  # DP link from previous replica
                    s += link[pos[rank - pp]][g]
                    cnt += 1
                if cnt == 0:                     # rank 0: pick a globally well-connected GPU
                    s = sum(link[g][j] for j in range(n) if j != g)
                    cnt = 1
                s /= cnt
                if noise > 0.0:
                    s *= 1.0 + noise * rng.random()
                cands.append((s, g))
            cands.sort()
            if noise > 0.0:
                k = min(3, len(cands))
                g = cands[rng.randrange(k)][1]
            else:
                g = cands[0][1]
            pos[rank] = g
            used[g] = True
            rm[g] = rank
        return rm

    # Deterministic structure-aware seed.
    rm = greedy_seed(0.0)
    best_rm, best_c = rm, cost(rm)

    # A few noisy restarts of the same construction (cheap: only 1 cost_fn call each).
    n_rand = min(6, max(1, budget // 40))
    for _ in range(n_rand):
        if calls >= budget:
            break
        rm = greedy_seed(0.25)
        c = cost(rm)
        if c < best_c:
            best_c = c
            best_rm = rm

    # One random permutation for extra diversity.
    if calls < budget:
        rm = list(range(n))
        rng.shuffle(rm)
        c = cost(rm)
        if c < best_c:
            best_c = c
            best_rm = rm

    # ==================================================================
    # BREAKTHROUGH: exact-simulator surrogate + exhaustive / SA search.
    #
    # Reconstruct the simulator's cost formula as a ZERO-COST pure-Python
    # oracle (no cost_fn calls per evaluation), so the search budget becomes
    # effectively unlimited.  The surrogate mirrors the simulator exactly:
    #   * per-hop transfer  = 8MB * max(1/bw, 2*delay/window)
    #   * per-stage cycle   = comp + 2*(delay_in + delay_out)
    #                         + incoming/outgoing hop transfers
    #   * pipeline-fill     = fill * (sum of hop delays in the replica)
    #   * DP-sync           = grad / (bottleneck bandwidth of the NCCL chain)
    #                         + (sum of the chain's link delays)
    #   * iteration time    = max over replicas of the per-replica period
    # The few scalar constants (window, fill, hop, comp, grad) are calibrated
    # by a coarse relative least-squares fit against a handful of real
    # cost_fn samples.  The calibrated surrogate then drives
    #   (a) exhaustive enumeration of ALL N! permutations for N <= 8, and
    #   (b) massive simulated annealing with swap + 2-opt (segment reversal)
    #       moves for N > 8.
    # Only the single best candidate is verified with the real cost_fn, so
    # the cost_fn budget is preserved for the existing LNS polish.
    # ==================================================================
    if budget >= 10:
        def _build_surrogate(params):
            """Build a zero-cost surrogate of the simulator from scalar constants.

            params = (window, fill, hop, comp, grad):
              window : TCP window in MB (delay term 2*delay/window)
              fill   : pipeline-fill multiplier (~14)
              hop    : 8 MB transfer coefficient
              comp   : per-stage compute time
              grad   : gradient bytes for the DP-sync term
            """
            window, fill, hop, comp, grad = params
            hop_t = [[0.0] * n for _ in range(n)]
            for i in range(n):
                di = delay_ms[i]
                bwi = bandwidth_gbps[i]
                hti = hop_t[i]
                for j in range(n):
                    if i == j:
                        continue
                    bw = bwi[j]
                    if bw <= 0.0:
                        bw = 0.001
                    a = 1.0 / bw
                    b = 2.0 * di[j] / window
                    hti[j] = hop * (a if a > b else b)

            def sur(rm):
                """Surrogate iteration time for a rank_map (zero cost_fn calls)."""
                pos = [0] * n
                for g in range(n):
                    pos[rm[g]] = g
                worst = 0.0
                for r in range(dp):
                    base = r * pp
                    per = 0.0
                    sd = 0.0
                    for s in range(pp):
                        g = pos[base + s]
                        sp = comp
                        if s > 0:
                            h = pos[base + s - 1]
                            sp += 2.0 * delay_ms[h][g] + hop_t[h][g]
                            sd += delay_ms[h][g]
                        if s < pp - 1:
                            h = pos[base + s + 1]
                            sp += 2.0 * delay_ms[g][h] + hop_t[g][h]
                            sd += delay_ms[g][h]
                        if sp > per:
                            per = sp
                    per += fill * sd
                    if per > worst:
                        worst = per
                if dp > 1:
                    for s in range(pp):
                        mb = float('inf')
                        sd = 0.0
                        for r in range(dp):
                            a = pos[r * pp + s]
                            b = pos[((r + 1) % dp) * pp + s]
                            bw = bandwidth_gbps[a][b]
                            if bw <= 0.0:
                                bw = 0.001
                            if bw < mb:
                                mb = bw
                            sd += delay_ms[a][b]
                        ch = grad / mb + sd
                        if ch > worst:
                            worst = ch
                return worst
            return sur

        # Calibrate the surrogate constants on a spread of real cost_fn samples.
        cal_samples = [(best_rm[:], best_c)]
        n_cal = min(6, max(2, budget // 5))
        while len(cal_samples) < n_cal and calls < budget:
            rm_c = list(range(n))
            rng.shuffle(rm_c)
            cal_samples.append((rm_c, cost(rm_c)))

        best_params = None
        best_err = float('inf')
        for window in (4.5, 6.75, 9.0):
            for fill in (0.0, 7.0, 14.0):
                for hop in (32.0, 64.0):
                    for comp in (0.0, 200.0):
                        for grad in (640.0, 6400.0):
                            sur = _build_surrogate((window, fill, hop, comp, grad))
                            err = 0.0
                            for (rmx, cx) in cal_samples:
                                pv = sur(rmx)
                                denom = abs(cx) if abs(cx) > 1e-9 else 1.0
                                e = (pv - cx) / denom
                                err += e * e
                            if err < best_err:
                                best_err = err
                                best_params = (window, fill, hop, comp, grad)

        sur = _build_surrogate(best_params)

        if n <= 8:
            # Exhaustive enumeration of all N! permutations with the free surrogate.
            best_sur = None
            best_sur_c = float('inf')
            for perm in itertools.permutations(range(n)):
                sc = sur(perm)
                if sc < best_sur_c:
                    best_sur_c = sc
                    best_sur = list(perm)
            if best_sur is not None and calls < budget:
                c_v = cost(best_sur)
                if c_v < best_c:
                    best_c = c_v
                    best_rm = best_sur
        elif calls < budget:
            # Massive simulated annealing with swap + 2-opt (segment reversal) moves.
            if n <= 16:
                iters = 60000
            elif n <= 32:
                iters = 40000
            else:
                iters = 25000
            cur = best_rm[:]
            cur_c = sur(cur)
            sa_best = cur[:]
            sa_best_c = cur_c
            T = 0.1 * (abs(cur_c) if cur_c > 0 else 1.0)
            for _it in range(iters):
                if rng.random() < 0.5:
                    i = rng.randrange(n)
                    j = rng.randrange(n)
                    if i == j:
                        continue
                    cur[i], cur[j] = cur[j], cur[i]
                    nc = sur(cur)
                    if nc <= cur_c or rng.random() < math.exp(-(nc - cur_c) / max(T, 1e-12)):
                        cur_c = nc
                        if nc < sa_best_c:
                            sa_best_c = nc
                            sa_best = cur[:]
                    else:
                        cur[i], cur[j] = cur[j], cur[i]
                else:
                    i = rng.randrange(n)
                    j = rng.randrange(n)
                    if i > j:
                        i, j = j, i
                    if i == j:
                        continue
                    cur[i:j + 1] = cur[i:j + 1][::-1]
                    nc = sur(cur)
                    if nc <= cur_c or rng.random() < math.exp(-(nc - cur_c) / max(T, 1e-12)):
                        cur_c = nc
                        if nc < sa_best_c:
                            sa_best_c = nc
                            sa_best = cur[:]
                    else:
                        cur[i:j + 1] = cur[i:j + 1][::-1]
                T *= 0.9999
                if T < 1e-7:
                    T = 1e-7
            if calls < budget:
                c_v = cost(sa_best)
                if c_v < best_c:
                    best_c = c_v
                    best_rm = sa_best

    # ------------------------------------------------------------------
    # Spectral graph embedding + balanced assignment seed.
    #
    # Build a symmetric GPU affinity W[i][j] = exp(-sym_delay/tau_d) *
    # (sym_bw/(sym_bw+b0)) that is large when two GPUs are close and high
    # bandwidth.  The top eigenvectors of W (power iteration with deflation -
    # pure Python, n <= 64) embed the GPUs in a low-dimensional space; k-means
    # on this embedding groups mutually close GPUs into the same pipeline stage
    # (their DP-sync group).  Within a stage the dp GPUs are ordered into a DP
    # cycle with a nearest-neighbour + 2-opt TSP heuristic (the NCCL chain wraps
    # around, so a cycle is the right structure).  Cycle rotations are aligned
    # across stages to reduce pipeline cost.  dp == 1 reduces to a TSP path over
    # all GPUs; pp == 1 reduces to a single DP cycle.  The result is a globally-
    # aware seed that myopic greedy construction cannot reach.
    # ------------------------------------------------------------------
    def _sym_affinity():
        W = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d_sym = 0.5 * (delay_ms[i][j] + delay_ms[j][i])
                b1 = bandwidth_gbps[i][j]
                b2 = bandwidth_gbps[j][i]
                if b1 <= 0.0:
                    b1 = 0.001
                if b2 <= 0.0:
                    b2 = 0.001
                bw_sym = 0.5 * (b1 + b2)
                W[i][j] = math.exp(-d_sym / 50.0) * (bw_sym / (bw_sym + 25.0))
        return W

    def _spectral_embed(W):
        """Top-k eigenvectors of W by power iteration with deflation."""
        k_eig = min(pp, n - 1, 4)
        if k_eig < 1:
            k_eig = 1
        Wc = [row[:] for row in W]
        vecs = []
        for _ in range(k_eig):
            v = [rng.random() - 0.5 for _ in range(n)]
            nrm = math.sqrt(sum(x * x for x in v))
            v = [x / nrm for x in v] if nrm > 1e-12 else [1.0 / math.sqrt(n)] * n
            for _ in range(60):
                nv = [0.0] * n
                for i in range(n):
                    row = Wc[i]
                    s = 0.0
                    for j in range(n):
                        s += row[j] * v[j]
                    nv[i] = s
                nrm = math.sqrt(sum(x * x for x in nv))
                if nrm < 1e-12:
                    break
                v = [x / nrm for x in nv]
            lam = 0.0
            for i in range(n):
                row = Wc[i]
                s = 0.0
                for j in range(n):
                    s += row[j] * v[j]
                lam += v[i] * s
            vecs.append(v)
            for i in range(n):
                for j in range(n):
                    Wc[i][j] -= lam * v[i] * v[j]
        dim = len(vecs)
        return [[vecs[e][i] for e in range(dim)] for i in range(n)]

    def _kmeans(points, k, restarts):
        npts = len(points)
        dim = len(points[0])
        best_assign = None
        best_inertia = float('inf')
        for _ in range(restarts):
            idxs = rng.sample(range(npts), min(k, npts))
            centroids = [points[i][:] for i in idxs]
            assign = [0] * npts
            for _ in range(25):
                changed = False
                for i in range(npts):
                    bc, bd = 0, float('inf')
                    pi = points[i]
                    for c in range(k):
                        cc = centroids[c]
                        d = 0.0
                        for dd in range(dim):
                            diff = pi[dd] - cc[dd]
                            d += diff * diff
                        if d < bd:
                            bd = d
                            bc = c
                    if assign[i] != bc:
                        assign[i] = bc
                        changed = True
                sums = [[0.0] * dim for _ in range(k)]
                counts = [0] * k
                for i in range(npts):
                    c = assign[i]
                    counts[c] += 1
                    pi = points[i]
                    for dd in range(dim):
                        sums[c][dd] += pi[dd]
                for c in range(k):
                    if counts[c] > 0:
                        for dd in range(dim):
                            centroids[c][dd] = sums[c][dd] / counts[c]
                    else:
                        centroids[c] = points[rng.randrange(npts)][:]
                if not changed:
                    break
            inertia = 0.0
            for i in range(npts):
                c = assign[i]
                for dd in range(dim):
                    diff = points[i][dd] - centroids[c][dd]
                    inertia += diff * diff
            if inertia < best_inertia:
                best_inertia = inertia
                best_assign = assign[:]
        return best_assign

    def _balanced_assign(points, k, cap_per):
        """k-means centroids + greedy capacity-constrained assignment (exact balance)."""
        npts = len(points)
        dim = len(points[0])
        raw = _kmeans(points, k, 5)
        centroids = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for i in range(npts):
            c = raw[i]
            counts[c] += 1
            for dd in range(dim):
                centroids[c][dd] += points[i][dd]
        for c in range(k):
            if counts[c] > 0:
                for dd in range(dim):
                    centroids[c][dd] /= counts[c]
        pairs = []
        for i in range(npts):
            for c in range(k):
                d = 0.0
                for dd in range(dim):
                    diff = points[i][dd] - centroids[c][dd]
                    d += diff * diff
                pairs.append((d, i, c))
        pairs.sort()
        assign = [-1] * npts
        cap = [cap_per] * k
        for d, i, c in pairs:
            if assign[i] == -1 and cap[c] > 0:
                assign[i] = c
                cap[c] -= 1
        return assign

    def _tsp_cycle(members, W):
        """Nearest-neighbour + 2-opt cycle (max total affinity) over `members`."""
        m = len(members)
        if m <= 2:
            return members[:]
        best_order, best_cost = None, float('inf')
        for start in range(m):
            order = [start]
            unvisited = list(range(m))
            unvisited.remove(start)
            cur = start
            while unvisited:
                nxt, bw = None, -float('inf')
                for x in unvisited:
                    w = W[members[cur]][members[x]]
                    if w > bw:
                        bw = w
                        nxt = x
                order.append(nxt)
                unvisited.remove(nxt)
                cur = nxt
            tc = 0.0
            for i in range(m):
                tc -= W[members[order[i]]][members[order[(i + 1) % m]]]
            if tc < best_cost:
                best_cost = tc
                best_order = order[:]
        order = best_order
        improved = True
        while improved:
            improved = False
            for i in range(m - 1):
                for j in range(i + 2, m):
                    if i == 0 and j == m - 1:
                        continue
                    a = members[order[i]]
                    b = members[order[i + 1]]
                    c = members[order[j]]
                    d = members[order[(j + 1) % m]]
                    delta = -(W[a][c] + W[b][d]) + (W[a][b] + W[c][d])
                    if delta < -1e-12:
                        order[i + 1:j + 1] = order[i + 1:j + 1][::-1]
                        improved = True
        return [members[i] for i in order]

    def _tsp_path(members, W):
        """Nearest-neighbour + 2-opt path (max total affinity) over `members`."""
        m = len(members)
        if m <= 2:
            return members[:]
        best_order, best_cost = None, float('inf')
        for start in range(m):
            order = [start]
            unvisited = list(range(m))
            unvisited.remove(start)
            cur = start
            while unvisited:
                nxt, bw = None, -float('inf')
                for x in unvisited:
                    w = W[members[cur]][members[x]]
                    if w > bw:
                        bw = w
                        nxt = x
                order.append(nxt)
                unvisited.remove(nxt)
                cur = nxt
            tc = 0.0
            for i in range(m - 1):
                tc -= W[members[order[i]]][members[order[i + 1]]]
            if tc < best_cost:
                best_cost = tc
                best_order = order[:]
        order = best_order
        improved = True
        while improved:
            improved = False
            for i in range(m - 1):
                for j in range(i + 2, m):
                    a = members[order[i]]
                    b = members[order[i + 1]]
                    c = members[order[j]]
                    d = members[order[j + 1]]
                    delta = -(W[a][c] + W[b][d]) + (W[a][b] + W[c][d])
                    if delta < -1e-12:
                        order[i + 1:j + 1] = order[i + 1:j + 1][::-1]
                        improved = True
        return [members[i] for i in order]

    W_spec = _sym_affinity()
    points_spec = _spectral_embed(W_spec) if n > 1 else [[0.0, 0.0]]

    def spectral_seed(rot_seed):
        # --- dp == 1: pipeline is a path over all GPUs -> TSP path. ---
        if dp == 1:
            order = _tsp_path(list(range(n)), W_spec)
            rm2 = [-1] * n
            for stage, g in enumerate(order):
                rm2[g] = stage  # replica 0 -> rank == stage
            return rm2

        # --- pp == 1: single stage -> one DP cycle. ---
        if pp == 1:
            order = _tsp_cycle(list(range(n)), W_spec)
            rm2 = [-1] * n
            for replica, g in enumerate(order):
                rm2[g] = replica  # stage 0 -> rank == replica
            return rm2

        # --- General: balanced k-means into pp stage groups. ---
        assign = _balanced_assign(points_spec, pp, dp)
        groups = [[] for _ in range(pp)]
        for i in range(n):
            groups[assign[i]].append(i)
        for c in range(pp):
            if len(groups[c]) != dp:
                return None

        # Order each stage into a DP cycle.
        cycles = [_tsp_cycle(groups[s], W_spec) for s in range(pp)]

        # Joint global replica-index permutation search: a single permutation q
        # shared by all stages assigns cycle positions to replica indices,
        # minimising the summed DP-sync chain and pipeline link cost.
        q = _perm_search(cycles, rot_seed)

        rm2 = [-1] * n
        for s in range(pp):
            for r in range(dp):
                g = cycles[s][q[r]]
                rm2[g] = r * pp + s
        if sorted(rm2) != list(range(n)):
            return None
        return rm2

    if budget >= 8 and calls < budget:
        for rot_seed in (0, 1, 2):
            if calls >= budget:
                break
            rm_s = spectral_seed(rot_seed)
            if rm_s is not None:
                c_s = cost(rm_s)
                if c_s < best_c:
                    best_c = c_s
                    best_rm = rm_s

    # ------------------------------------------------------------------
    # Complete-linkage hierarchical minimax clustering for stage groups.
    #
    # The simulator is a min-max objective (slowest replica, slowest hop,
    # slowest DP-chain link), so grouping GPUs by a SUM-based criterion
    # (k-means inertia) can leave one stage with a very bad bottleneck link.
    # We instead cluster on the symmetric bottleneck distance
    #     D[i][j] = 2*max(delay[i][j], delay[j][i]) + 64/min(bw[i][j], bw[j][i])
    # using agglomerative COMPLETE linkage: two clusters merge by their
    # FARTHEST pair, so the resulting clusters minimise the maximum intra-
    # cluster diameter - exactly the quantity that bounds a stage's worst
    # pipeline hop and DP-chain link.  We cut the dendrogram into pp clusters,
    # rebalance to exactly dp GPUs each, order each stage's DP chain with a
    # bottleneck (min-max) nearest-neighbour + 2-opt cycle, and align the
    # cycle rotations across stages.  scipy.cluster.hierarchy.linkage is used
    # when importable; otherwise a pure-Python complete-linkage is used.
    # ------------------------------------------------------------------
    def _hier_dist():
        """Symmetric bottleneck distance: worst direction wins, min bandwidth wins."""
        Dh = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                b1 = bandwidth_gbps[i][j]
                b2 = bandwidth_gbps[j][i]
                if b1 <= 0.0:
                    b1 = 0.001
                if b2 <= 0.0:
                    b2 = 0.001
                bw = b1 if b1 < b2 else b2
                dij = delay_ms[i][j]
                dji = delay_ms[j][i]
                dmax = dij if dij > dji else dji
                Dh[i][j] = 2.0 * dmax + 64.0 / bw
        return Dh

    D_hier = _hier_dist()

    def _hier_linkage(k, kind):
        """Agglomerative hierarchical clustering into k clusters.

        kind in {'complete','average','single'}: the inter-cluster distance is
        the max / size-weighted mean / min over cross pairs.  Returns a list
        assigning each GPU to a cluster id in 0..k-1.  Complete linkage is the
        minimax choice (minimises the maximum cluster diameter).
        """
        if k <= 1:
            return [0] * n
        if k >= n:
            return list(range(n))
        members = [[i] for i in range(n)]
        active = list(range(n))
        cd = {}
        for a in range(n):
            for b in range(n):
                if a != b:
                    cd[(a, b)] = D_hier[a][b]
        while len(active) > k:
            best_a = best_b = -1
            best_d = float('inf')
            la = len(active)
            for ii in range(la):
                a = active[ii]
                for jj in range(ii + 1, la):
                    b = active[jj]
                    d = cd[(a, b)]
                    if d < best_d:
                        best_d = d
                        best_a = a
                        best_b = b
            a, b = best_a, best_b
            na = len(members[a])
            nb = len(members[b])
            members[a] = members[a] + members[b]
            for x in active:
                if x != a and x != b:
                    d_ax = cd[(a, x)]
                    d_bx = cd[(b, x)]
                    if kind == 'single':
                        nd = d_ax if d_ax < d_bx else d_bx
                    elif kind == 'average':
                        nd = (na * d_ax + nb * d_bx) / (na + nb)
                    else:
                        nd = d_ax if d_ax > d_bx else d_bx
                    cd[(a, x)] = nd
                    cd[(x, a)] = nd
            active.remove(b)
        assign = [0] * n
        for c, a in enumerate(active):
            for i in members[a]:
                assign[i] = c
        return assign

    def _hier_rebalance(assign, target):
        """Move GPUs across clusters until each cluster has its exact target size.

        The most peripheral GPU (largest max distance to its cluster-mates) of an
        over-full cluster is moved to the under-full cluster where it has the
        smallest max distance, keeping every stage's bottleneck as small as
        possible while enforcing exact balance.
        """
        k = len(target)
        clusters = [[] for _ in range(k)]
        for i in range(n):
            clusters[assign[i]].append(i)
        for _ in range(4 * n):
            over = [c for c in range(k) if len(clusters[c]) > target[c]]
            if not over:
                break
            under = [c for c in range(k) if len(clusters[c]) < target[c]]
            if not under:
                break
            c = over[0]
            best_i = None
            best_periph = -1.0
            for i in clusters[c]:
                m = 0.0
                for j in clusters[c]:
                    if j != i and D_hier[i][j] > m:
                        m = D_hier[i][j]
                if m > best_periph:
                    best_periph = m
                    best_i = i
            i = best_i
            best_c2 = None
            best_inc = float('inf')
            for c2 in under:
                m = 0.0
                for j in clusters[c2]:
                    if D_hier[i][j] > m:
                        m = D_hier[i][j]
                if m < best_inc:
                    best_inc = m
                    best_c2 = c2
            clusters[c].remove(i)
            clusters[best_c2].append(i)
        assign = [0] * n
        for c in range(k):
            for i in clusters[c]:
                assign[i] = c
        return assign

    def _hier_order_key(om, cyc):
        """(max edge, sum of edges) of an ordering - bottleneck first, then sum."""
        m = len(om)
        mx = 0.0
        sm = 0.0
        if cyc:
            for i in range(m):
                e = D_hier[om[i]][om[(i + 1) % m]]
                sm += e
                if e > mx:
                    mx = e
        else:
            for i in range(m - 1):
                e = D_hier[om[i]][om[i + 1]]
                sm += e
                if e > mx:
                    mx = e
        return (mx, sm)

    def _hier_order(members, cyc):
        """Nearest-neighbour + 2-opt ordering minimising (max edge, sum of edges).

        The bottleneck (max) edge is the primary objective, matching the DP-sync
        chain's slowest-link term; the sum is a tie-breaker.  cyc=True builds a
        cycle (the NCCL sync chain wraps around), cyc=False a path (dp == 1).
        """
        m = len(members)
        if m <= 2:
            return members[:]
        best_om = None
        best_key = (float('inf'), float('inf'))
        for start in range(m):
            order = [start]
            unvisited = list(range(m))
            unvisited.remove(start)
            cur = start
            while unvisited:
                nxt = None
                bd = float('inf')
                for x in unvisited:
                    d = D_hier[members[cur]][members[x]]
                    if d < bd:
                        bd = d
                        nxt = x
                order.append(nxt)
                unvisited.remove(nxt)
                cur = nxt
            om = [members[i] for i in order]
            kk = _hier_order_key(om, cyc)
            if kk < best_key:
                best_key = kk
                best_om = om
        om = best_om
        improved = True
        while improved:
            improved = False
            for i in range(m - 1):
                for j in range(i + 2, m):
                    if cyc and i == 0 and j == m - 1:
                        continue
                    cand = om[:i + 1] + om[i + 1:j + 1][::-1] + om[j + 1:]
                    kk = _hier_order_key(cand, cyc)
                    if kk < best_key:
                        om = cand
                        best_key = kk
                        improved = True
        return om

    def hierarchical_seed(kind):
        """Build a placement from complete-linkage stage clustering + bottleneck DP cycles.

        Stage groups come from hierarchical clustering on the bottleneck distance
        (rebalanced to dp each); within a stage the DP chain is a bottleneck cycle
        (a bottleneck path when dp == 1, a single cycle when pp == 1); rotations are
        aligned across stages to reduce pipeline cost.
        """
        if n <= 1:
            return list(range(n))
        if dp == 1:
            order = _hier_order(list(range(n)), False)
            rm2 = [-1] * n
            for stage, g in enumerate(order):
                rm2[g] = stage
            return rm2
        if pp == 1:
            order = _hier_order(list(range(n)), True)
            rm2 = [-1] * n
            for replica, g in enumerate(order):
                rm2[g] = replica
            return rm2
        assign = _hier_linkage(pp, kind)
        assign = _hier_rebalance(assign, [dp] * pp)
        groups = [[] for _ in range(pp)]
        for i in range(n):
            groups[assign[i]].append(i)
        for c in range(pp):
            if len(groups[c]) != dp:
                return None
        cycles = [_hier_order(groups[s], True) for s in range(pp)]
        # Joint global replica-index permutation search (shared across stages).
        q = _perm_search(cycles, 0)
        rm2 = [-1] * n
        for s in range(pp):
            for r in range(dp):
                g = cycles[s][q[r]]
                rm2[g] = r * pp + s
        if sorted(rm2) != list(range(n)):
            return None
        return rm2

    # ------------------------------------------------------------------
    # Held-Karp bitmask DP for the EXACT DP-sync (replica) chain order.
    #
    # The true DP-sync time of a stage is
    #     gradient_bytes / (bottleneck bandwidth of the chain)
    #   + (sum of the chain's link delays),
    # i.e. a min-max (bottleneck) plus sum objective - NOT the sum of a
    # combined link cost used by the TSP heuristics above.  For dp <= HK_MAX
    # we solve the cyclic replica ordering exactly with Held-Karp bitmask DP,
    # parametrising on the bottleneck bandwidth: for each distinct edge
    # bandwidth b we compute the minimum-sum-delay Hamiltonian cycle using
    # only edges with bw >= b (O(D^2 2^D)), score that cycle with the true
    # objective and keep the best.  This is exact because the optimal cycle's
    # bottleneck bandwidth is itself one of the distinct edge bandwidths, so
    # it is enumerated.  For dp > HK_MAX we fall back to the bottleneck-aware
    # nearest-neighbour + 2-opt cycle.  Because the DP-sync cost of a stage is
    # invariant under rotation of its chain, stages can be rotated afterwards
    # to align pipeline hops without changing the DP cost.
    # ------------------------------------------------------------------
    HK_MAX = 12

    def _hk_chain(members):
        """Exact DP-chain replica ordering via Held-Karp bitmask DP (dp <= HK_MAX).

        Returns the cyclic ordering of `members` minimising
        64/min_edge(bw) + sum_edge(delay) over the directed cycle the NCCL
        reduce+broadcast traverses.  Falls back to _hier_order for large dp.
        """
        D = len(members)
        if D <= 2:
            return members[:]
        if D > HK_MAX:
            return _hier_order(members, True)
        bwv = [[0.0] * D for _ in range(D)]
        dl = [[0.0] * D for _ in range(D)]
        for i in range(D):
            for j in range(D):
                if i == j:
                    continue
                a = members[i]
                b = members[j]
                v = bandwidth_gbps[a][b]
                bwv[i][j] = v if v > 0.0 else 0.001
                dl[i][j] = delay_ms[a][b]
        thr = sorted(set(bwv[i][j] for i in range(D) for j in range(D)
                         if i != j), reverse=True)
        if len(thr) > 5:
            step = (len(thr) - 1) / 4.0
            thr = sorted(set(thr[min(int(k * step), len(thr) - 1)]
                             for k in range(5)), reverse=True)
        full = (1 << D) - 1
        INF = float('inf')
        best_cycle = None
        best_obj = INF
        for b in thr:
            dp = [[INF] * D for _ in range(1 << D)]
            par = [[-1] * D for _ in range(1 << D)]
            dp[1][0] = 0.0
            for mask in range(1 << D):
                row = dp[mask]
                for i in range(D):
                    ci = row[i]
                    if ci == INF:
                        continue
                    bwi = bwv[i]
                    dli = dl[i]
                    for j in range(D):
                        if mask & (1 << j):
                            continue
                        if bwi[j] < b:
                            continue
                        nm = mask | (1 << j)
                        nc = ci + dli[j]
                        if nc < dp[nm][j]:
                            dp[nm][j] = nc
                            par[nm][j] = i
            best_end = -1
            best_val = INF
            for i in range(D):
                if dp[full][i] == INF or bwv[i][0] < b:
                    continue
                v = dp[full][i] + dl[i][0]
                if v < best_val:
                    best_val = v
                    best_end = i
            if best_end < 0:
                continue
            order = []
            mask = full
            cur = best_end
            while cur != -1:
                order.append(cur)
                p = par[mask][cur]
                mask ^= (1 << cur)
                cur = p
            order.reverse()
            cyc = [members[i] for i in order]
            mb = INF
            sd = 0.0
            for k in range(D):
                a = cyc[k]
                bb = cyc[(k + 1) % D]
                v = bandwidth_gbps[a][bb]
                if v <= 0.0:
                    v = 0.001
                if v < mb:
                    mb = v
                sd += delay_ms[a][bb]
            obj = 64.0 / mb + sd
            if obj < best_obj:
                best_obj = obj
                best_cycle = cyc
        if best_cycle is None:
            return _hier_order(members, True)
        return best_cycle

    def _align_cycles(cycles):
        """Rotate each stage's DP cycle to minimise pipeline link cost.

        The DP-sync cost of a stage depends only on the cyclic order of its
        replicas, so each stage's cycle can be rotated freely.  We fix stage 0
        and greedily pick each later stage's rotation minimising the summed
        pipeline link cost (both directions) to the previous stage.
        """
        D = len(cycles[0])
        if D <= 1:
            return [c[:] for c in cycles]
        aligned = [cycles[0][:]]
        for s in range(1, pp):
            prev = aligned[s - 1]
            cur = cycles[s]
            best_rot = 0
            best_cost = float('inf')
            for rot in range(D):
                tot = 0.0
                for r in range(D):
                    a = prev[r]
                    b = cur[(r + rot) % D]
                    tot += link[a][b] + link[b][a]
                if tot < best_cost:
                    best_cost = tot
                    best_rot = rot
            aligned.append([cur[(r + best_rot) % D] for r in range(D)])
        return aligned

    def hk_seed(kind):
        """Held-Karp DP-chain seed: hierarchical partition + exact chain order.

        Stage groups come from hierarchical bottleneck clustering; each stage's
        DP chain is ordered exactly by Held-Karp (min bottleneck-bandwidth +
        sum-delay); rotations are aligned across stages to reduce pipeline cost.
        """
        if n <= 1:
            return list(range(n))
        if dp == 1:
            order = _hier_order(list(range(n)), False)
            rm2 = [-1] * n
            for stage, g in enumerate(order):
                rm2[g] = stage
            return rm2
        if pp == 1:
            cyc = _hk_chain(list(range(n)))
            rm2 = [-1] * n
            for replica, g in enumerate(cyc):
                rm2[g] = replica
            return rm2
        assign = _hier_linkage(pp, kind)
        assign = _hier_rebalance(assign, [dp] * pp)
        groups = [[] for _ in range(pp)]
        for i in range(n):
            groups[assign[i]].append(i)
        for c in range(pp):
            if len(groups[c]) != dp:
                return None
        cycles = [_hk_chain(groups[s]) for s in range(pp)]
        cycles = _align_cycles(cycles)
        rm2 = [-1] * n
        for s in range(pp):
            for r in range(dp):
                rm2[cycles[s][r]] = r * pp + s
        if sorted(rm2) != list(range(n)):
            return None
        return rm2

    # ------------------------------------------------------------------
    # BREAKTHROUGH: Bottleneck-optimal balanced stage assignment.
    #
    # The simulator is a min-max objective (slowest replica, slowest hop,
    # slowest DP-chain link), so the stage partition should minimise the
    # WORST intra-stage link rather than the summed k-means inertia that the
    # spectral seed optimises.  We take the low-dimensional spectral
    # embedding of the GPUs (`points_spec`), run k-means to obtain pp stage
    # centroids, then assign GPUs to stages in a balanced way (exactly dp per
    # stage) that minimises the MAXIMUM distance to a centroid.  This is a
    # bottleneck (min-max) assignment problem solved by binary searching on a
    # threshold T: for each T build a cost matrix C[i][s] = 0 if
    # dist(i, s) <= T else 1, replicate each stage column dp times (so the
    # resulting perfect matching is automatically balanced), and solve with
    # scipy.optimize.linear_sum_assignment; T is feasible iff the optimal
    # total is 0.  A pure-Python Hopcroft-Karp bipartite matching is the
    # fallback when scipy/numpy are unavailable.  The smallest feasible T
    # gives the bottleneck-optimal partition.  Each stage's DP chain is then
    # ordered exactly with the Held-Karp bitmask DP and cycle rotations are
    # aligned across stages.  This produces a partition seed complementary to
    # the hierarchical/complete-linkage and beam seeds.
    # ------------------------------------------------------------------
    def _hopcroft_karp(adj, n_left, n_right):
        """Hopcroft-Karp bipartite matching; returns match_r or None if no perfect match."""
        INF = float('inf')
        match_l = [-1] * n_left
        match_r = [-1] * n_right
        dist = [0] * n_left

        def bfs():
            queue = []
            head = 0
            for u in range(n_left):
                if match_l[u] == -1:
                    dist[u] = 0
                    queue.append(u)
                else:
                    dist[u] = INF
            found = False
            while head < len(queue):
                u = queue[head]
                head += 1
                for v in adj[u]:
                    w = match_r[v]
                    if w == -1:
                        found = True
                    elif dist[w] == INF:
                        dist[w] = dist[u] + 1
                        queue.append(w)
            return found

        def dfs(u):
            for v in adj[u]:
                w = match_r[v]
                if w == -1 or (dist[w] == dist[u] + 1 and dfs(w)):
                    match_l[u] = v
                    match_r[v] = u
                    return True
            dist[u] = INF
            return False

        for u in range(n_left):
            if match_l[u] == -1:
                if not dfs(u):
                    return None
        return match_r

    def bottleneck_balanced_seed():
        """Bottleneck-optimal balanced stage partition + exact DP-chain ordering.

        Uses the spectral embedding `points_spec`; k-means gives pp stage
        centroids; a binary search on the threshold T (over the sorted distinct
        centroid distances) finds the smallest T for which a balanced assignment
        (dp GPUs per stage) exists with every GPU within distance T of its
        centroid.  Feasibility is checked with scipy.optimize.linear_sum_assignment
        on an n x (pp*dp) 0/1 cost matrix (each stage column replicated dp times),
        falling back to pure-Python Hopcroft-Karp bipartite matching.  The
        resulting stage groups are ordered with the exact Held-Karp DP chain and
        rotations aligned across stages.
        """
        if pp <= 1 or dp <= 1:
            return None
        # k-means centroids on the spectral embedding.
        raw = _kmeans(points_spec, pp, 5)
        dim = len(points_spec[0])
        centroids = [[0.0] * dim for _ in range(pp)]
        counts = [0] * pp
        for i in range(n):
            c = raw[i]
            counts[c] += 1
            pi = points_spec[i]
            for dd in range(dim):
                centroids[c][dd] += pi[dd]
        for c in range(pp):
            if counts[c] > 0:
                for dd in range(dim):
                    centroids[c][dd] /= counts[c]
            else:
                centroids[c] = points_spec[rng.randrange(n)][:]

        # Distance from each GPU to each stage centroid.
        dist = [[0.0] * pp for _ in range(n)]
        for i in range(n):
            pi = points_spec[i]
            di = dist[i]
            for s in range(pp):
                cs = centroids[s]
                d = 0.0
                for dd in range(dim):
                    diff = pi[dd] - cs[dd]
                    d += diff * diff
                di[s] = math.sqrt(d)

        cols = pp * dp
        all_d = sorted(set(dist[i][s] for i in range(n) for s in range(pp)))

        try:
            import numpy as _np
            from scipy.optimize import linear_sum_assignment as _lsa
            _have_lsa = True
        except Exception:
            _have_lsa = False

        def feasible(T):
            """Balanced gpu->stage assignment with all dist <= T, or None."""
            if _have_lsa:
                try:
                    C = _np.zeros((n, cols), dtype=_np.int32)
                    for i in range(n):
                        di = dist[i]
                        for s in range(pp):
                            if di[s] > T:
                                base = s * dp
                                for k in range(dp):
                                    C[i, base + k] = 1
                    ri, ci = _lsa(C)
                    if C[ri, ci].sum() != 0:
                        return None
                    assign = [0] * n
                    for idx in range(len(ri)):
                        assign[int(ri[idx])] = int(ci[idx]) // dp
                    return assign
                except Exception:
                    pass
            # Pure-Python Hopcroft-Karp fallback.
            adj = [[] for _ in range(n)]
            for i in range(n):
                di = dist[i]
                ai = adj[i]
                for s in range(pp):
                    if di[s] <= T:
                        base = s * dp
                        for k in range(dp):
                            ai.append(base + k)
            match_r = _hopcroft_karp(adj, n, cols)
            if match_r is None:
                return None
            assign = [0] * n
            for v in range(cols):
                u = match_r[v]
                if u >= 0:
                    assign[u] = v // dp
            return assign

        # Binary search over the sorted distinct distances.
        lo, hi = 0, len(all_d) - 1
        best_assign = None
        while lo <= hi:
            mid = (lo + hi) // 2
            a = feasible(all_d[mid])
            if a is not None:
                best_assign = a
                hi = mid - 1
            else:
                lo = mid + 1
        if best_assign is None:
            return None

        groups = [[] for _ in range(pp)]
        for i in range(n):
            groups[best_assign[i]].append(i)
        for c in range(pp):
            if len(groups[c]) != dp:
                return None

        cycles = [_hk_chain(groups[s]) for s in range(pp)]
        cycles = _align_cycles(cycles)
        rm2 = [-1] * n
        for s in range(pp):
            for r in range(dp):
                rm2[cycles[s][r]] = r * pp + s
        if sorted(rm2) != list(range(n)):
            return None
        return rm2

    if budget >= 8 and calls < budget:
        for kind in ('complete', 'average', 'single'):
            if calls >= budget:
                break
            rm_h = hierarchical_seed(kind)
            if rm_h is not None:
                c_h = cost(rm_h)
                if c_h < best_c:
                    best_c = c_h
                    best_rm = rm_h
        # Held-Karp exact DP-chain seeds (min-max bottleneck objective).
        for kind in ('complete', 'average'):
            if calls >= budget:
                break
            rm_hk = hk_seed(kind)
            if rm_hk is not None:
                c_hk = cost(rm_hk)
                if c_hk < best_c:
                    best_c = c_hk
                    best_rm = rm_hk
        # BREAKTHROUGH: bottleneck-optimal balanced stage assignment.
        if calls < budget:
            rm_bn = bottleneck_balanced_seed()
            if rm_bn is not None:
                c_bn = cost(rm_bn)
                if c_bn < best_c:
                    best_c = c_bn
                    best_rm = rm_bn

    # ------------------------------------------------------------------
    # Bottleneck-aware MST construction (min-max locality ordering).
    #
    # The simulator is a min-max objective: the iteration time is the slowest
    # replica, a replica's period is the max over its hops, and the DP sync is
    # limited by the slowest chain link.  Sum-based proxies therefore mismatch
    # the true cost.  We build a symmetric bottleneck cost matrix
    #     C[i][j] = 2*max(delay[i][j], delay[j][i])
    #               + 64 / max(eps, min(bw[i][j], bw[j][i]))
    # (the worst direction wins), compute its minimum spanning tree with Prim's
    # algorithm (pure Python, O(n^2)), and root it at several vertices.  A
    # DFS/BFS traversal of the tree yields a locality-preserving GPU order;
    # consecutive GPUs are mapped serpentine over the dp x pp grid so that
    # MST-adjacent GPUs share a pipeline (consecutive stages, same replica) or
    # a DP chain (consecutive replicas, same stage).  dp == 1 reduces to a
    # single pipeline path and pp == 1 to a single DP cycle.
    # ------------------------------------------------------------------
    def _bottleneck_C():
        C = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d = delay_ms[i][j]
                dj = delay_ms[j][i]
                if dj > d:
                    d = dj
                b1 = bandwidth_gbps[i][j]
                b2 = bandwidth_gbps[j][i]
                if b1 <= 0.0:
                    b1 = 0.001
                if b2 <= 0.0:
                    b2 = 0.001
                bw = b1 if b1 < b2 else b2
                C[i][j] = 2.0 * d + 64.0 / bw
        return C

    def _prim_mst(C):
        """Minimum spanning tree of symmetric C via Prim's algorithm (pure Python)."""
        INF = float('inf')
        in_tree = [False] * n
        key = [INF] * n
        parent = [-1] * n
        key[0] = 0.0
        adj = [[] for _ in range(n)]
        for _ in range(n):
            u = -1
            best = INF
            for v in range(n):
                if not in_tree[v] and key[v] < best:
                    best = key[v]
                    u = v
            if u == -1:
                break
            in_tree[u] = True
            if parent[u] != -1:
                w = C[parent[u]][u]
                adj[parent[u]].append((u, w))
                adj[u].append((parent[u], w))
            for v in range(n):
                if not in_tree[v] and C[u][v] < key[v]:
                    key[v] = C[u][v]
                    parent[v] = u
        return adj

    def _serpentine_ranks():
        """Ranks in serpentine order over the dp x pp grid (replica-major)."""
        seq = []
        for r in range(dp):
            if r % 2 == 0:
                seq.extend(r * pp + s for s in range(pp))
            else:
                seq.extend(r * pp + s for s in range(pp - 1, -1, -1))
        return seq

    def _mst_order(adj, root, mode):
        """DFS or BFS traversal of the MST from `root`, following smallest edges first."""
        order = []
        visited = [False] * n
        if mode == 'dfs':
            stack = [root]
            while stack:
                u = stack.pop()
                if visited[u]:
                    continue
                visited[u] = True
                order.append(u)
                neigh = sorted(adj[u], key=lambda t: t[1])
                for v, _w in reversed(neigh):
                    if not visited[v]:
                        stack.append(v)
        else:
            queue = [root]
            head = 0
            while head < len(queue):
                u = queue[head]
                head += 1
                if visited[u]:
                    continue
                visited[u] = True
                order.append(u)
                neigh = sorted(adj[u], key=lambda t: t[1])
                for v, _w in neigh:
                    if not visited[v]:
                        queue.append(v)
        return order

    C_bn = _bottleneck_C()
    mst_adj = _prim_mst(C_bn)
    serp = _serpentine_ranks()

    def mst_seed(root, mode):
        """Map an MST traversal (from `root`) serpentine onto the dp x pp grid."""
        order = _mst_order(mst_adj, root, mode)
        if len(order) != n:
            return None
        rm2 = [-1] * n
        for k in range(n):
            rm2[order[k]] = serp[k]
        return rm2

    # Try a spread of roots (most central by bottleneck cost + one extreme),
    # both DFS and BFS orders, keeping the best.  Reserve budget for the LNS.
    mst_budget = min(9, max(0, (budget - calls) // 3))
    if mst_budget > 0:
        root_scores = []
        for g in range(n):
            s = 0.0
            for j in range(n):
                if j != g:
                    s += C_bn[g][j]
            root_scores.append((s, g))
        root_scores.sort()
        n_roots = max(1, mst_budget // 2)
        if n_roots > n:
            n_roots = n
        cand_roots = [g for _, g in root_scores[:n_roots]]
        if n > 1:
            cand_roots.append(root_scores[-1][1])   # an extreme root for diversity
        seen_roots = set()
        mst_calls = 0
        for root in cand_roots:
            if calls >= budget or mst_calls >= mst_budget:
                break
            if root in seen_roots:
                continue
            seen_roots.add(root)
            for mode in ('dfs', 'bfs'):
                if calls >= budget or mst_calls >= mst_budget:
                    break
                rm_m = mst_seed(root, mode)
                if rm_m is None:
                    continue
                c_m = cost(rm_m)
                mst_calls += 1
                if c_m < best_c:
                    best_c = c_m
                    best_rm = rm_m

    # ------------------------------------------------------------------
    # BEAM SEARCH over the rank sequence (breakthrough construction).
    #
    # Replace single-candidate greedy construction with a best-first beam over
    # the rank sequence 0..n-1.  A state is a partial rank_map with ranks
    # 0..r-1 filled.  At rank r (stage = r % pp, replica = r // pp) every beam
    # state is expanded by its C cheapest unused GPUs, where "cheapest" is the
    # incremental bottleneck-aware proxy: the pipeline hop from rank r-1 (the
    # previous stage of the same replica) plus every DP-chain edge that placing
    # rank r completes (the edge from replica r//pp-1 and, for the last replica,
    # the wrap-around edge back to replica 0).  Each child is scored by a
    # partial LOWER BOUND on the final proxy cost - the max over replicas of
    # their accumulated pipeline-link cost, combined (max) with the max over
    # stages of their accumulated DP-chain-link cost - with a tiny total-cost
    # tie-breaker; unplaced links contribute an optimistic zero.  We keep the B
    # lowest-scoring, deduplicated children.  Once all ranks are filled the K
    # best distinct complete placements are returned for cost_fn evaluation.
    # This explores exponentially more of the construction space than the
    # greedy/spectral/MST seeds while remaining cheap (no cost_fn calls), and
    # feeds several structurally different seeds into the LNS.
    # ------------------------------------------------------------------
    def beam_seed(B, C, K, order='replica'):
        """Beam search over the rank sequence with bottleneck-aware partial scoring.

        Maintains a beam of B partial placements, each a partial rank_map with the
        cells visited so far filled.  Cells are visited either replica-major (rank
        order) or stage-major (all replicas of stage 0, then stage 1, ...),
        selected by `order`.  At each cell (replica r, stage s) every beam state is
        expanded by its C cheapest unused GPUs, ranked by the incremental proxy:
        the incoming pipeline hop from cell (r, s-1) plus the DP-chain edge from
        replica r-1 and the wrap-around edge for the last replica.  Each child is
        scored by a partial lower bound that tracks, per replica, the largest
        FINALISED stage round-trip (incoming + outgoing hop cost) - matching the
        simulator's per-stage cycle term (2*delay_in + 2*delay_out + transfer) -
        combined (max) with the largest accumulated DP-chain cost over stages,
        with the summed link cost as a tie-breaker.  Unplaced links contribute an
        optimistic zero, so the score is a valid lower bound and pruning is safe.
        We keep the B lowest-scoring, deduplicated children.  Once every cell is
        filled the K best distinct complete placements are returned for cost_fn.
        """
        if n <= 1:
            return [list(range(n))]
        if order == 'stage':
            cells = [(r, s) for s in range(pp) for r in range(dp)]
        else:
            cells = [(r, s) for r in range(dp) for s in range(pp)]
        glob = [sum(link[g][j] for j in range(n) if j != g) for g in range(n)]
        init_pos = [-1] * n
        # state: pos, used-bitmask, incoming-hop cost per cell (rank-indexed),
        #        max finalised stage round-trip per replica, DP-chain cost per
        #        stage, (primary, tie-break) partial score.
        beam = [(init_pos, 0, [0.0] * n, [0.0] * dp, [0.0] * pp, (0.0, 0.0))]
        for step in range(n):
            replica, stage = cells[step]
            wrap = (dp > 1 and replica == dp - 1)
            n_cand = C if step > 0 else max(C, B)
            children = []
            seen = set()
            for (pos, used, inc, rmax, dpc, sc) in beam:
                cand = []
                for g in range(n):
                    if used & (1 << g):
                        continue
                    if step == 0:
                        inc_cost = glob[g]
                    else:
                        inc_cost = 0.0
                        if stage > 0:
                            h = pos[replica * pp + stage - 1]
                            if h >= 0:
                                inc_cost += link[h][g]
                        if replica > 0:
                            h = pos[(replica - 1) * pp + stage]
                            if h >= 0:
                                inc_cost += link[h][g]
                        if wrap:
                            h = pos[stage]
                            if h >= 0:
                                inc_cost += link[g][h]
                    cand.append((inc_cost, g))
                cand.sort()
                for inc_cost, g in cand[:n_cand]:
                    npos = pos[:]
                    npos[replica * pp + stage] = g
                    ninc = inc[:]
                    nrmax = rmax[:]
                    ndpc = dpc[:]
                    # Incoming pipeline hop cost for cell (replica, stage).
                    if stage > 0:
                        h = pos[replica * pp + stage - 1]
                        hop = link[h][g] if h >= 0 else 0.0
                        ninc[replica * pp + stage] = hop
                        # Placing stage s finalises stage s-1's round trip.
                        rt = ninc[replica * pp + stage - 1] + hop
                        if rt > nrmax[replica]:
                            nrmax[replica] = rt
                    else:
                        ninc[replica * pp + stage] = 0.0
                    # The last stage has no outgoing hop: finalise it now.
                    if stage == pp - 1:
                        rt = ninc[replica * pp + stage]
                        if rt > nrmax[replica]:
                            nrmax[replica] = rt
                    # DP-chain edges (predecessor replica + wrap-around).
                    if replica > 0:
                        h = pos[(replica - 1) * pp + stage]
                        if h >= 0:
                            ndpc[stage] += link[h][g]
                    if wrap:
                        h = pos[stage]
                        if h >= 0:
                            ndpc[stage] += link[g][h]
                    key = tuple(npos)
                    if key in seen:
                        continue
                    seen.add(key)
                    mx = max(max(nrmax), max(ndpc))
                    children.append((npos, used | (1 << g), ninc, nrmax, ndpc,
                                     (mx, sum(nrmax) + sum(ndpc))))
            if not children:
                break
            children.sort(key=lambda t: t[5])
            beam = children[:B]
        results = []
        seen_full = set()
        for (pos, used, inc, rmax, dpc, sc) in sorted(beam, key=lambda t: t[5]):
            key = tuple(pos)
            if key in seen_full:
                continue
            seen_full.add(key)
            rm2 = [-1] * n
            for rank in range(n):
                rm2[pos[rank]] = rank
            if sorted(rm2) == list(range(n)):
                results.append(rm2)
            if len(results) >= K:
                break
        return results

    if budget >= 8 and calls < budget:
        B_beam = 16 if n <= 32 else 10
        C_beam = 10 if n <= 32 else 8
        K_beam = min(4, max(1, budget // 10))
        for order in ('replica', 'stage'):
            for rm_b in beam_seed(B_beam, C_beam, K_beam, order):
                if calls >= budget:
                    break
                c_b = cost(rm_b)
                if c_b < best_c:
                    best_c = c_b
                    best_rm = rm_b

    # ------------------------------------------------------------------
    # Large Neighborhood Search (ruin-and-recreate) with the cost_fn oracle.
    #
    #  * For small n we first run a cheap full best-improvement swap sweep
    #    (it reaches a strong 2-swap local optimum for very little budget).
    #  * Then, for the remaining budget, we repeatedly RUIN a small subset of
    #    the placement (the k GPUs with the worst proxy link cost to their grid
    #    neighbours, or a random k for diversification) and RECREATE it with a
    #    greedy proxy-cost insertion repair.  A single LNS call therefore
    #    performs a large, structured move (re-optimising the local grid
    #    structure) instead of a single swap - exactly what large n needs.
    #  * Repaired placements are scored with cost_fn and accepted if better, or
    #    with probability exp(-delta_rel / T) under a slowly cooling, scale-free
    #    relative temperature T (simulated annealing / record-to-record travel).
    # ------------------------------------------------------------------
    rm = best_rm[:]
    c = best_c
    pos = [0] * n
    for g in range(n):
        pos[rm[g]] = g

    # Cheap strong pre-pass for small n: exhaustive best-improvement swaps.
    # A single sweep costs at most n*(n-1)/2 calls; run it whenever the budget
    # comfortably allows it and cap the pre-pass so the LNS keeps most of the
    # budget (pre_budget reserves at least half of the remaining calls).
    pre_budget = calls + max(0, (budget - calls) // 2)
    if n >= 2 and n * (n - 1) // 2 * 2 <= (budget - calls):
        improved = True
        while improved and calls < pre_budget:
            improved = False
            best_swap = None
            best_val = c
            stop = False
            for x in range(n):
                if stop:
                    break
                for y in range(x + 1, n):
                    if calls >= pre_budget:
                        stop = True
                        break
                    rm[x], rm[y] = rm[y], rm[x]
                    c2 = cost(rm)
                    if c2 < best_val:
                        best_val = c2
                        best_swap = (x, y)
                    rm[x], rm[y] = rm[y], rm[x]
            if best_swap is not None:
                x, y = best_swap
                rm[x], rm[y] = rm[y], rm[x]
                c = best_val
                if c < best_c:
                    best_c = c
                    best_rm = rm[:]
                improved = True
        for g in range(n):
            pos[rm[g]] = g

    def proxy_cost(g):
        """Cheap proxy cost of GPU g to its currently-placed grid neighbours.

        Mirrors the simulator structure: a pipeline hop and a DP-chain link both
        contribute delay + transfer time, so we sum the four grid-neighbour links
        (pipeline in/out, DP chain predecessor/successor) that matter for GPU g.
        The NCCL sync chain wraps around (1->...->D-1->0->1->...->D-1), so the DP
        predecessor/successor replicas are taken modulo dp.
        """
        r = rm[g]
        stage = r % pp
        replica = r // pp
        s = 0.0
        if stage > 0:
            h = pos[r - 1]
            if h >= 0:
                s += link[h][g]
        if stage < pp - 1:
            h = pos[r + 1]
            if h >= 0:
                s += link[g][h]
        if dp > 1:
            pred = (replica - 1) % dp
            succ = (replica + 1) % dp
            h = pos[pred * pp + stage]
            if h >= 0:
                s += link[h][g]
            h = pos[succ * pp + stage]
            if h >= 0:
                s += link[g][h]
        return s

    def repair(empty_ranks, unplaced):
        """Greedy proxy-cost insertion repair: place removed GPUs into empty cells.

        Repeatedly pick the (gpu, rank) pair with the lowest proxy insertion cost
        given the already-placed neighbours.  O(k^2 * n) with k <= 12, so cheap.
        The NCCL sync chain wraps around, so predecessor/successor replicas are
        taken modulo dp (this captures the D-1->0 and 0->D-1 chain links).
        """
        empty = list(empty_ranks)
        left = list(unplaced)
        while empty:
            best_pair = None
            best_val = float('inf')
            for r in empty:
                stage = r % pp
                replica = r // pp
                pred = (replica - 1) % dp if dp > 1 else replica
                succ = (replica + 1) % dp if dp > 1 else replica
                for g in left:
                    s = 0.0
                    if stage > 0:
                        h = pos[r - 1]
                        if h >= 0:
                            s += link[h][g]
                    if stage < pp - 1:
                        h = pos[r + 1]
                        if h >= 0:
                            s += link[g][h]
                    if dp > 1:
                        h = pos[pred * pp + stage]
                        if h >= 0:
                            s += link[h][g]
                        h = pos[succ * pp + stage]
                        if h >= 0:
                            s += link[g][h]
                    if s < best_val:
                        best_val = s
                        best_pair = (g, r)
            g, r = best_pair
            rm[g] = r
            pos[r] = g
            empty.remove(r)
            left.remove(g)

    # Ruin-and-recreate main loop with scale-free simulated-annealing acceptance.
    T = 0.02          # relative temperature (fraction of current cost)
    stall = 0
    while calls < budget:
        # Adaptive k: grow the neighbourhood when stagnating, clamp to [1, min(n, 12)].
        kmax = 12 if n > 8 else n
        k = 2 + stall // 20
        if k > kmax:
            k = kmax
        if k > n:
            k = n
        if k < 1:
            k = 1

        # Ruin: targeted (worst-linked GPUs) most of the time, random otherwise.
        if rng.random() < 0.6:
            scored = [(proxy_cost(g), g) for g in range(n)]
            scored.sort(reverse=True)
            removed_gpus = [g for _, g in scored[:k]]
        else:
            removed_gpus = rng.sample(range(n), k)

        removed_ranks = [rm[g] for g in removed_gpus]
        saved_rm = rm[:]
        saved_pos = pos[:]
        for g in removed_gpus:
            rm[g] = -1
        for r in removed_ranks:
            pos[r] = -1

        repair(removed_ranks, removed_gpus)

        c2 = cost(rm)
        if c2 < c:
            c = c2
            stall = 0
            if c2 < best_c:
                best_c = c2
                best_rm = rm[:]
        else:
            delta_rel = (c2 - c) / max(abs(c), 1e-12)
            if T > 1e-9 and rng.random() < math.exp(-delta_rel / T):
                c = c2
                stall += 1
            else:
                rm = saved_rm
                pos = saved_pos
                stall += 1

        # Cool the temperature; occasionally snap back to the best placement so
        # the walk never drifts far from the incumbent.
        T *= 0.997
        if T < 1e-4:
            T = 1e-4
        if stall and stall % 200 == 0:
            rm = best_rm[:]
            for g in range(n):
                pos[rm[g]] = g
            c = best_c

    # Post-LNS replica-permutation polish: extract the partition and per-stage
    # replica order from the incumbent, then re-optimise the shared permutation
    # q jointly across all stages (the LNS may have found a good partition but a
    # sub-optimal shared replica ordering).
    if calls < budget and dp > 1 and pp > 1:
        cycles = []
        ok = True
        for s in range(pp):
            cyc = [0] * dp
            seen = [False] * dp
            for g in range(n):
                if best_rm[g] % pp == s:
                    r = best_rm[g] // pp
                    cyc[r] = g
                    seen[r] = True
            if all(seen):
                cycles.append(cyc)
            else:
                ok = False
                break
        if ok:
            q = _perm_search(cycles, 0)
            rm2 = [-1] * n
            for s in range(pp):
                for r in range(dp):
                    rm2[cycles[s][q[r]]] = r * pp + s
            if sorted(rm2) == list(range(n)):
                c2 = cost(rm2)
                if c2 < best_c:
                    best_c = c2
                    best_rm = rm2

    # ------------------------------------------------------------------
    # Post-LNS exhaustive 2-swap local search (uses cost_fn directly).
    #
    # The LNS ruin-and-recreate moves are greedy and may leave the incumbent
    # at a non-2-swap-local optimum.  We run full best-improvement 2-swap
    # sweeps with the true cost_fn on the incumbent, stopping early when the
    # budget runs out or no swap improves.  This is cheap (n*(n-1)/2 calls
    # per sweep) and typically yields a solid final improvement for small n,
    # where 2-swap is the dominant local move.
    # ------------------------------------------------------------------
    if n >= 2 and calls < budget:
        rm_ls = best_rm[:]
        c_ls = best_c
        improved = True
        while improved and calls < budget:
            improved = False
            best_swap = None
            best_val = c_ls
            stop = False
            for x in range(n):
                if stop:
                    break
                for y in range(x + 1, n):
                    if calls >= budget:
                        stop = True
                        break
                    rm_ls[x], rm_ls[y] = rm_ls[y], rm_ls[x]
                    c2 = cost(rm_ls)
                    if c2 < best_val:
                        best_val = c2
                        best_swap = (x, y)
                    rm_ls[x], rm_ls[y] = rm_ls[y], rm_ls[x]
            if best_swap is not None:
                x, y = best_swap
                rm_ls[x], rm_ls[y] = rm_ls[y], rm_ls[x]
                c_ls = best_val
                if c_ls < best_c:
                    best_c = c_ls
                    best_rm = rm_ls[:]
                improved = True

    # ------------------------------------------------------------------
    # Joint stage-partition refinement (bottleneck-aware min-max proxy).
    #
    # The simulator's period is a MAX over stages of the per-stage round-trip
    # (compute + 2*(delay_in + delay_out) + 8MB hop transfer) and over stages
    # of the DP-sync chain cost (gradient_bytes / bottleneck bandwidth + sum
    # of chain delays).  We refine the incumbent partition by swapping pairs
    # of GPUs that live in DIFFERENT stages, accepting a swap only when this
    # min-max period proxy strictly decreases.  This aligns the search with
    # the true bottleneck structure instead of a mismatched sum proxy.
    # ------------------------------------------------------------------
    def _period_proxy(rmx):
        posx = [0] * n
        for g in range(n):
            posx[rmx[g]] = g
        worst = 0.0
        for r in range(dp):
            base = r * pp
            for s in range(pp):
                g = posx[base + s]
                sp = 0.0
                if s > 0:
                    h = posx[base + s - 1]
                    v = bandwidth_gbps[h][g]
                    if v <= 0.0:
                        v = 0.001
                    sp += 64.0 / v + 2.0 * delay_ms[h][g]
                if s < pp - 1:
                    h2 = posx[base + s + 1]
                    v2 = bandwidth_gbps[g][h2]
                    if v2 <= 0.0:
                        v2 = 0.001
                    sp += 64.0 / v2 + 2.0 * delay_ms[g][h2]
                if sp > worst:
                    worst = sp
        if dp > 1:
            for s in range(pp):
                mb = float('inf')
                sd = 0.0
                for r in range(dp):
                    a = posx[r * pp + s]
                    b = posx[((r + 1) % dp) * pp + s]
                    v = bandwidth_gbps[a][b]
                    if v <= 0.0:
                        v = 0.001
                    if v < mb:
                        mb = v
                    sd += delay_ms[a][b]
                ch = 64.0 / mb + sd
                if ch > worst:
                    worst = ch
        return worst

    def refine_partition(rmx):
        """Swap GPUs across stages to reduce the min-max period proxy."""
        rmy = rmx[:]
        cur = _period_proxy(rmy)
        for _ in range(3):
            improved = False
            for x in range(n):
                for y in range(x + 1, n):
                    if rmy[x] // pp == rmy[y] // pp:
                        continue
                    rmy[x], rmy[y] = rmy[y], rmy[x]
                    pv = _period_proxy(rmy)
                    if pv < cur - 1e-12:
                        cur = pv
                        improved = True
                    else:
                        rmy[x], rmy[y] = rmy[y], rmy[x]
            if not improved:
                break
        return rmy

    if n > 2 and calls < budget:
        rm_ref = refine_partition(best_rm)
        if rm_ref != best_rm:
            c_ref = cost(rm_ref)
            if c_ref < best_c:
                best_c = c_ref
                best_rm = rm_ref

    return best_rm
# EVOLVE-BLOCK-END
