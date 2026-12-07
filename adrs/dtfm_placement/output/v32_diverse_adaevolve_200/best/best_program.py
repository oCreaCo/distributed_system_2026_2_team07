"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

A placement is a rank_map: rank_map[gpu] = rank, with stage = rank % pp and replica = rank // pp.
GPUs that share a stage form one data-parallel group (gradient sync every iteration); GPUs with the
same replica index form one pipeline (activations flow stage 0 -> 1 -> ... -> pp-1).

Seed algorithm: a small genetic algorithm (order crossover + swap local search) in the spirit of
DT-FM's hybrid GA, using the calibrated step-time simulator as the objective.
"""
import random


# EVOLVE-BLOCK-START
def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    """Structure-aware GPU placement for pipeline/data parallelism.

    Pipeline: (1) model the TCP-window effective bandwidth min(bw, 40/RTT);
    (2) partition GPUs into pp balanced stages with capacity-respecting
    k-medoids, spectral Fiedler bisection and Kernighan-Lin bisection on the
    gradient-sync cost; (3) order stages with an exhaustive / nearest-neighbour
    + 2-opt search and align replicas with the Hungarian algorithm; (4) refine
    the best placements with a QAP 2-opt, a hub-star bottleneck
    re-optimisation, ruin-and-recreate Large Neighborhood Search, GRASP +
    path relinking, simulated annealing, and a final best-improvement 2-opt.
    The internal surrogate uses the exact hub-routed (star) DP model, matching
    the simulator's replica-0 gradient aggregation, so free polishing moves in
    the right direction before any cost_fn call is spent.
    """
    import random
    import math
    import time
    import itertools

    n = pp * dp
    rng = random.Random(0)
    calls = 0
    t_start = time.time()

    def cost(rm):
        nonlocal calls
        if calls >= budget:
            return float('inf')
        calls += 1
        return cost_fn(rm)

    # ---- effective link costs (TCP-window cap) ----
    delay = [[0.0] * n for _ in range(n)]
    eff_bw = [[1.0] * n for _ in range(n)]
    for i in range(n):
        di = delay[i]
        bi = eff_bw[i]
        dm = delay_ms[i]
        bm = bandwidth_gbps[i]
        for j in range(n):
            if i == j:
                continue
            d = dm[j]
            bw = bm[j]
            e = min(bw, 40.0 / max(d, 0.001))
            if e <= 0.0:
                e = 0.001
            di[j] = d
            bi[j] = e

    def make_costs(dw, pw):
        C_dp = [[0.0] * n for _ in range(n)]
        C_pipe = [[0.0] * n for _ in range(n)]
        for i in range(n):
            di = delay[i]
            bi = eff_bw[i]
            cdi = C_dp[i]
            cpi = C_pipe[i]
            for j in range(n):
                if i == j:
                    continue
                cdi[j] = di[j] + dw / bi[j]
                cpi[j] = di[j] + pw / bi[j]
        return C_dp, C_pipe

    # ---- Hungarian algorithm (O(m^3)) ----
    def hungarian(M):
        m = len(M)
        if m == 0:
            return []
        u = [0.0] * (m + 1)
        v = [0.0] * (m + 1)
        p = [0] * (m + 1)
        way = [0] * (m + 1)
        for i in range(1, m + 1):
            p[0] = i
            j0 = 0
            minv = [float('inf')] * (m + 1)
            used = [False] * (m + 1)
            while True:
                used[j0] = True
                i0 = p[j0]
                delta = float('inf')
                j1 = 0
                for j in range(1, m + 1):
                    if not used[j]:
                        cur = M[i0 - 1][j - 1] - u[i0] - v[j]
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
            if p[j] != 0:
                ans[p[j] - 1] = j - 1
        return ans

    # ---- capacity-respecting k-medoids over the DP cost ----
    def cluster_kmedoids(C_dp):
        best_groups = None
        best_cost = float('inf')
        for _ in range(5):
            centers = rng.sample(range(n), pp)
            groups = [[] for _ in range(pp)]
            for _ in range(10):
                dists = []
                for i in range(n):
                    ci_row = C_dp[i]
                    for ci, c in enumerate(centers):
                        dists.append((ci_row[c], i, ci))
                dists.sort()
                assigned = [False] * n
                sizes = [0] * pp
                groups = [[] for _ in range(pp)]
                for _, i, ci in dists:
                    if not assigned[i] and sizes[ci] < dp:
                        assigned[i] = True
                        groups[ci].append(i)
                        sizes[ci] += 1
                new_centers = []
                for g in groups:
                    if not g:
                        new_centers.append(rng.randrange(n))
                        continue
                    bm = g[0]
                    bc = float('inf')
                    for u in g:
                        cst = 0.0
                        for vv in g:
                            cst += C_dp[u][vv]
                        if cst < bc:
                            bc = cst
                            bm = u
                    new_centers.append(bm)
                centers = new_centers
            tot = 0.0
            for g in groups:
                for i in g:
                    for j in g:
                        tot += C_dp[i][j]
            if tot < best_cost:
                best_cost = tot
                best_groups = groups
        return best_groups

    # ---- spectral Fiedler-vector recursive bisection ----
    def _fiedler_order(W, nodes):
        m = len(nodes)
        if m <= 1:
            return list(range(m))
        Ws = [[W[nodes[i]][nodes[j]] for j in range(m)] for i in range(m)]
        deg = [sum(Ws[i]) for i in range(m)]
        norm_u0 = math.sqrt(max(sum(deg), 1e-30))
        u0 = [math.sqrt(max(d, 0.0)) / norm_u0 for d in deg]
        inv_sqrt = [1.0 / math.sqrt(max(d, 1e-12)) for d in deg]
        v = [rng.gauss(0.0, 1.0) for _ in range(m)]
        dot = sum(u0[i] * v[i] for i in range(m))
        v = [v[i] - dot * u0[i] for i in range(m)]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm < 1e-12:
            return list(range(m))
        v = [x / nrm for x in v]
        for _ in range(20):
            w = [inv_sqrt[i] * v[i] for i in range(m)]
            ww = [inv_sqrt[i] * sum(Ws[i][j] * w[j] for j in range(m))
                  for i in range(m)]
            dot = sum(u0[i] * ww[i] for i in range(m))
            ww = [ww[i] - dot * u0[i] for i in range(m)]
            nrm = math.sqrt(sum(x * x for x in ww))
            if nrm < 1e-12:
                break
            v = [x / nrm for x in ww]
        return sorted(range(m), key=lambda i: v[i])

    def cluster_spectral(C_dp):
        pos = []
        Csym = [[0.0] * n for _ in range(n)]
        for i in range(n):
            Ci = Csym[i]
            for j in range(i + 1, n):
                c = 0.5 * (C_dp[i][j] + C_dp[j][i])
                Ci[j] = c
                Csym[j][i] = c
                if c > 0.0:
                    pos.append(c)
        if not pos:
            groups = [[] for _ in range(pp)]
            for i in range(n):
                groups[i % pp].append(i)
            return groups
        pos.sort()
        sigma = pos[len(pos) // 2]
        if sigma <= 0.0:
            sigma = 1.0
        W = [[0.0] * n for _ in range(n)]
        for i in range(n):
            Wi = W[i]
            Ci = Csym[i]
            for j in range(i + 1, n):
                w = math.exp(-Ci[j] / sigma)
                Wi[j] = w
                W[j][i] = w
        groups = [list(range(n))]
        while True:
            big = [g for g in groups if len(g) > dp]
            if not big:
                break
            g = max(big, key=len)
            groups.remove(g)
            m = len(g)
            k = m // dp
            left_k = k // 2
            if left_k < 1:
                left_k = 1
            right_k = k - left_k
            if right_k < 1:
                left_k = k - 1
                right_k = 1
            left_size = left_k * dp
            order = _fiedler_order(W, g)
            left = [g[i] for i in order[:left_size]]
            right = [g[i] for i in order[left_size:]]
            groups.append(left)
            groups.append(right)
        return groups

    # ---- Kernighan-Lin balanced bisection (pure Python) ----
    # Classic swap-based heuristic for balanced graph bisection: starting from
    # a random balanced split, repeatedly swap the pair (a in A, b in B) with
    # the largest gain g = D[a] + D[b] - 2*w[a][b] (D = external - internal
    # cost), lock the pair, and apply the prefix of swaps with the largest
    # cumulative gain.  Unlike proximity clustering (k-medoids) or spectral
    # bisection, KL explicitly optimises the partition boundary via pairwise
    # swaps, so it finds balanced cuts the other methods miss.  The edge weight
    # w[i][j] is the cost of cutting edge (i,j): cheap DP links get high cut
    # cost (kept together) while cheap pipeline links get low cut cost (cut).
    def _kl_bisect(W, nodes, left_size):
        m = len(nodes)
        if left_size <= 0 or left_size >= m:
            return list(nodes), []
        # KL is a local heuristic whose result depends on the initial balanced
        # split, so we run several random restarts and keep the split with the
        # smallest cut weight.  Restarts are capped for large m so the
        # construction stays within the wall-clock budget.
        restarts = 2 if m <= 64 else 1
        best_A = None
        best_B = None
        best_cut = float('inf')
        max_passes = 8 if m <= 64 else 5
        for _restart in range(restarts):
            perm = list(nodes)
            rng.shuffle(perm)
            Wl = [[W[u][v] for v in perm] for u in perm]
            part = [0] * m
            for i in range(left_size, m):
                part[i] = 1
            for _pass in range(max_passes):
                # D[i] = sum of external edge weights - sum of internal ones.
                D = [0.0] * m
                for i in range(m):
                    pi = part[i]
                    Wi = Wl[i]
                    s = 0.0
                    for j in range(m):
                        if i == j:
                            continue
                        s += Wi[j] if part[j] != pi else -Wi[j]
                    D[i] = s
                locked = [False] * m
                Dc = D[:]
                swap_pairs = []
                swap_gains = []
                for _step in range(min(left_size, m - left_size)):
                    best_g = -float('inf')
                    best_a = best_b = -1
                    for i in range(m):
                        if locked[i] or part[i] != 0:
                            continue
                        Di = Dc[i]
                        Wi = Wl[i]
                        for j in range(m):
                            if locked[j] or part[j] != 1:
                                continue
                            g = Di + Dc[j] - 2.0 * Wi[j]
                            if g > best_g:
                                best_g = g
                                best_a = i
                                best_b = j
                    if best_a < 0:
                        break
                    a, b = best_a, best_b
                    swap_pairs.append((a, b))
                    swap_gains.append(best_g)
                    locked[a] = True
                    locked[b] = True
                    Wa = Wl[a]
                    Wb = Wl[b]
                    for i in range(m):
                        if locked[i]:
                            continue
                        if part[i] == 0:
                            Dc[i] += 2.0 * Wa[i] - 2.0 * Wb[i]
                        else:
                            Dc[i] += 2.0 * Wb[i] - 2.0 * Wa[i]
                cum = 0.0
                best_cum = 0.0
                best_k = 0
                for k, g in enumerate(swap_gains):
                    cum += g
                    if cum > best_cum:
                        best_cum = cum
                        best_k = k + 1
                if best_k == 0:
                    break
                for k in range(best_k):
                    a, b = swap_pairs[k]
                    part[a] = 1
                    part[b] = 0
            # Cut weight of this restart's partition.
            cut = 0.0
            for i in range(m):
                for j in range(i + 1, m):
                    if part[i] != part[j]:
                        cut += Wl[i][j]
            if cut < best_cut:
                best_cut = cut
                best_A = [perm[i] for i in range(m) if part[i] == 0]
                best_B = [perm[i] for i in range(m) if part[i] == 1]
        return best_A, best_B

    def cluster_kl(W):
        """Recursive balanced KL bisection into pp groups of size dp.

        Each call splits the largest group into two balanced halves sized in
        multiples of dp, so the recursion terminates with exactly pp groups of
        size dp.  Falls back to a plain slice if KL ever returns an unbalanced
        split (defensive, should not happen on a complete graph).
        """
        groups = [list(range(n))]
        while True:
            big = [g for g in groups if len(g) > dp]
            if not big:
                break
            g = max(big, key=len)
            groups.remove(g)
            m = len(g)
            k = m // dp
            left_k = k // 2
            if left_k < 1:
                left_k = 1
            right_k = k - left_k
            if right_k < 1:
                left_k = k - 1
                right_k = 1
            left_size = left_k * dp
            A, B = _kl_bisect(W, g, left_size)
            if not A or not B or len(A) != left_size or len(A) + len(B) != m:
                A = g[:left_size]
                B = g[left_size:]
            groups.append(A)
            groups.append(B)
        return groups

    def build_kl_weight(dw, pw, gamma, sign=-1.0):
        """Combined DP+pipeline edge weight for KL bisection.

        The weight is the cost of cutting edge (i,j).  With sign=-1 (default)
        a cheap DP link (low dp_cost) gets high cut cost so it stays inside a
        stage, while the +gamma*pipe_cost term rewards cutting cheap pipeline
        links (cheap pipeline link -> low weight -> cut).  sign=+1 reproduces
        the literal idea formula (alpha*delay + beta/bw - gamma*pipeline
        desirability) for structural diversity.
        """
        W = [[0.0] * n for _ in range(n)]
        for i in range(n):
            Wi = W[i]
            for j in range(i + 1, n):
                base = delay[i][j] + delay[j][i]
                invbw = 1.0 / eff_bw[i][j] + 1.0 / eff_bw[j][i]
                dp = base + dw * invbw
                pc = base + pw * invbw
                w = sign * dp + gamma * pc
                Wi[j] = w
                W[j][i] = w
        return W

    # ---- stage ordering to minimise activation cost ----
    def order_groups(groups, C_pipe):
        k = len(groups)
        avg = [[0.0] * k for _ in range(k)]
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                tot = 0.0
                for u in groups[i]:
                    cu = C_pipe[u]
                    for v in groups[j]:
                        tot += cu[v]
                avg[i][j] = tot / (len(groups[i]) * len(groups[j]))
        best_order = None
        best_cost = float('inf')
        if k <= 6:
            for perm in itertools.permutations(range(k)):
                cst = sum(avg[perm[i]][perm[i + 1]] for i in range(k - 1))
                if cst < best_cost:
                    best_cost = cst
                    best_order = perm
        else:
            def _path_cost(order):
                return sum(avg[order[i]][order[i + 1]] for i in range(k - 1))

            def _two_opt(order):
                # 2-opt on the directed Hamiltonian path: reverse a segment
                # whenever it lowers the total consecutive-stage activation
                # cost.  The cost is asymmetric (delay[a][b] != delay[b][a]),
                # so the full path cost is recomputed after each reversal.
                improved = True
                while improved:
                    improved = False
                    cur_c = _path_cost(order)
                    for i in range(k - 1):
                        for j in range(i + 1, k):
                            cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                            cc = _path_cost(cand)
                            if cc < cur_c - 1e-12:
                                order = cand
                                cur_c = cc
                                improved = True
                return order

            for start in range(k):
                order = [start]
                unvisited = set(range(k)) - {start}
                while unvisited:
                    last = order[-1]
                    nxt = min(unvisited, key=lambda x: avg[last][x])
                    order.append(nxt)
                    unvisited.remove(nxt)
                order = _two_opt(order)
                cst = _path_cost(order)
                if cst < best_cost:
                    best_cost = cst
                    best_order = order
            for _ in range(10):
                order = list(range(k))
                rng.shuffle(order)
                order = _two_opt(order)
                cst = _path_cost(order)
                if cst < best_cost:
                    best_cost = cst
                    best_order = order
        return best_order

    # ---- build a rank_map, aligning replicas stage-by-stage ----
    def build_rank_map(groups, order, C_pipe):
        prev = list(groups[order[0]])
        prev.sort()
        stage_assign = [prev]
        for s_idx in range(1, pp):
            stage = order[s_idx]
            curr = groups[stage]
            mat = []
            for u in curr:
                row = []
                for v in prev:
                    row.append(C_pipe[v][u])
                mat.append(row)
            assignment = hungarian(mat)
            new_prev = [None] * dp
            for i, r in enumerate(assignment):
                if 0 <= r < dp:
                    new_prev[r] = curr[i]
            for r in range(dp):
                if new_prev[r] is None:
                    used = set(new_prev)
                    for u in curr:
                        if u not in used:
                            new_prev[r] = u
                            break
            stage_assign.append(new_prev)
            prev = new_prev
        rank_map = [0] * n
        for s_idx, stage in enumerate(order):
            for r in range(dp):
                rank_map[stage_assign[s_idx][r]] = r * pp + s_idx
        return rank_map

    # ---- cheap internal proxy objective (no cost_fn calls) ----
    def internal_cost(rm, dw=1600.0, pw=64.0, mode='sum'):
        stage_gpus = [[] for _ in range(pp)]
        for g in range(n):
            stage_gpus[rm[g] % pp].append(g)
        dp_vals = []
        for gs in stage_gpus:
            # DP gradient sync is hub-routed through replica 0, so the
            # binding term is the slowest spoke to the hub (both directions).
            # This matches the simulator's star aggregation exactly, whereas
            # the previous max-pairwise proxy overestimated the cost and
            # mis-directed the free polishing moves.
            hub = None
            for g in gs:
                if rm[g] // pp == 0:
                    hub = g
                    break
            mx = 0.0
            if hub is not None:
                for g in gs:
                    if g == hub:
                        continue
                    d = delay[g][hub] + dw / eff_bw[g][hub] + \
                        delay[hub][g] + dw / eff_bw[hub][g]
                    if d > mx:
                        mx = d
            dp_vals.append(mx)
        gpu_at = [[None] * pp for _ in range(dp)]
        for g in range(n):
            gpu_at[rm[g] // pp][rm[g] % pp] = g
        pipe_vals = []
        for rr in range(dp):
            chain = 0.0
            mx = 0.0
            for s in range(pp - 1):
                a = gpu_at[rr][s]
                b = gpu_at[rr][s + 1]
                d = 64.0 * ((delay[a][b] + pw / eff_bw[a][b]) +
                            (delay[b][a] + pw / eff_bw[b][a]))
                chain += d
                if d > mx:
                    mx = d
            pipe_vals.append(mx if mode == 'max' else chain)
        if mode == 'max':
            return (max(dp_vals) if dp_vals else 0.0) + \
                   (max(pipe_vals) if pipe_vals else 0.0)
        return sum(dp_vals) + sum(pipe_vals)

    def internal_polish(rm, iters, seed, dw=1600.0, pw=64.0, mode='sum'):
        r = random.Random(seed)
        cur = rm[:]
        cc = internal_cost(cur, dw, pw, mode)
        if n <= 24:
            improved = True
            while improved:
                improved = False
                best_swap = None
                best_swap_cost = cc
                for a in range(n):
                    for b in range(a + 1, n):
                        cur[a], cur[b] = cur[b], cur[a]
                        nc = internal_cost(cur, dw, pw, mode)
                        cur[a], cur[b] = cur[b], cur[a]
                        if nc < best_swap_cost:
                            best_swap_cost = nc
                            best_swap = (a, b)
                if best_swap is not None:
                    a, b = best_swap
                    cur[a], cur[b] = cur[b], cur[a]
                    cc = best_swap_cost
                    improved = True
            return cur
        for _ in range(iters):
            i = r.randrange(n)
            j = r.randrange(n)
            if i == j:
                continue
            cur[i], cur[j] = cur[j], cur[i]
            nc = internal_cost(cur, dw, pw, mode)
            if nc < cc:
                cc = nc
            else:
                cur[i], cur[j] = cur[j], cur[i]
        return cur

    # ---- QAP 2-opt ----
    def _qap_delta(p, a, b, A, B, m):
        pa = p[a]
        pb = p[b]
        if pa == pb:
            return 0.0
        d = 0.0
        Aa = A[a]
        Ab = A[b]
        Bpa = B[pa]
        Bpb = B[pb]
        for i in range(m):
            if i == a or i == b:
                continue
            pi = p[i]
            Bpi = B[pi]
            d += Aa[i] * (Bpb[pi] - Bpa[pi])
            d += Ab[i] * (Bpa[pi] - Bpb[pi])
            d += A[i][a] * (Bpi[pb] - Bpi[pa])
            d += A[i][b] * (Bpi[pa] - Bpi[pb])
        d += Aa[b] * (Bpb[pa] - Bpa[pb])
        d += Ab[a] * (Bpa[pb] - Bpb[pa])
        return d

    def qap_2opt(A, B, seed_perm, max_passes, sample, deadline):
        p = seed_perm[:]
        m = len(p)
        if m < 2:
            return p
        for _ in range(max_passes):
            if deadline is not None and time.time() > deadline:
                break
            improved = False
            if sample is not None and m > 32:
                pairs = []
                for _ in range(sample):
                    a = rng.randrange(m)
                    b = rng.randrange(m)
                    if a != b:
                        pairs.append((a, b))
            else:
                pairs = [(a, b) for a in range(m) for b in range(a + 1, m)]
            for (a, b) in pairs:
                if _qap_delta(p, a, b, A, B, m) < -1e-9:
                    p[a], p[b] = p[b], p[a]
                    improved = True
            if not improved:
                break
        return p

    def _qap_matrices(qw, gamma):
        A = [[0.0] * n for _ in range(n)]
        for i in range(n):
            Ai = A[i]
            for j in range(i + 1, n):
                v = 0.5 * (delay[i][j] + delay[j][i]) + \
                    qw * 0.5 * (1.0 / eff_bw[i][j] + 1.0 / eff_bw[j][i])
                Ai[j] = v
                A[j][i] = v
        B = [[0.0] * n for _ in range(n)]
        for r in range(n):
            Br = B[r]
            for s in range(r + 1, n):
                if r % pp == s % pp:
                    v = 1.0
                elif r // pp == s // pp and abs(r % pp - s % pp) == 1:
                    v = gamma
                else:
                    v = 0.0
                Br[s] = v
                B[s][r] = v
        return A, B

    # ---- candidate generation with diverse weight priors ----
    weight_sets = [
        (1600.0, 64.0), (800.0, 32.0), (3200.0, 128.0), (1600.0, 16.0),
        (6400.0, 64.0), (800.0, 128.0), (2400.0, 48.0), (1600.0, 256.0),
        (1200.0, 96.0), (4800.0, 32.0),
    ]
    modes = ['sum', 'max']
    # (sign, gamma) settings for the Kernighan-Lin combined DP+pipeline weight.
    # sign=-1 keeps cheap DP links together (high cut cost); gamma controls how
    # much cheap pipeline links are rewarded for being cut across stages.  A
    # wider sweep gives the cost_fn evaluation more partition diversity.
    kl_params = [(-1.0, 0.0), (-1.0, 1.0), (-1.0, 25.0), (1.0, 1.0),
                 (-1.0, 5.0), (-1.0, 0.1), (1.0, 0.0), (-1.0, 100.0)]
    num_candidates = min(20, max(5, budget // 20)) if budget > 0 else 0
    candidates = []
    for ci in range(num_candidates):
        if calls >= budget:
            break
        dw, pw = weight_sets[ci % len(weight_sets)]
        mode = modes[ci % len(modes)]
        C_dp, C_pipe = make_costs(dw, pw)
        # Alternate between k-medoids (local proximity), spectral Fiedler
        # bisection (global region structure) and Kernighan-Lin balanced
        # bisection (swap-based boundary optimisation) so the cost_fn
        # evaluation can pick whichever partition matches the topology.  The
        # three methods win on different regimes, so mixing them is strictly
        # better than any one alone.  KL gets half the candidate slots because
        # it dominates the large-N construction quality.
        if ci % 4 == 0:
            groups = cluster_kmedoids(C_dp)
        elif ci % 4 == 1:
            groups = cluster_spectral(C_dp)
        else:
            sg, gm = kl_params[ci % len(kl_params)]
            W_kl = build_kl_weight(dw, pw, gm, sg)
            groups = cluster_kl(W_kl)
        if groups is None:
            continue
        for _ in range(2):
            if calls >= budget:
                break
            order = order_groups(groups, C_pipe)
            if order is None:
                continue
            rm = build_rank_map(groups, order, C_pipe)
            rm = internal_polish(rm, 400 if n <= 64 else 200,
                                 rng.randrange(1 << 30), dw, pw, mode)
            c = cost(rm)
            if c != float('inf'):
                candidates.append((c, rm, (dw, pw, mode)))

    if not candidates:
        rm = list(range(n))
        rng.shuffle(rm)
        return rm

    candidates.sort(key=lambda x: x[0])
    best_cost = candidates[0][0]
    best_rm = candidates[0][1][:]
    best_weight = candidates[0][2]

    # adaptive top-up using the best weights
    topup = min(max(0, budget // 10), 4)
    for _ in range(topup):
        if calls >= budget:
            break
        dw, pw, mode = best_weight
        C_dp, C_pipe = make_costs(dw, pw)
        groups = cluster_spectral(C_dp)
        if groups is None:
            continue
        order = order_groups(groups, C_pipe)
        if order is None:
            continue
        rm = build_rank_map(groups, order, C_pipe)
        rm = internal_polish(rm, 600 if n <= 64 else 300,
                             rng.randrange(1 << 30), dw, pw, mode)
        c = cost(rm)
        if c < best_cost:
            best_cost = c
            best_rm = rm[:]

    # ---- QAP phase ----
    qap_variants = [
        (100.0, 0.02), (500.0, 0.05), (1600.0, 0.05), (4000.0, 0.10),
        (10000.0, 0.20), (1600.0, 0.50), (500.0, 0.10), (4000.0, 0.02),
    ]
    if n <= 16:
        qap_passes = 25
        qap_sample = None
    elif n <= 48:
        qap_passes = 12
        qap_sample = None
    elif n <= 96:
        qap_passes = 5
        qap_sample = 2500
    else:
        qap_passes = 4
        qap_sample = 2000
    qap_deadline = t_start + 12.0
    n_qap = min(len(qap_variants), max(1, (budget - calls) // 6))
    for qi in range(n_qap):
        if calls >= budget or time.time() > qap_deadline:
            break
        qw, gamma = qap_variants[qi]
        A, B = _qap_matrices(qw, gamma)
        C_dp, C_pipe = make_costs(qw, 64.0)
        # Alternate the QAP seed partition (k-medoids / spectral / KL) so all
        # structural priors are tried before the 2-opt refinement.  KL seeds
        # (breakthrough idea) for half the variants give the QAP 2-opt a
        # structurally stronger starting basin.
        if qi % 4 == 0:
            groups = cluster_kmedoids(C_dp)
        elif qi % 4 == 1:
            groups = cluster_spectral(C_dp)
        else:
            W_kl = build_kl_weight(qw, 64.0, 1.0, -1.0)
            groups = cluster_kl(W_kl)
        if groups is None:
            continue
        order = order_groups(groups, C_pipe)
        if order is None:
            continue
        seed_rm = build_rank_map(groups, order, C_pipe)
        refined = qap_2opt(A, B, seed_rm, qap_passes, qap_sample, qap_deadline)
        c = cost(refined)
        if c != float('inf') and c < best_cost:
            best_cost = c
            best_rm = refined[:]

    if calls < budget and time.time() < qap_deadline:
        qw = best_weight[0]
        A, B = _qap_matrices(qw, 0.05)
        refined = qap_2opt(A, B, best_rm, qap_passes, qap_sample, qap_deadline)
        c = cost(refined)
        if c != float('inf') and c < best_cost:
            best_cost = c
            best_rm = refined[:]

    # ---- link matrices for LNS / bottleneck re-optimisation ----
    _bw, _pw = best_weight[0], best_weight[1]
    DP_LINK = [[0.0] * n for _ in range(n)]
    PIPE_LINK = [[0.0] * n for _ in range(n)]
    for _a in range(n):
        for _b in range(n):
            if _a == _b:
                continue
            _base = delay[_a][_b] + delay[_b][_a]
            _inv = 1.0 / eff_bw[_a][_b] + 1.0 / eff_bw[_b][_a]
            DP_LINK[_a][_b] = _base + _bw * _inv
            PIPE_LINK[_a][_b] = 64.0 * (_base + _pw * _inv)

    def _rank_to_gpu(rm):
        r2g = [0] * n
        for g in range(n):
            r2g[rm[g]] = g
        return r2g

    def lns_ruin_recreate(rm):
        r2g = _rank_to_gpu(rm)
        kind = rng.random()
        if kind < 0.35:
            best_s = 0
            best_s_cost = -1.0
            for s in range(pp):
                gs = [g for g in range(n) if rm[g] % pp == s]
                hub = None
                for g in gs:
                    if rm[g] // pp == 0:
                        hub = g
                        break
                c = 0.0
                if hub is not None:
                    for g in gs:
                        if g == hub:
                            continue
                        d = DP_LINK[g][hub]
                        if d > c:
                            c = d
                if c > best_s_cost:
                    best_s_cost = c
                    best_s = s
            freed_ranks = [r for r in range(n) if r % pp == best_s]
        elif kind < 0.65:
            rr = rng.randrange(dp)
            freed_ranks = [rr * pp + s for s in range(pp)]
        else:
            k = max(2, int(n * (0.25 + 0.10 * rng.random())))
            k = min(k, n, 32)
            freed_ranks = rng.sample(range(n), k)
        freed_gpus = [r2g[r] for r in freed_ranks]
        freed_set = set(freed_gpus)
        k = len(freed_gpus)
        mat = [[0.0] * k for _ in range(k)]
        for i, g in enumerate(freed_gpus):
            for j, r in enumerate(freed_ranks):
                stage = r % pp
                others = [g2 for g2 in range(n)
                          if g2 != g and g2 not in freed_set
                          and rm[g2] % pp == stage]
                if not others:
                    others = [g2 for g2 in freed_gpus if g2 != g]
                tot = 0.0
                if r // pp == 0:
                    for g2 in others:
                        d = DP_LINK[g][g2]
                        if d > tot:
                            tot = d
                else:
                    best_d = None
                    for g2 in others:
                        d = DP_LINK[g][g2]
                        if best_d is None or d < best_d:
                            best_d = d
                    if best_d is not None:
                        tot = best_d
                if stage > 0:
                    g2 = r2g[r - 1]
                    if g2 not in freed_set:
                        tot += PIPE_LINK[g][g2]
                if stage < pp - 1:
                    g2 = r2g[r + 1]
                    if g2 not in freed_set:
                        tot += PIPE_LINK[g][g2]
                mat[i][j] = tot
        assignment = hungarian(mat)
        new_rm = rm[:]
        for i, j in enumerate(assignment):
            if 0 <= j < k:
                new_rm[freed_gpus[i]] = freed_ranks[j]
        return new_rm

    def bottleneck_reopt(rm, prefer='auto'):
        r2g_local = _rank_to_gpu(rm)
        worst_s = 0
        worst_s_cost = -1.0
        for s in range(pp):
            hub = r2g_local[s]
            c = 0.0
            for r in range(dp):
                g = r2g_local[r * pp + s]
                if g == hub:
                    continue
                d = DP_LINK[g][hub]
                if d > c:
                    c = d
            if c > worst_s_cost:
                worst_s_cost = c
                worst_s = s
        worst_r = 0
        worst_r_cost = -1.0
        for r in range(dp):
            c = 0.0
            for s in range(pp - 1):
                a = r2g_local[r * pp + s]
                b = r2g_local[r * pp + s + 1]
                c += PIPE_LINK[a][b]
            if c > worst_r_cost:
                worst_r_cost = c
                worst_r = r
        if prefer == 'stage':
            use_stage = True
        elif prefer == 'replica':
            use_stage = False
        else:
            use_stage = worst_s_cost >= worst_r_cost
        if use_stage:
            freed_ranks = [r * pp + worst_s for r in range(dp)]
        else:
            freed_ranks = [worst_r * pp + s for s in range(pp)]
        freed_gpus = [r2g_local[r] for r in freed_ranks]
        freed_set = set(freed_gpus)
        k = len(freed_gpus)
        mat = [[0.0] * k for _ in range(k)]
        for i, g in enumerate(freed_gpus):
            for j, r in enumerate(freed_ranks):
                stage = r % pp
                others = [g2 for g2 in range(n)
                          if g2 != g and g2 not in freed_set
                          and rm[g2] % pp == stage]
                if not others:
                    others = [g2 for g2 in freed_gpus if g2 != g]
                tot = 0.0
                if r // pp == 0:
                    for g2 in others:
                        d = DP_LINK[g][g2]
                        if d > tot:
                            tot = d
                else:
                    best_d = None
                    for g2 in others:
                        d = DP_LINK[g][g2]
                        if best_d is None or d < best_d:
                            best_d = d
                    if best_d is not None:
                        tot = best_d
                if stage > 0:
                    g2 = r2g_local[r - 1]
                    if g2 not in freed_set:
                        tot += PIPE_LINK[g][g2]
                if stage < pp - 1:
                    g2 = r2g_local[r + 1]
                    if g2 not in freed_set:
                        tot += PIPE_LINK[g][g2]
                mat[i][j] = tot
        assignment = hungarian(mat)
        new_rm = rm[:]
        for i, j in enumerate(assignment):
            if 0 <= j < k:
                new_rm[freed_gpus[i]] = freed_ranks[j]
        return new_rm

    # ---- bottleneck-targeted exact re-optimisation phase ----
    if n >= 24 and calls < budget:
        bn_budget = min(12, max(2, (budget - calls) // 8))
        stale = 0
        for bn_i in range(bn_budget):
            if calls >= budget or time.time() > t_start + 20.0:
                break
            prefer = 'stage' if bn_i % 2 == 0 else 'replica'
            cand = bottleneck_reopt(best_rm, prefer)
            c = cost(cand)
            if c == float('inf'):
                break
            if c < best_cost:
                best_cost = c
                best_rm = cand[:]
                stale = 0
            else:
                stale += 1
                if stale >= 2:
                    break

    # ---- Explicit per-stage min-max hub (1-center) selection ----
    # The simulator routes each stage's gradient sync through replica 0 (the
    # hub), so the DP cost of a stage is the radius of the star centered at its
    # hub, and the global DP term is the max over stages.  The Hungarian
    # alignment in build_rank_map chooses the hub implicitly (it optimizes the
    # pipeline link sum), which can pick a hub far from its stage's members.
    # This phase explicitly evaluates every member GPU of every stage as a
    # candidate hub by the exact star radius max_{spoke} DP_LINK[spoke][hub],
    # swaps the best candidates into replica 0, and accepts the placement with
    # the smallest max-mode surrogate.  It is decoupled from the sum-based
    # alignment, so it directly attacks the binding DP bottleneck.  Free (no
    # cost_fn calls) except for the final verification.
    if calls < budget and time.time() < t_start + 22.0:

        def _hub_radius(hub_gpu, member_gpus):
            """Exact star radius: max over spokes of DP_LINK[spoke][hub]."""
            r = 0.0
            for g in member_gpus:
                if g == hub_gpu:
                    continue
                d = DP_LINK[g][hub_gpu]
                if d > r:
                    r = d
            return r

        def hub_reopt(rm, top_k=2):
            """Explicit per-stage min-max hub (1-center) selection.

            For each stage, evaluate every member as a candidate hub by the
            exact star radius, then swap the best top_k candidates into
            replica 0 and accept the placement with the smallest max-mode
            surrogate.  The move only exchanges the rank of the candidate hub
            with the rank of the current hub, so the pipeline alignment of the
            remaining spokes is preserved (the hub swap local search below
            performs the coordinated re-alignment).  Free (no cost_fn calls).
            """
            cur_rm = rm[:]
            cur_score = internal_cost(cur_rm, _bw, _pw, 'max')
            for s in range(pp):
                r2g = _rank_to_gpu(cur_rm)
                members = [r2g[r * pp + s] for r in range(dp)]
                hub_scores = []
                for h in members:
                    hub_scores.append((_hub_radius(h, members), h))
                hub_scores.sort()
                old_hub = r2g[s]
                for _, cand_hub in hub_scores[:top_k]:
                    if cand_hub == old_hub:
                        continue
                    new_rm = cur_rm[:]
                    old_rank = new_rm[cand_hub]
                    new_rm[cand_hub] = s
                    new_rm[old_hub] = old_rank
                    sc = internal_cost(new_rm, _bw, _pw, 'max')
                    if sc < cur_score:
                        cur_score = sc
                        cur_rm = new_rm[:]
                        old_hub = cand_hub
            return cur_rm

        hub_cand = hub_reopt(best_rm, top_k=2)
        c = cost(hub_cand)
        if c != float('inf') and c < best_cost:
            best_cost = c
            best_rm = hub_cand[:]

        # Coordinated 'hub swap' local search: exchange the hub of the worst
        # stage (largest star radius) with its farthest spoke, which directly
        # shrinks the binding DP term.  Each candidate is verified with
        # cost_fn, so it can only improve the incumbent.
        hub_swap_budget = min(6, max(1, (budget - calls) // 8))
        for _hs in range(hub_swap_budget):
            if calls >= budget or time.time() > t_start + 23.0:
                break
            r2g = _rank_to_gpu(best_rm)
            worst_s = 0
            worst_r = -1.0
            for s in range(pp):
                members = [r2g[r * pp + s] for r in range(dp)]
                rad = _hub_radius(r2g[s], members)
                if rad > worst_r:
                    worst_r = rad
                    worst_s = s
            members = [r2g[r * pp + s] for r in range(dp)]
            hub = r2g[worst_s]
            farthest = hub
            farthest_d = -1.0
            for g in members:
                if g == hub:
                    continue
                d = DP_LINK[g][hub]
                if d > farthest_d:
                    farthest_d = d
                    farthest = g
            if farthest == hub:
                break
            cand = best_rm[:]
            hr = best_rm[hub]
            fr = best_rm[farthest]
            cand[hub] = fr
            cand[farthest] = hr
            c = cost(cand)
            if c == float('inf'):
                break
            if c < best_cost:
                best_cost = c
                best_rm = cand[:]

    # ---- Bottleneck lexicographic threshold-descent tabu search ----
    # The calibrated simulator is dominated by a MAX over two binding terms:
    # the slowest DP stage (hub star radius) and the slowest pipeline replica
    # chain.  The global search above (QAP, SA) mostly optimises a SUM
    # surrogate, which mismatches this max semantics and lets the worst
    # stage / replica stay bad.  This phase builds the max-mode surrogate
    # explicitly as a sorted-descending vector of terms (one DP term per
    # stage = hub star radius, one pipeline term per replica = max consecutive
    # activation link) and searches for placements whose sorted term vector is
    # lexicographically smallest, using a tabu list and coordinated moves
    # (same-stage swaps, explicit hub reassignment, cross-stage swaps).  A
    # threshold-descent outer loop fixes a target T and accepts moves that
    # reduce the count of terms >= T, lowering T whenever the count reaches
    # zero.  Seeded from the incumbent and verified with cost_fn, so it can
    # only improve the result.
    if calls < budget and time.time() < t_start + 21.0:

        def _bottleneck_terms(rm):
            """Sorted-descending vector of the max-mode bottleneck terms:
            one DP term per stage (hub star radius) and one pipeline term per
            replica (max consecutive activation link)."""
            r2g = [0] * n
            for g in range(n):
                r2g[rm[g]] = g
            ts = []
            for s in range(pp):
                hub = r2g[s]
                mx = 0.0
                for r in range(dp):
                    g = r2g[r * pp + s]
                    if g == hub:
                        continue
                    d = DP_LINK[g][hub]
                    if d > mx:
                        mx = d
                ts.append(mx)
            for r in range(dp):
                mx = 0.0
                for s in range(pp - 1):
                    a = r2g[r * pp + s]
                    b = r2g[r * pp + s + 1]
                    d = PIPE_LINK[a][b]
                    if d > mx:
                        mx = d
                ts.append(mx)
            return ts

        def _tabu_search(seed, max_iters, deadline):
            """Lexicographic threshold-descent tabu search on the max-mode
            bottleneck surrogate (free, no cost_fn calls).

            The acceptance key is (count of terms >= T, lexicographic sorted
            term vector): the threshold T descends whenever no term is >= T,
            so the search first drives the largest term down, then the second
            largest, etc.  A tabu list forbids recently swapped GPU pairs, with
            aspiration on the global best.  Moves mix same-stage swaps (which
            re-align replicas / change the hub), explicit hub reassignment
            (swap the replica-0 GPU of a stage with a spoke), and cross-stage
            swaps (which change the partition)."""
            cur = seed[:]
            cur_terms = sorted(_bottleneck_terms(cur), reverse=True)
            best_local = cur[:]
            best_local_terms = cur_terms[:]
            tabu = {}
            tenure = max(4, n // 2)
            n_cand = min(48, max(16, n))
            T = cur_terms[0] if cur_terms else 0.0
            it = 0
            stale = 0
            while it < max_iters and time.time() < deadline:
                it += 1
                r2g = [0] * n
                for g in range(n):
                    r2g[cur[g]] = g
                cands = set()
                for _ in range(n_cand):
                    u = rng.random()
                    if u < 0.35:
                        # Same-stage swap (re-aligns replicas / changes hub).
                        s = rng.randrange(pp)
                        members = [r2g[r * pp + s] for r in range(dp)]
                        if len(members) >= 2:
                            a = members[rng.randrange(len(members))]
                            b = members[rng.randrange(len(members))]
                            if a != b:
                                cands.add((min(a, b), max(a, b)))
                    elif u < 0.55:
                        # Explicit hub reassignment.
                        s = rng.randrange(pp)
                        hub = r2g[s]
                        r = rng.randrange(dp)
                        spoke = r2g[r * pp + s]
                        if hub != spoke:
                            cands.add((min(hub, spoke), max(hub, spoke)))
                    else:
                        # Cross-stage swap (changes the partition).
                        a = rng.randrange(n)
                        b = rng.randrange(n)
                        if a != b:
                            cands.add((min(a, b), max(a, b)))
                best_move = None
                best_key = None
                for (i, j) in cands:
                    cur[i], cur[j] = cur[j], cur[i]
                    new_terms = sorted(_bottleneck_terms(cur), reverse=True)
                    cur[i], cur[j] = cur[j], cur[i]
                    is_tabu = tabu.get((i, j), 0) > it
                    if is_tabu and not (new_terms < best_local_terms):
                        continue
                    new_count = 0
                    for t in new_terms:
                        if t >= T:
                            new_count += 1
                    key = (new_count, new_terms)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_move = (i, j)
                if best_move is None:
                    break
                i, j = best_move
                cur[i], cur[j] = cur[j], cur[i]
                cur_terms = sorted(_bottleneck_terms(cur), reverse=True)
                tabu[(i, j)] = it + tenure
                tabu[(j, i)] = it + tenure
                if cur_terms < best_local_terms:
                    best_local_terms = cur_terms[:]
                    best_local = cur[:]
                    stale = 0
                else:
                    stale += 1
                # Threshold descent: lower T whenever no term is >= T.
                new_count = 0
                for t in cur_terms:
                    if t >= T:
                        new_count += 1
                if new_count == 0:
                    below = [t for t in cur_terms if t < T]
                    if below:
                        T = max(below)
                elif stale > 25:
                    # Diversification: re-attack the current largest term.
                    T = cur_terms[0]
                    stale = 0
            return best_local

        tabu_deadline = t_start + 25.0
        if n <= 16:
            tabu_iters = 80
        elif n <= 48:
            tabu_iters = 160
        else:
            tabu_iters = 240
        cand_rm = _tabu_search(best_rm, tabu_iters, tabu_deadline)
        c = cost(cand_rm)
        if c != float('inf') and c < best_cost:
            best_cost = c
            best_rm = cand_rm[:]
        # A second, independent run from a perturbed incumbent adds diversity
        # at the cost of one more verification call.
        if calls + 1 <= budget and time.time() < tabu_deadline:
            pert = best_rm[:]
            for _ in range(4 + rng.randrange(4)):
                a = rng.randrange(n)
                b = rng.randrange(n)
                pert[a], pert[b] = pert[b], pert[a]
            cand_rm2 = _tabu_search(pert, tabu_iters, tabu_deadline)
            c2 = cost(cand_rm2)
            if c2 != float('inf') and c2 < best_cost:
                best_cost = c2
                best_rm = cand_rm2[:]

    # ---- Pareto archive over the two binding bottleneck terms ----
    # The calibrated simulator's cost is dominated by a MAX over the slowest
    # DP stage (hub star radius) and the slowest pipeline replica chain, but
    # the scalar-surrogate phases above (QAP, SA, even the lexicographic tabu
    # search, which keeps only ONE trajectory) collapse these into a single
    # key.  This phase instead maintains a bounded Pareto archive of
    # placements that are non-dominated on the sorted-descending vector of
    # per-stage DP radii and per-replica pipeline chain costs.  Local moves
    # (same-stage swaps, explicit hub reassignment, cross-stage swaps,
    # multi-swap perturbations) are accepted when the resulting vector is
    # lexicographically smaller than its source entry or non-dominated by
    # every archive entry; new non-dominated placements are inserted and
    # dominated ones pruned (epsilon-dominance keeps the archive bounded to
    # ~32 entries).  Only the archive entries with the smallest largest term
    # are verified with cost_fn, so the budget goes to the placements that
    # directly attack the binding max term.  The archive is seeded from the
    # incumbent, so it can only improve the result.
    if calls < budget and time.time() < t_start + 26.0:

        def _pareto_terms(rm):
            """Sorted-descending vector of per-stage DP hub-star radii and
            per-replica pipeline chain costs (the two binding max terms)."""
            r2g = [0] * n
            for g in range(n):
                r2g[rm[g]] = g
            ts = []
            for s in range(pp):
                hub = r2g[s]
                mx = 0.0
                for r in range(dp):
                    g = r2g[r * pp + s]
                    if g == hub:
                        continue
                    d = DP_LINK[g][hub]
                    if d > mx:
                        mx = d
                ts.append(mx)
            for r in range(dp):
                mx = 0.0
                for s in range(pp - 1):
                    a = r2g[r * pp + s]
                    b = r2g[r * pp + s + 1]
                    d = PIPE_LINK[a][b]
                    if d > mx:
                        mx = d
                ts.append(mx)
            ts.sort(reverse=True)
            return ts

        def _dominates(v1, v2):
            """True if v1 <= v2 componentwise and strictly < somewhere."""
            lt = False
            for a, b in zip(v1, v2):
                if a > b + 1e-9:
                    return False
                if a < b - 1e-9:
                    lt = True
            return lt

        def _eps_key(v, eps=0.01):
            """Epsilon-dominance bucket key so near-duplicate vectors collapse."""
            return tuple(int(x / eps) for x in v)

        _ARCHIVE_CAP = 32
        _archive = []

        def _archive_insert(_archive, rm):
            v = _pareto_terms(rm)
            for (av, _arm) in _archive:
                if _dominates(av, v):
                    return _archive
            new_archive = [(av, arm) for (av, arm) in _archive
                           if not _dominates(v, av)]
            keys = {_eps_key(av) for (av, _) in new_archive}
            if _eps_key(v) not in keys:
                new_archive.append((v, rm[:]))
            new_archive.sort(key=lambda x: x[0])
            return new_archive[:_ARCHIVE_CAP]

        _archive = _archive_insert(_archive, best_rm)
        # Seed with a few perturbations of the incumbent for diversity so the
        # archive does not start as a single point.
        for _seed_i in range(min(4, max(1, budget // 20))):
            seed_rm = best_rm[:]
            for _ in range(2 + rng.randrange(4)):
                a = rng.randrange(n)
                b = rng.randrange(n)
                seed_rm[a], seed_rm[b] = seed_rm[b], seed_rm[a]
            _archive = _archive_insert(_archive, seed_rm)

        # Pareto-guided local search: explore the neighbourhood of archive
        # entries, accepting moves whose term vector is lexicographically
        # smaller than its source or non-dominated by the archive.  This
        # preserves diverse trade-off placements so whichever term actually
        # dominates the simulator is covered.
        pareto_iters = 400 if n <= 64 else 800
        for _pi in range(pareto_iters):
            if time.time() > t_start + 27.5:
                break
            if not _archive:
                break
            src_v, src_rm = _archive[rng.randrange(len(_archive))]
            cand = src_rm[:]
            u = rng.random()
            if u < 0.35:
                # Same-stage swap: re-aligns replicas / changes the hub.
                s = rng.randrange(pp)
                r2g = _rank_to_gpu(cand)
                members = [r2g[r * pp + s] for r in range(dp)]
                if len(members) < 2:
                    continue
                a = members[rng.randrange(len(members))]
                b = members[rng.randrange(len(members))]
                cand[a], cand[b] = cand[b], cand[a]
            elif u < 0.55:
                # Explicit hub reassignment: swap replica-0 GPU with a spoke.
                s = rng.randrange(pp)
                r2g = _rank_to_gpu(cand)
                hub = r2g[s]
                r = rng.randrange(dp)
                spoke = r2g[r * pp + s]
                if hub == spoke:
                    continue
                cand[hub], cand[spoke] = cand[spoke], cand[hub]
            elif u < 0.75:
                # Cross-stage swap: changes the partition.
                a = rng.randrange(n)
                b = rng.randrange(n)
                if a == b:
                    continue
                cand[a], cand[b] = cand[b], cand[a]
            else:
                # Multi-swap perturbation for diversification.
                for _ in range(2 + rng.randrange(3)):
                    a = rng.randrange(n)
                    b = rng.randrange(n)
                    cand[a], cand[b] = cand[b], cand[a]
            v = _pareto_terms(cand)
            if v < src_v:
                _archive = _archive_insert(_archive, cand)
            else:
                dominated = False
                for (av, _arm) in _archive:
                    if _dominates(av, v):
                        dominated = True
                        break
                if not dominated:
                    _archive = _archive_insert(_archive, cand)

        # Verify the most promising archive entries (smallest largest term,
        # then second-largest, etc.) with cost_fn.  The archive is sorted by
        # the sorted-descending vector, so the first entries have the smallest
        # binding max term -- exactly the placements the scalar surrogate
        # underestimates.  The verification budget is capped tightly so the
        # downstream SA still receives the bulk of the remaining budget.
        n_verify = min(5, len(_archive), max(1, (budget - calls) // 12))
        for (av, arm) in _archive[:n_verify]:
            if calls >= budget:
                break
            c = cost(arm)
            if c == float('inf'):
                break
            if c < best_cost:
                best_cost = c
                best_rm = arm[:]

    # ---- Beam search over incremental (stage, replica) cell assignment ----
    # A fundamentally different search paradigm from the single-trajectory SA,
    # the population-based GRASP and the randomized constructions above:
    # instead of sampling random placements, we systematically explore the
    # construction tree with bounded width.  Cells are processed in
    # replica-major order so the stage hubs (replica 0) and pipeline-adjacent
    # cells are filled first, since these dominate the max-mode bottleneck.
    # Each beam entry is a partial placement; at every cell we expand each
    # entry by trying the top-m cheapest unplaced GPUs under the incremental
    # surrogate (sum of DP_LINK to already-placed same-stage GPUs + PIPE_LINK
    # to already-placed adjacent-stage neighbours in the same replica), then
    # keep the K best entries.  A cheap lower bound (the sum over unplaced
    # GPUs of their minimum possible per-cell contribution) is used as a
    # secondary key so that expansions which leave cheap future options
    # survive the beam cut, effectively pruning branches that cannot beat the
    # incumbent.  The best beam placement is verified with one cost_fn call
    # and fed into the existing polishing phases.
    if calls < budget and time.time() < t_start + 26.0:
        # Per-GPU minimum link costs for the lower-bound tie-breaker.
        min_dp = [0.0] * n
        min_pipe = [0.0] * n
        for g in range(n):
            md = float('inf')
            mp = float('inf')
            for g2 in range(n):
                if g2 == g:
                    continue
                if DP_LINK[g][g2] < md:
                    md = DP_LINK[g][g2]
                if PIPE_LINK[g][g2] < mp:
                    mp = PIPE_LINK[g][g2]
            min_dp[g] = md if md != float('inf') else 0.0
            min_pipe[g] = mp if mp != float('inf') else 0.0

        # Beam width and branching factor scale down with N so the O(N^2 K)
        # construction stays inside the wall-clock budget.
        if n <= 16:
            beam_width, top_m = 16, 8
        elif n <= 48:
            beam_width, top_m = 12, 6
        elif n <= 96:
            beam_width, top_m = 8, 4
        else:
            beam_width, top_m = 6, 3

        # Replica-major cell order: hubs (replica 0) fill first, then the
        # pipeline-adjacent cells of each subsequent replica.
        cell_order = []
        for r in range(dp):
            for s in range(pp):
                cell_order.append((r, s))

        def beam_search_construct(bw, tm):
            """Deterministic beam search over incremental cell assignment.

            Returns a valid rank_map (every cell filled exactly once).  The
            beam is a list of (score, placed, used) entries where
            placed[cell_idx] is the GPU at that cell (-1 if empty) and
            used[gpu] is a boolean.  Expansions are scored by the incremental
            surrogate and ranked by (score, admissible lower bound); the best
            bw entries survive each cell.  This is a systematic tree search
            rather than a randomized construction, so it explores basins the
            stochastic phases never reach.
            """
            beam = [(0.0, [-1] * n, [False] * n)]
            for (r, s) in cell_order:
                cell_idx = r * pp + s
                new_beam = []
                for (score, placed, used) in beam:
                    unplaced = [g for g in range(n) if not used[g]]
                    if not unplaced:
                        new_beam.append((score, placed, used, score))
                        continue
                    # Pipeline neighbours already placed: same replica,
                    # adjacent stage.  Under replica-major order only (r, s-1)
                    # is placed when we reach (r, s).
                    pipe_neighbors = []
                    if s > 0:
                        ng = placed[r * pp + (s - 1)]
                        if ng >= 0:
                            pipe_neighbors.append(ng)
                    # DP neighbours already placed: same stage, any replica.
                    dp_neighbors = []
                    for r2 in range(dp):
                        if r2 == r:
                            continue
                        ng = placed[r2 * pp + s]
                        if ng >= 0:
                            dp_neighbors.append(ng)
                    cands = []
                    for g in unplaced:
                        c = 0.0
                        for ng in dp_neighbors:
                            c += DP_LINK[g][ng]
                        for ng in pipe_neighbors:
                            c += PIPE_LINK[g][ng]
                        cands.append((c, g))
                    cands.sort()
                    for (c, g) in cands[:tm]:
                        new_score = score + c
                        # Lower bound on the remaining cost: every still
                        # unplaced GPU must eventually pay at least its
                        # minimum possible per-cell contribution.
                        lb = new_score
                        for g2 in unplaced:
                            if g2 != g:
                                lb += min_dp[g2] + min_pipe[g2]
                        new_placed = placed[:]
                        new_used = used[:]
                        new_placed[cell_idx] = g
                        new_used[g] = True
                        new_beam.append((new_score, new_placed, new_used, lb))
                if not new_beam:
                    break
                # Rank by score, breaking ties by the lower bound, then keep
                # the best bw entries (this is the beam cut = pruning).
                new_beam.sort(key=lambda x: (x[0], x[3]))
                beam = [(sc, pl, us) for (sc, pl, us, _lb) in new_beam[:bw]]
            best_placed = beam[0][1]
            rm = [0] * n
            for cell_idx in range(n):
                g = best_placed[cell_idx]
                rm[g] = cell_idx
            return rm

        beam_rm = beam_search_construct(beam_width, top_m)
        # Free proxy polish before spending a cost_fn call.
        beam_rm = internal_polish(beam_rm, 300 if n <= 64 else 150,
                                  rng.randrange(1 << 30),
                                  best_weight[0], best_weight[1], best_weight[2])
        c = cost(beam_rm)
        if c != float('inf') and c < best_cost:
            best_cost = c
            best_rm = beam_rm[:]

        # A second beam run with a DP-heavy weight prior adds structural
        # diversity at the cost of one more verification call.
        if calls < budget and time.time() < t_start + 27.0:
            DP_LINK2 = [[0.0] * n for _ in range(n)]
            PIPE_LINK2 = [[0.0] * n for _ in range(n)]
            _bw2 = best_weight[0] * 2.0
            for _a in range(n):
                for _b in range(n):
                    if _a == _b:
                        continue
                    _base2 = delay[_a][_b] + delay[_b][_a]
                    _inv2 = 1.0 / eff_bw[_a][_b] + 1.0 / eff_bw[_b][_a]
                    DP_LINK2[_a][_b] = _base2 + _bw2 * _inv2
                    PIPE_LINK2[_a][_b] = 64.0 * (_base2 + best_weight[1] * _inv2)
            # Swap in the DP-heavy matrices, run the beam, then restore.
            DP_LINK, DP_LINK2 = DP_LINK2, DP_LINK
            PIPE_LINK, PIPE_LINK2 = PIPE_LINK2, PIPE_LINK
            beam_rm2 = beam_search_construct(beam_width, top_m)
            DP_LINK, DP_LINK2 = DP_LINK2, DP_LINK
            PIPE_LINK, PIPE_LINK2 = PIPE_LINK2, PIPE_LINK
            beam_rm2 = internal_polish(beam_rm2, 300 if n <= 64 else 150,
                                       rng.randrange(1 << 30),
                                       best_weight[0], best_weight[1],
                                       best_weight[2])
            c2 = cost(beam_rm2)
            if c2 != float('inf') and c2 < best_cost:
                best_cost = c2
                best_rm = beam_rm2[:]

    # ---- GRASP + elite path relinking ----
    # Population-based global search that complements the single-trajectory SA.
    # Many randomized greedy constructions (GRASP) assign GPUs one at a time to
    # the (stage, replica) cell minimizing an incremental surrogate (DP spoke
    # cost to already-placed same-stage GPUs + pipeline link cost to
    # already-placed adjacent-replica neighbours) with a randomized restricted
    # candidate list, producing structurally diverse starts.  Each construction
    # is refined with the free proxy 2-opt and verified with one cost_fn call;
    # the best placements form an elite set.  Path relinking then walks from
    # one elite placement towards another, fixing one differing rank per step,
    # verified with cost_fn, adding diversity to the elite set.
    elite_size = 8

    def grasp_construct(alpha):
        rank_to_gpu = [None] * n
        gpu_to_rank = [None] * n
        order = list(range(n))
        rng.shuffle(order)
        for g in order:
            dp_stage = [0.0] * pp
            for r2 in range(n):
                g2 = rank_to_gpu[r2]
                if g2 is not None:
                    dp_stage[r2 % pp] += DP_LINK[g][g2]
            cands = []
            for r in range(n):
                if rank_to_gpu[r] is not None:
                    continue
                stage = r % pp
                replica = r // pp
                cst = dp_stage[stage]
                if replica > 0:
                    g2 = rank_to_gpu[(replica - 1) * pp + stage]
                    if g2 is not None:
                        cst += PIPE_LINK[g][g2]
                if replica < dp - 1:
                    g2 = rank_to_gpu[(replica + 1) * pp + stage]
                    if g2 is not None:
                        cst += PIPE_LINK[g][g2]
                cands.append((cst, r))
            if not cands:
                break
            cands.sort()
            k = max(1, int(alpha * len(cands)))
            _, r = cands[rng.randrange(k)]
            rank_to_gpu[r] = g
            gpu_to_rank[g] = r
        return gpu_to_rank

    def path_relink(p_src, src_cost, p_tgt, max_steps, deadline):
        cur = p_src[:]
        best = cur[:]
        best_c = src_cost
        steps = 0
        while steps < max_steps and time.time() < deadline:
            diff = -1
            for i in range(n):
                if cur[i] != p_tgt[i]:
                    diff = i
                    break
            if diff < 0:
                break
            target_rank = p_tgt[diff]
            j = -1
            for k2 in range(n):
                if cur[k2] == target_rank:
                    j = k2
                    break
            if j < 0 or j == diff:
                break
            cur[diff], cur[j] = cur[j], cur[diff]
            steps += 1
            c = cost(cur)
            if c == float('inf'):
                break
            if c < best_c:
                best_c = c
                best = cur[:]
        return best, best_c

    def _elite_insert(elite, c, rm):
        elite.append((c, rm[:]))
        elite.sort(key=lambda x: x[0])
        seen = set()
        ne = []
        for (cc, rr) in elite:
            key = tuple(rr)
            if key in seen:
                continue
            seen.add(key)
            ne.append((cc, rr))
        return ne[:elite_size]

    if calls < budget and time.time() < t_start + 24.0:
        elite = []
        available = max(0, budget - calls)
        sa_reserve = max(2, available // 4)
        grasp_total = max(2, available - sa_reserve)
        # GRASP construction is O(n^2) per build, so it is most valuable for
        # small / medium N where many diverse starts can be explored cheaply.
        # For large N the same cost_fn budget is better spent on SA, so the
        # number of GRASP starts and relinking steps shrinks with N.
        if n <= 64:
            n_grasp = min(16, max(4, grasp_total // 2))
            pr_cap = 20
        else:
            n_grasp = min(6, max(2, grasp_total // 4))
            pr_cap = 6
        max_steps = min(n, 10)
        grasp_deadline = t_start + 26.0
        for _gi in range(n_grasp):
            if calls >= budget or time.time() > grasp_deadline:
                break
            alpha = 0.1 + 0.5 * rng.random()
            rm = grasp_construct(alpha)
            rm = internal_polish(rm, 400 if n <= 64 else 200,
                                 rng.randrange(1 << 30),
                                 best_weight[0], best_weight[1], best_weight[2])
            c = cost(rm)
            if c == float('inf'):
                break
            if c < best_cost:
                best_cost = c
                best_rm = rm[:]
            elite = _elite_insert(elite, c, rm)
        pr_count = 0
        while (pr_count < pr_cap and len(elite) >= 2
               and calls < budget - sa_reserve
               and time.time() < grasp_deadline):
            i1 = rng.randrange(len(elite))
            i2 = rng.randrange(len(elite))
            if i1 == i2:
                continue
            src_c, p_src = elite[i1]
            p_tgt = elite[i2][1]
            bi, bic = path_relink(p_src, src_c, p_tgt, max_steps, grasp_deadline)
            pr_count += 1
            if bic < best_cost:
                best_cost = bic
                best_rm = bi[:]
            elite = _elite_insert(elite, bic, bi)

    # ---- simulated annealing with LNS moves ----
    # Start the SA from the best placement found so far.  If the Pareto
    # archive phase ran, its top entry (smallest binding max term) is a
    # strong, structurally diverse seed that the scalar surrogate phases
    # may not have reached; we prefer it whenever it is at least as good on
    # the max-mode surrogate.
    cur_rm = best_rm[:]
    cur_cost = best_cost
    T = max(1e-9, abs(cur_cost) * 0.01)
    remaining = max(1, budget - calls)
    if n <= 16:
        sa_budget = max(1, remaining // 6)
    elif n <= 32:
        sa_budget = max(1, remaining // 4)
    elif n <= 48:
        sa_budget = max(1, (3 * remaining) // 4)
    else:
        sa_budget = remaining
    decay = (1e-4) ** (1.0 / max(1, sa_budget)) if sa_budget > 1 else 0.5
    sa_end = calls + sa_budget
    while calls < min(budget, sa_end):
        if rng.random() < 0.25:
            new_rm = lns_ruin_recreate(cur_rm)
            c = cost(new_rm)
            if c == float('inf'):
                break
            delta = c - cur_cost
            if delta <= 0.0:
                cur_rm = new_rm
                cur_cost = c
                if c < best_cost:
                    best_cost = c
                    best_rm = new_rm[:]
            elif T > 1e-12 and rng.random() < math.exp(-delta / T):
                cur_rm = new_rm
                cur_cost = c
            T *= decay
            continue
        if rng.random() < 0.3:
            s = rng.randrange(pp)
            members = [g for g in range(n) if cur_rm[g] % pp == s]
            if len(members) < 2:
                continue
            i = members[rng.randrange(len(members))]
            j = members[rng.randrange(len(members))]
        else:
            i = rng.randrange(n)
            j = rng.randrange(n)
        if i == j:
            continue
        cur_rm[i], cur_rm[j] = cur_rm[j], cur_rm[i]
        c = cost(cur_rm)
        if c == float('inf'):
            break
        delta = c - cur_cost
        if delta <= 0.0:
            cur_cost = c
            if c < best_cost:
                best_cost = c
                best_rm = cur_rm[:]
        else:
            if T > 1e-12 and rng.random() < math.exp(-delta / T):
                cur_cost = c
            else:
                cur_rm[i], cur_rm[j] = cur_rm[j], cur_rm[i]
        T *= decay

    # ---- final best-improvement 2-opt ----
    if n <= 48:
        improved = True
        while improved and calls < budget:
            improved = False
            best_swap = None
            best_swap_cost = best_cost
            if n <= 16:
                pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
            else:
                pair_set = set()
                target = min(n * (n - 1) // 2, max(0, budget - calls))
                tries = 0
                while len(pair_set) < target and tries < target * 4 + 16:
                    a = rng.randrange(n)
                    b = rng.randrange(n)
                    tries += 1
                    if a != b:
                        pair_set.add((min(a, b), max(a, b)))
                pairs = list(pair_set)
            for (a, b) in pairs:
                if calls >= budget:
                    break
                best_rm[a], best_rm[b] = best_rm[b], best_rm[a]
                c = cost(best_rm)
                if c < best_swap_cost:
                    best_swap_cost = c
                    best_swap = (a, b)
                best_rm[a], best_rm[b] = best_rm[b], best_rm[a]
            if best_swap is not None:
                a, b = best_swap
                best_rm[a], best_rm[b] = best_rm[b], best_rm[a]
                best_cost = best_swap_cost
                improved = True

    # ---- proxy-guided ILS for small N ----
    if n <= 24:
        dw, pw, mode = best_weight
        ils_iters = min(20, max(0, budget - calls))
        for _ in range(ils_iters):
            if calls >= budget:
                break
            cand = best_rm[:]
            n_pert = 4 + rng.randrange(3)
            for _ in range(n_pert):
                a = rng.randrange(n)
                b = rng.randrange(n)
                cand[a], cand[b] = cand[b], cand[a]
            cand = internal_polish(cand, 0, rng.randrange(1 << 30), dw, pw, mode)
            c = cost(cand)
            if c == float('inf'):
                break
            if c < best_cost:
                best_cost = c
                best_rm = cand[:]

    return best_rm
# EVOLVE-BLOCK-END
