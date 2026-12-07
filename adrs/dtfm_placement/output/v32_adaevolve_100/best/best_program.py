"""GPU placement for DT-FM: assign N GPUs to (pipeline stage, data-parallel replica).

A placement is a rank_map: rank_map[gpu] = rank, with stage = rank % pp and replica = rank // pp.
GPUs that share a stage form one data-parallel group (gradient sync every iteration); GPUs with the
same replica index form one pipeline (activations flow stage 0 -> 1 -> ... -> pp-1).

Structure-aware greedy construction + heuristic-guided local search.  The network matrices are
used to build a link-cost heuristic that models the TCP-window-limited effective bandwidth.  A
greedy assignment fills the (stage, replica) grid by repeatedly placing the GPU that minimises the
incremental link cost to already-placed neighbours.  Several initialisations with different
delay/bandwidth trade-offs are evaluated with cost_fn, and the best is refined by a local search
that pre-filters swap moves with the heuristic and only spends cost_fn calls on the most promising
candidates.
"""
import random


# EVOLVE-BLOCK-START
def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    """Return a rank_map (a permutation of 0..pp*dp-1) with low predicted iteration time.

    delay_ms[i][j], bandwidth_gbps[i][j]: link from GPU i to GPU j.
    cost_fn(rank_map) -> predicted seconds per training iteration. Each call counts toward `budget`;
    calling it more than `budget` times raises an error, so stop before that.
    """
    import math
    n = pp * dp
    calls = 0
    # DP gradient sync overlaps only partly with the CPU optimizer, so a slow
    # data-parallel link is more costly per byte than a pipeline activation
    # transfer (which overlaps almost fully with compute).  Weight DP edges
    # more heavily in the surrogate heuristic and in the LSA cost.
    DP_W = 2.0

    def cost(rm):
        nonlocal calls
        if calls >= budget:
            raise RuntimeError("cost_fn budget exceeded")
        calls += 1
        return cost_fn(rm)

    # ------------------------------------------------------------------
    # Link-cost heuristic
    # ------------------------------------------------------------------
    def make_link_cost(weight_bw):
        """Return an n x n matrix of heuristic link costs.

        The effective bandwidth is limited by the TCP window: min(bw, 10MB / round-trip time).
        With rtt = 2 * delay_ms, this is min(bw, 5 / delay_ms) in GB/s.  The cost of moving a
        unit of data is delay + weight_bw / effective_bandwidth.
        """
        LC = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                d = delay_ms[i][j]
                b = bandwidth_gbps[i][j]
                eff_bw = min(b, 5.0 / max(d, 0.01))
                LC[i][j] = d + weight_bw / max(eff_bw, 1e-6)
        return LC

    def heuristic(rm, LC):
        """Total heuristic cost of a rank_map: pipeline edges + DP star edges."""
        gpu_at = [[0] * dp for _ in range(pp)]
        for g in range(n):
            r = rm[g]
            s = r % pp
            rep = r // pp
            gpu_at[s][rep] = g
        h = 0.0
        # pipeline: stage s -> s+1 within each replica
        for rep in range(dp):
            for s in range(pp - 1):
                a = gpu_at[s][rep]
                b = gpu_at[s + 1][rep]
                h += LC[a][b] + LC[b][a]
        # data parallel: every replica exchanges with replica 0 of its stage
        for s in range(pp):
            hub = gpu_at[s][0]
            for rep in range(1, dp):
                g = gpu_at[s][rep]
                h += DP_W * (LC[g][hub] + LC[hub][g])
        return h

    def greedy_construct(LC, topk, rng):
        """Fill the (stage, replica) grid greedily.

        Cells are filled replica-by-replica, stage-by-stage.  For each cell the unassigned GPU
        with the smallest incremental link cost to already-placed neighbours (previous stage in
        the same replica, next stage if already placed, and the replica-0 hub of the same stage)
        is chosen.  With topk > 1 the choice is randomised among the topk candidates.
        """
        cell = [[None] * dp for _ in range(pp)]
        unassigned = list(range(n))
        rng.shuffle(unassigned)
        for rep in range(dp):
            for s in range(pp):
                cands = []
                for g in unassigned:
                    inc = 0.0
                    if s > 0 and cell[s - 1][rep] is not None:
                        p = cell[s - 1][rep]
                        inc += LC[g][p] + LC[p][g]
                    if s < pp - 1 and cell[s + 1][rep] is not None:
                        p = cell[s + 1][rep]
                        inc += LC[g][p] + LC[p][g]
                    if rep > 0 and cell[s][0] is not None:
                        h = cell[s][0]
                        inc += LC[g][h] + LC[h][g]
                    cands.append((inc, g))
                cands.sort(key=lambda x: x[0])
                k = min(topk, len(cands))
                chosen = cands[rng.randrange(k)][1]
                cell[s][rep] = chosen
                unassigned.remove(chosen)
        rm = [0] * n
        for s in range(pp):
            for rep in range(dp):
                g = cell[s][rep]
                rm[g] = s + rep * pp
        return rm

    def beam_construct(LC, B, seed):
        """Beam search over the (stage, replica) grid with a bottleneck-aware surrogate.

        Cells are filled in replica-major, stage-minor order (cell index
        k = rep*pp + s).  A beam of up to B partial placements is maintained; at
        each cell every unassigned GPU is tried for every beam state and the B
        lowest-cost partial placements survive (partial states are unique by
        construction because each state's assignment prefix is distinct).

        The incremental surrogate is
            sum over DP star edges (replica -> stage hub) of DP_W * link_cost
          + sum over replicas of max( pipeline link cost fixed so far in that replica )
        The second term models the simulator's pipeline bottleneck -- the
        slowest adjacent link bounds every micro-batch, so a max() is a far
        better surrogate than the additive greedy sum.  This lets the beam
        explore alternative DP-group compositions that a single-path greedy
        never reaches.  No cost_fn calls are made here.

        Returns a list of complete rank_maps ordered by surrogate cost.
        """
        # Cell index k = rep*pp + s.  State:
        #   (cost, assignment (tuple of placed GPUs, length k),
        #    unassigned (tuple), rep_max (tuple of dp floats))
        states = [(0.0, (), tuple(range(n)), tuple([0.0] * dp))]

        for k in range(n):
            rep = k // pp
            s = k % pp
            expansions = []
            for cost, assign, unassigned, rep_max in states:
                for g in unassigned:
                    delta = 0.0
                    new_rep_max = rep_max
                    # DP star edge between (s, rep) and the stage hub (s, 0),
                    # which is cell index s (replica 0 is filled first).
                    if rep > 0:
                        hub = assign[s]
                        delta += DP_W * (LC[g][hub] + LC[hub][g])
                    # Pipeline link to the previous stage in the same replica;
                    # the next stage is not yet placed, so this is the only
                    # new pipeline link at this cell.
                    if s > 0:
                        prev = assign[rep * pp + (s - 1)]
                        lc = LC[prev][g] + LC[g][prev]
                        if lc > rep_max[rep]:
                            delta += lc - rep_max[rep]
                            new_rep_max = rep_max[:rep] + (lc,) + rep_max[rep + 1:]
                    new_assign = assign + (g,)
                    new_un = tuple(x for x in unassigned if x != g)
                    expansions.append((cost + delta, new_assign, new_un, new_rep_max))
            expansions.sort(key=lambda t: t[0])
            states = expansions[:B]
            if not states:
                break

        results = []
        for cost, assign, unassigned, rep_max in states:
            if len(assign) != n:
                continue
            rm = [0] * n
            for k in range(n):
                rep = k // pp
                s = k % pp
                rm[assign[k]] = s + rep * pp
            if sorted(rm) == list(range(n)):
                results.append(rm)
        return results

    def get_gpu_at(rm):
        gpu_at = [[0] * dp for _ in range(pp)]
        for g in range(n):
            r = rm[g]
            s = r % pp
            rep = r // pp
            gpu_at[s][rep] = g
        return gpu_at

    # ------------------------------------------------------------------
    # Spectral clustering of GPUs into DP groups
    #
    # DP gradient sync dominates the cost, so GPUs sharing a stage must be
    # tightly coupled.  Build a symmetric affinity matrix from the
    # TCP-window-limited effective bandwidth B_eff = min(bw, 5/delay), form
    # the normalised affinity D^{-1/2} W D^{-1/2}, embed GPUs in the space of
    # its pp largest eigenvectors, k-means into pp balanced clusters of size
    # dp, order the clusters into a pipeline chain, and pick hubs/replicas.
    # scipy.linalg.eigh is used when importable; otherwise a pure-Python
    # power iteration with deflation.
    # ------------------------------------------------------------------
    def _power_eig(M, k, iters=40, seed=0):
        """Top-k eigenvectors of a symmetric matrix via power iteration + deflation."""
        m = len(M)
        rngp = random.Random(seed)
        vecs = []
        for _ in range(k):
            v = [rngp.random() - 0.5 for _ in range(m)]
            nv = math.sqrt(sum(x * x for x in v)) or 1.0
            v = [x / nv for x in v]
            for _ in range(iters):
                for u in vecs:  # project out already-found eigenvectors
                    dot = 0.0
                    for i in range(m):
                        dot += v[i] * u[i]
                    for i in range(m):
                        v[i] -= dot * u[i]
                w = [0.0] * m
                for i in range(m):
                    Mi = M[i]
                    s = 0.0
                    for j in range(m):
                        s += Mi[j] * v[j]
                    w[i] = s
                nw = math.sqrt(sum(x * x for x in w))
                if nw < 1e-12:
                    break
                v = [x / nw for x in w]
            vecs.append(v)
        return vecs

    def _kmeans_centers(pts, k, restarts=3, iters=12, seed=0):
        """k-means++ initialised k-means returning the best cluster centers."""
        m = len(pts)
        d = len(pts[0])
        rngk = random.Random(seed)
        best_centers = None
        best_inertia = float('inf')
        for _ in range(restarts):
            centers = [pts[rngk.randrange(m)][:]]
            for _ in range(1, k):
                dists = []
                for p in pts:
                    dm = float('inf')
                    for c in centers:
                        dd = 0.0
                        for t in range(d):
                            diff = p[t] - c[t]
                            dd += diff * diff
                        if dd < dm:
                            dm = dd
                    dists.append(dm)
                tot = sum(dists)
                if tot <= 1e-12:
                    centers.append(pts[rngk.randrange(m)][:])
                    continue
                r = rngk.random() * tot
                acc = 0.0
                chosen = m - 1
                for i in range(m):
                    acc += dists[i]
                    if acc >= r:
                        chosen = i
                        break
                centers.append(pts[chosen][:])
            labels = [0] * m
            for _ in range(iters):
                changed = False
                for i in range(m):
                    p = pts[i]
                    bj = 0
                    bd = float('inf')
                    for j in range(k):
                        c = centers[j]
                        dd = 0.0
                        for t in range(d):
                            diff = p[t] - c[t]
                            dd += diff * diff
                        if dd < bd:
                            bd = dd
                            bj = j
                    if labels[i] != bj:
                        labels[i] = bj
                        changed = True
                sums = [[0.0] * d for _ in range(k)]
                cnts = [0] * k
                for i in range(m):
                    lab = labels[i]
                    cnts[lab] += 1
                    p = pts[i]
                    for t in range(d):
                        sums[lab][t] += p[t]
                for j in range(k):
                    if cnts[j] > 0:
                        centers[j] = [sums[j][t] / cnts[j] for t in range(d)]
                if not changed:
                    break
            inertia = 0.0
            for i in range(m):
                c = centers[labels[i]]
                p = pts[i]
                for t in range(d):
                    diff = p[t] - c[t]
                    inertia += diff * diff
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = [c[:] for c in centers]
        return best_centers

    def _balanced_assign(pts, centers, size):
        """Assign points to fixed-capacity clusters by nearest-centroid greedy."""
        m = len(pts)
        k = len(centers)
        d = len(pts[0])
        pairs = []
        for i in range(m):
            p = pts[i]
            for j in range(k):
                c = centers[j]
                dd = 0.0
                for t in range(d):
                    diff = p[t] - c[t]
                    dd += diff * diff
                pairs.append((dd, i, j))
        pairs.sort()
        labels = [-1] * m
        counts = [0] * k
        for _, i, j in pairs:
            if labels[i] == -1 and counts[j] < size:
                labels[i] = j
                counts[j] += 1
        for i in range(m):
            if labels[i] == -1:
                for j in range(k):
                    if counts[j] < size:
                        labels[i] = j
                        counts[j] += 1
                        break
        return labels

    def _spectral_clusters(affinity, seed):
        """Spectral clustering of GPUs into pp clusters of size dp."""
        deg = [sum(affinity[i]) for i in range(n)]
        sq = [1.0 / math.sqrt(max(deg[i], 1e-9)) for i in range(n)]
        M = [[affinity[i][j] * sq[i] * sq[j] for j in range(n)] for i in range(n)]
        pts = None
        try:
            import numpy as _np
            from scipy.linalg import eigh as _eigh
            A = _np.array(M, dtype=float)
            vals, vecs = _eigh(A)
            order = sorted(range(n), key=lambda i: -float(vals[i]))[:pp]
            pts = [[float(vecs[i][k]) for k in order] for i in range(n)]
        except Exception:
            pts = None
        if pts is None:
            vecs = _power_eig(M, pp, seed=seed)
            pts = [[vecs[k][i] for k in range(pp)] for i in range(n)]
        centers = _kmeans_centers(pts, pp, seed=seed)
        labels = _balanced_assign(pts, centers, dp)
        clusters = [[] for _ in range(pp)]
        for i in range(n):
            clusters[labels[i]].append(i)
        return clusters

    def _build_affinity(mode, T=1.0):
        """Build a symmetric affinity matrix from the network matrices."""
        LC0 = make_link_cost(1.0)
        W = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                d = max(delay_ms[i][j], 0.01)
                b = max(bandwidth_gbps[i][j], 0.001)
                beff = min(b, 5.0 / d)
                if mode == 'bw':
                    v = beff
                else:
                    lc = 0.5 * (LC0[i][j] + LC0[j][i])
                    if mode == 'exp':
                        v = math.exp(-lc / max(T, 1e-6))
                    else:
                        v = 1.0 / (1.0 + lc)
                W[i][j] = v
        for i in range(n):
            for j in range(i + 1, n):
                v = 0.5 * (W[i][j] + W[j][i])
                W[i][j] = v
                W[j][i] = v
        return W

    def _build_from_clusters(clusters, LC):
        """Order clusters into a pipeline chain and assign replicas within each cluster."""
        ppc = len(clusters)
        dpc = len(clusters[0]) if clusters else 0
        cm = [[0.0] * ppc for _ in range(ppc)]
        for a in range(ppc):
            for b in range(ppc):
                s = 0.0
                for i in clusters[a]:
                    for j in clusters[b]:
                        s += LC[i][j] + LC[j][i]
                cm[a][b] = s / max(len(clusters[a]) * len(clusters[b]), 1)
        if ppc <= 1:
            order = list(range(ppc))
        elif ppc <= 8:
            import itertools
            best_order = list(range(ppc))
            best_oc = float('inf')
            for perm in itertools.permutations(range(ppc)):
                oc = 0.0
                for t in range(ppc - 1):
                    oc += cm[perm[t]][perm[t + 1]]
                if oc < best_oc:
                    best_oc = oc
                    best_order = list(perm)
            order = best_order
        else:
            best_order = list(range(ppc))
            best_oc = float('inf')
            for start in range(ppc):
                vis = [False] * ppc
                cur = start
                vis[cur] = True
                ordr = [cur]
                for _ in range(ppc - 1):
                    nxt = -1
                    nc = float('inf')
                    for j in range(ppc):
                        if not vis[j] and cm[cur][j] < nc:
                            nc = cm[cur][j]
                            nxt = j
                    vis[nxt] = True
                    ordr.append(nxt)
                    cur = nxt
                oc = 0.0
                for t in range(ppc - 1):
                    oc += cm[ordr[t]][ordr[t + 1]]
                if oc < best_oc:
                    best_oc = oc
                    best_order = ordr
            order = best_order
        hubs = []
        for c in clusters:
            bg = c[0]
            bs = float('inf')
            for g in c:
                s = 0.0
                for h in c:
                    if h != g:
                        s += LC[g][h] + LC[h][g]
                if s < bs:
                    bs = s
                    bg = g
            hubs.append(bg)
        cell = [[None] * dpc for _ in range(ppc)]
        for j in range(ppc):
            cell[j][0] = hubs[order[j]]
        for j in range(ppc):
            c = clusters[order[j]]
            remaining = [g for g in c if g != hubs[order[j]]]
            for r in range(1, dpc):
                if not remaining:
                    break
                if j == 0:
                    bg = remaining[0]
                    bs = float('inf')
                    for g in remaining:
                        s = 0.0
                        for h in c:
                            if h != g:
                                s += LC[g][h] + LC[h][g]
                        if s < bs:
                            bs = s
                            bg = g
                else:
                    prev = cell[j - 1][r]
                    bg = remaining[0]
                    bs = float('inf')
                    for g in remaining:
                        s = LC[prev][g] + LC[g][prev]
                        if s < bs:
                            bs = s
                            bg = g
                cell[j][r] = bg
                remaining.remove(bg)
        rm = [0] * n
        for j in range(ppc):
            for r in range(dpc):
                g = cell[j][r]
                if g is not None:
                    rm[g] = j + r * ppc
        return rm

    # ------------------------------------------------------------------
    # Initialisation: greedy constructions + spectral-clustering candidates
    # ------------------------------------------------------------------
    rng = random.Random(12345)
    weights = [1.0, 0.1, 10.0, 0.01, 100.0]
    greedy_cands = []
    for w in weights:
        LC_w = make_link_cost(w)
        for topk in (1, 2, 3):
            greedy_cands.append(greedy_construct(LC_w, topk, rng))
    rng.shuffle(greedy_cands)

    # Beam-search candidates: bottleneck-aware surrogate (DP star edges plus a
    # per-replica max() over the pipeline links fixed so far).  The beam width
    # is scaled to the budget so tiny budgets still finish, and capped for the
    # large N = 32 / 64 topologies where the beam is most valuable but also
    # most expensive.  Uses no cost_fn calls.
    beam_cands = []
    try:
        if n >= 4:
            B = min(32, max(8, budget // 40))
            if n >= 32:
                B = min(B, 16)
            LC_beam = make_link_cost(1.0)
            beam_cands = beam_construct(LC_beam, B, seed=777)
    except Exception:
        beam_cands = []

    # Spectral-clustering candidates: cluster GPUs into pp DP groups of size
    # dp using the TCP-window-limited bandwidth, order the clusters into a
    # pipeline chain, and place replicas.  Guarded so degenerate / oversized
    # cases fall back to the greedy candidates only.
    spec_cands = []
    try:
        if 2 <= pp <= 16 and dp >= 2:
            LC0 = make_link_cost(1.0)
            for idx, (mode, T) in enumerate([('bw', 1.0), ('exp', 1.0), ('inv', 1.0)]):
                aff = _build_affinity(mode, T)
                clusters = _spectral_clusters(aff, seed=1000 + idx)
                if len(clusters) == pp and all(len(c) == dp for c in clusters):
                    spec_cands.append(_build_from_clusters(clusters, LC0))
    except Exception:
        spec_cands = []

    n_greedy = min(len(greedy_cands), max(3, budget // 10))
    n_spec = min(len(spec_cands), max(2, budget // 25))
    # Evaluate a handful of the best beam placements first (they are ordered by
    # the bottleneck-aware surrogate) so the LSA / swap phase starts from the
    # strongest construction.
    n_beam = min(len(beam_cands), max(2, min(8, budget // 30)))
    if n_greedy + n_spec + n_beam > max(3, budget // 4):
        n_spec = max(0, max(3, budget // 4) - n_greedy - n_beam)
    initial_cands = beam_cands[:n_beam] + greedy_cands[:n_greedy] + spec_cands[:n_spec]

    best_rm = None
    best_c = float('inf')
    for rm in initial_cands:
        if calls >= budget:
            break
        c = cost(rm)
        if c < best_c:
            best_c = c
            best_rm = rm

    if best_rm is None:
        # Fallback if budget is extremely small
        best_rm = list(range(n))
        rng.shuffle(best_rm)
        best_c = cost(best_rm)

    # ------------------------------------------------------------------
    # Exact global reassignment via linear-sum-assignment (LSA)
    # ------------------------------------------------------------------
    # Pure-Python Hungarian algorithm (O(n^3)); fallback when scipy is absent.
    def _hungarian(cost):
        """Standard Hungarian algorithm. Returns assignment[g] = cell index."""
        m = len(cost)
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
                        cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                        if cur < minv[j]:
                            minv[j] = cur
                            way[j] = j0
                        if minv[j] < delta:
                            delta = minv[j]
                            j1 = j
                for j in range(0, m + 1):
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
        ans = [0] * m
        for j in range(1, m + 1):
            ans[p[j] - 1] = j - 1
        return ans

    try:  # optional accelerator; stdlib-only environments fall back below
        import numpy as _np
        from scipy.optimize import linear_sum_assignment as _lsa
        _HAVE_SCIPY = True
    except Exception:
        _HAVE_SCIPY = False

    def solve_assignment(cost_mat):
        """Min-cost assignment of GPUs to cells: cost_mat[g][c] -> assignment[g] = c."""
        if _HAVE_SCIPY:
            try:
                C = _np.array(cost_mat, dtype=float)
                _, col = _lsa(C)
                return [int(c) for c in col]
            except Exception:
                pass
        return _hungarian(cost_mat)

    # Balanced link-cost matrix shared by the LSA step and the swap filter
    LC = make_link_cost(1.0)

    def build_lsa_cost(gpu_at):
        """Marginal heuristic cost of placing GPU g at cell (s, rep).

        cost[g][ci] = sum over the neighbours of cell ci of (LC[g][nb] + LC[nb][g]),
        where the neighbours are the previous/next pipeline stage in the same replica
        and the replica-0 hub of the same stage (or, for a hub cell, every non-hub
        replica of the same stage).  Neighbours are read from the *current* assignment,
        so each LSA solve is an exact block-coordinate update for a fixed neighbour
        configuration -- it can jump across barriers that no single swap can cross.
        """
        cost_mat = [[0.0] * n for _ in range(n)]
        for s in range(pp):
            for rep in range(dp):
                ci = s + rep * pp
                for g in range(n):
                    inc = 0.0
                    if s > 0:
                        nb = gpu_at[s - 1][rep]
                        inc += LC[g][nb] + LC[nb][g]
                    if s < pp - 1:
                        nb = gpu_at[s + 1][rep]
                        inc += LC[g][nb] + LC[nb][g]
                    if rep > 0:
                        hub = gpu_at[s][0]
                        inc += DP_W * (LC[g][hub] + LC[hub][g])
                    else:
                        for rep2 in range(1, dp):
                            nb = gpu_at[s][rep2]
                            inc += DP_W * (LC[g][nb] + LC[nb][g])
                    cost_mat[g][ci] = inc
        return cost_mat

    # ------------------------------------------------------------------
    # Block-coordinate descent: LSA reassignment <-> swap refinement
    # ------------------------------------------------------------------
    cur_rm = best_rm[:]
    cur_c = best_c
    gpu_at = get_gpu_at(cur_rm)
    stuck = 0
    max_tries_per_pass = max(5, min(20, budget // 50))

    while calls < budget:
        # ---- LSA block step (no cost_fn calls to build/solve) ----
        cost_mat = build_lsa_cost(gpu_at)
        assignment = solve_assignment(cost_mat)
        lsa_rm = [assignment[g] for g in range(n)]
        if sorted(lsa_rm) == list(range(n)) and calls < budget:
            c = cost(lsa_rm)
            if c < best_c:
                best_c = c
                best_rm = lsa_rm[:]
            if c <= cur_c:
                cur_rm = lsa_rm
                cur_c = c
                gpu_at = get_gpu_at(cur_rm)
                stuck = 0
            else:
                stuck += 1
        else:
            stuck += 1

        if calls >= budget:
            break

        # ---- Heuristic-guided swap refinement ----
        cur_h = heuristic(cur_rm, LC)
        cand_swaps = []
        for s in range(pp):
            for r1 in range(dp):
                for r2 in range(r1 + 1, dp):
                    cand_swaps.append((gpu_at[s][r1], gpu_at[s][r2]))
        for rep in range(dp):
            for s1 in range(pp):
                for s2 in range(s1 + 1, pp):
                    cand_swaps.append((gpu_at[s1][rep], gpu_at[s2][rep]))
        for _ in range(min(10, n)):
            g1, g2 = rng.sample(range(n), 2)
            cand_swaps.append((g1, g2))

        scored = []
        for g1, g2 in cand_swaps:
            if g1 == g2:
                continue
            cur_rm[g1], cur_rm[g2] = cur_rm[g2], cur_rm[g1]
            new_h = heuristic(cur_rm, LC)
            cur_rm[g1], cur_rm[g2] = cur_rm[g2], cur_rm[g1]
            scored.append((new_h - cur_h, g1, g2))
        scored.sort(key=lambda x: x[0])

        improved = False
        tried = 0
        for delta, g1, g2 in scored:
            if calls >= budget:
                break
            if tried >= max_tries_per_pass:
                break
            cur_rm[g1], cur_rm[g2] = cur_rm[g2], cur_rm[g1]
            c = cost(cur_rm)
            tried += 1
            if c < cur_c:
                cur_c = c
                gpu_at = get_gpu_at(cur_rm)
                if cur_c < best_c:
                    best_c = cur_c
                    best_rm = cur_rm[:]
                improved = True
                stuck = 0
                break
            else:
                cur_rm[g1], cur_rm[g2] = cur_rm[g2], cur_rm[g1]

        if improved:
            continue

        # ---- Perturbation anchored at the incumbent to escape fixed points ----
        if calls < budget:
            stuck += 1
            cur_rm = best_rm[:]
            # Mix random swaps with a structural stage-swap kick that changes
            # the pipeline ordering as a whole -- a move no single swap can
            # reach, so it explores a different basin of the surrogate.
            if pp >= 2 and rng.random() < 0.35:
                gpu_at_best = get_gpu_at(best_rm)
                s1, s2 = rng.sample(range(pp), 2)
                for rep in range(dp):
                    g1 = gpu_at_best[s1][rep]
                    g2 = gpu_at_best[s2][rep]
                    cur_rm[g1], cur_rm[g2] = cur_rm[g2], cur_rm[g1]
            else:
                k = 1 + min(stuck // 2, 4)
                for _ in range(k):
                    g1, g2 = rng.sample(range(n), 2)
                    cur_rm[g1], cur_rm[g2] = cur_rm[g2], cur_rm[g1]
            c = cost(cur_rm)
            cur_c = c
            gpu_at = get_gpu_at(cur_rm)
            if cur_c < best_c:
                best_c = cur_c
                best_rm = cur_rm[:]
        else:
            break

    return best_rm
# EVOLVE-BLOCK-END
