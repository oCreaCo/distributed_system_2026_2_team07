"""GPU placement for DT-FM: assign N = pp x dp GPUs to (pipeline stage, data-parallel replica).

opt_v2 (2026-12-05, round 3). Starting point: agent_cc's program (output/agent_cc/best_program.py). Changes: an
exact pure-Python feasibility solver for the bottleneck thresholds, and a link model fitted to cost_fn. Tuned for
simulator v2 (it assumes the (C, D) bottleneck structure below).

Representation. GPUs with identical link profiles form a class (in practice a region); two GPUs of a class are
interchangeable. A placement is therefore a dp x pp grid of class labels: row d = pipeline replica d, column s =
stage s, row 0 = the "hub" row (replica 0 of a stage receives that stage's gradients).

Objective model. Under simulator v2 the iteration time is, to a good approximation, affine in two bottlenecks:
    T ~ a * C + b * D + c,
    C = slowest pipeline link used by any row (paid on every micro-batch),
    D = slowest gradient link from a member of a column to that column's hub.
So the task is a bi-objective threshold problem: for a pipeline threshold C, find the smallest D for which a grid
exists with every pipeline link <= C and every gradient link <= D.

Algorithm (in order):
 1. Classes, link tables (pipeline time per class pair; gradient latency / seconds-per-byte per class pair).
 2. Initial (C, D) candidates by a violation-count annealing (threshold_sa) under three hypotheses for the extra
    gradient of the first / last stage; candidates and a few perturbations are scored with cost_fn.
 3. Link-model fit: T ~ aC + bD + c is fitted by least squares to the cost_fn values, and the link model is chosen
    by the fit residual (coordinate descent): activation size and TCP window ("8 MB", "~10 MB" in the task
    statement), gradient bandwidth efficiency, extra gradient of the first / last stage (embedding / output layer).
    The gradient of a middle stage is 24 / pp layers of GPT-3 XL (hidden 2048).
 4. Surrogate SA: annealing on a*C + b*D (plus a small sum term that rewards progress below the bottleneck),
    started from banded constructions and the best grids so far.
 5. Exact (C, D) staircase: for each pipeline threshold C, bisection for the smallest feasible D, restricted to
    pairs the surrogate rates at most SLACK worse than the best so far. Feasibility is decided exactly by
    make_feasibility_solver (DFS over hub rows, each prefix pruned by an LP relaxation solved by column
    generation; Farkas certificates are kept as nogoods; a full hub row is solved by an exact multiset sum of
    walk usage vectors). Three passes with growing CPU time per check (so a check gets the same work under CPU
    contention; under contention the SA of step 4 also hands part of its window to this step); a
    large-neighbourhood repair (lns_repair) is the last-pass fallback. The link model is refitted with the new
    cost_fn values and the staircase redone if the fit changed. Then the best grid's C is re-solved under nearby
    first/last-stage gradient hypotheses (near-tie links); cost_fn decides.
 6. Final local search with cost_fn: class swaps, hub-row swaps, row-segment reversals, until the call budget or
    the time cap.

Contract: standard library only; <= `budget` cost_fn calls (calls are cached, never exceeded); a hard stop at
HARD_CAP seconds of wall time (the limit is 30 s); every loop checks the clock or is bounded. With more than
MAX_K_EXACT classes (e.g. all links distinct) step 5 is skipped (its tables are 2^k), steps 2-4 and 6 still run.
"""
import itertools
import math
import random
import time


# EVOLVE-BLOCK-START
FIELD_BITS = 8      # bits per class in a packed usage vector (wider if a class has more than 127 GPUs)
MAX_K_EXACT = 16    # the exact solver (bitmask tables of size 2^k) is used only up to this many classes
MAX_USAGE_VECTORS = 300000      # walk-usage enumeration cap per mask sequence (memory / time guard)


def past(deadline):
    """deadline = (process CPU time, wall time). The CPU part makes a feasibility check get the same amount of
    work whatever the machine load; the wall part keeps the 30 s limit."""
    return time.process_time() > deadline[0] or time.time() > deadline[1]


def make_feasibility_solver(k, cnt, pp, dp, pipe_ok, member_ok):
    """Exact feasibility of a threshold pair (C, D) on the class grid.

    pipe_ok[a]       = bitmask of classes b with pipeline link (a, b) <= C,
    member_ok[s][h]  = bitmask of classes allowed in column s when that column's hub has class h (gradient <= D).
    Returns search(cpu_limit, wall_deadline) -> a grid (list of dp rows, row 0 = hub), None (proved infeasible) or "TO".

    Structure used: once the hub row is fixed, each other row is an independent walk (column s class in
    member_ok[s][hub_s], consecutive classes pipe_ok-adjacent); the rows are coupled only by the class counts.
      * search: DFS over hub-row prefixes. A prefix is pruned by the LP relaxation "R walks + one walk for the
        rest of the hub row, whose usage vectors sum to the remaining counts" (future columns allow any member
        that a reachable hub allows). The LP is solved by column generation (phase-1 revised simplex, m = k + 2
        rows; pricing = max-weight walk by DP). An infeasible LP gives a Farkas certificate y, kept as a nogood
        and re-checked first at later nodes.
      * solve_leaf: with the full hub row fixed, the remaining rows are found exactly: R usage vectors of allowed
        walks summing to the remaining counts (DFS on packed vectors, LP pruning, memo of dead residuals).
    """
    R = dp - 1                      # non-hub rows
    m = k + 2                       # LP rows: k class counts, number of row walks, number of hub-suffix walks
    B = max(FIELD_BITS, max(cnt).bit_length() + 1)
    GUARD = sum(1 << (B * a + B - 1) for a in range(k))     # top bit of every field: underflow detector
    FIELD = (1 << B) - 1
    unit = [1 << (B * a) for a in range(k)]
    ALL = (1 << k) - 1
    NEG = -1e18
    succ_list = [[b for b in range(k) if pipe_ok[a] >> b & 1] for a in range(k)]
    pred_list = [[a for a in range(k) if pipe_ok[a] >> b & 1] for b in range(k)]
    succ_of_mask = [0] * (1 << k)
    for mm in range(1, 1 << k):
        low = mm & -mm
        succ_of_mask[mm] = succ_of_mask[mm ^ low] | pipe_ok[low.bit_length() - 1]

    def fits(v, cap):
        """packed vector v <= cap field-wise"""
        return ((cap | GUARD) - v) & GUARD == GUARD

    def best_walk(w, masks, start):
        """max over walks (column s class in masks[s], consecutive pairs allowed, first class a successor of
        `start` unless start is None) of sum w[class]; returns (value, usage counts) or (None, None)."""
        if not masks:
            return 0.0, [0] * k
        val = [NEG] * k
        back = []
        if start is None:
            for a in range(k):
                if masks[0] >> a & 1:
                    val[a] = w[a]
            back.append(None)
        else:
            bp = [-1] * k
            for b in succ_list[start]:
                if masks[0] >> b & 1:
                    val[b] = w[b]
                    bp[b] = start
            back.append(bp)
        for s in range(1, len(masks)):
            ms = masks[s]
            nv = [NEG] * k
            bp = [-1] * k
            for a in range(k):
                va = val[a]
                if va == NEG:
                    continue
                for b in succ_list[a]:
                    if ms >> b & 1:
                        x = va + w[b]
                        if x > nv[b]:
                            nv[b] = x
                            bp[b] = a
            val = nv
            back.append(bp)
        a = max(range(k), key=lambda i: val[i])
        if val[a] == NEG:
            return None, None
        best = val[a]
        use = [0] * k
        for s in range(len(masks) - 1, -1, -1):
            use[a] += 1
            if s > 0:
                a = back[s][a]
        return best, use

    def walk_value(w, masks):
        """value-only best_walk(w, masks, None)"""
        m0 = masks[0]
        val = [w[a] if m0 >> a & 1 else NEG for a in range(k)]
        for s in range(1, len(masks)):
            ms = masks[s]
            nv = [NEG] * k
            for b in range(k):
                if ms >> b & 1:
                    best = NEG
                    for a in pred_list[b]:
                        if val[a] > best:
                            best = val[a]
                    if best > NEG:
                        nv[b] = best + w[b]
            val = nv
        return max(val)

    def lp_feasible(masks, hub_last, n_future, rem, n_rows=R):
        """LP relaxation: n_rows walks under `masks` + one walk over the n_future columns after the hub prefix
        (starting next to hub_last), usage summing to rem. Phase-1 simplex by column generation.
        Returns (True, support), (False, y) with y a Farkas certificate (or None), or (None, None) if the
        iteration cap is hit (inconclusive)."""
        b = list(rem) + [n_rows, 1]
        Binv = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
        basis = [None] * m              # None = artificial variable of row i
        xB = [float(v) for v in b]
        cB = [1.0] * m
        future_masks = [ALL] * n_future
        for _ in range(300):
            y = [sum(cB[i] * Binv[i][j] for i in range(m)) for j in range(m)]
            obj = sum(cB[i] * xB[i] for i in range(m))
            if obj < 1e-7:
                return True, [(xB[i], basis[i]) for i in range(m) if basis[i] is not None and xB[i] > 1e-9]
            v1, u1 = best_walk(y, masks, None)
            if v1 is None:
                return False, None
            r1 = v1 + y[k]
            if n_future:
                v2, u2 = best_walk(y, future_masks, hub_last)
                if v2 is None:
                    return False, None
                r2 = v2 + y[k + 1]
            else:
                r2, u2 = y[k + 1], [0] * k
            if r1 >= r2:
                rc, col = r1, u1 + [1, 0]
            else:
                rc, col = r2, u2 + [0, 1]
            if rc <= 1e-9:
                return False, y
            d = [sum(Binv[i][j] * col[j] for j in range(m) if col[j]) for i in range(m)]
            piv = -1
            best = None
            for i in range(m):
                if d[i] > 1e-11:
                    q = xB[i] / d[i]
                    if best is None or q < best - 1e-12:
                        best, piv = q, i
            if piv < 0:
                return None, None
            dpiv = d[piv]
            rowp = [v / dpiv for v in Binv[piv]]
            xp = xB[piv] / dpiv
            for i in range(m):
                if i != piv and d[i] != 0.0:
                    f = d[i]
                    Bi = Binv[i]
                    for j in range(m):
                        Bi[j] -= f * rowp[j]
                    xB[i] -= f * xp
                    if xB[i] < 0:
                        xB[i] = 0.0
            Binv[piv] = rowp
            xB[piv] = xp
            cB[piv] = 0.0
            basis[piv] = col
        return None, None

    def certificate_prunes(cert, masks, hub_last, n_future, rem, n_rows=R):
        """True if the Farkas certificate y (kept from an earlier infeasible LP) also proves this LP infeasible"""
        y, suffix_cache = cert
        rhs = sum(y[a] * rem[a] for a in range(k)) + y[k] * n_rows + y[k + 1]
        if rhs <= 1e-7:
            return False
        if n_future:
            key = (hub_last, n_future)
            v2 = suffix_cache.get(key)
            if v2 is None:
                v2, _ = best_walk(y, [ALL] * n_future, hub_last)
                v2 = NEG if v2 is None else v2
                suffix_cache[key] = v2
            if v2 + y[k + 1] > 1e-9:
                return False
        elif y[k + 1] > 1e-9:      # the hub "column" is then the zero vector with z = 1
            return False
        v1 = walk_value(y, masks)
        if v1 > NEG / 2 and v1 + y[k] > 1e-9:
            return False
        return True

    leaf_cache = {}
    cnt_packed = sum(cnt[a] << (B * a) for a in range(k))

    def walk_usage_vectors(masks, deadline):
        """Distinct usage vectors (packed, capped by the class counts) of the walks under `masks`, each with a
        witness walk. Cached per mask sequence together with the set of residuals proved infeasible.
        Raises TimeoutError past the deadline or the size cap."""
        key = tuple(masks)
        d = leaf_cache.get(key)
        if d is not None:
            return d
        cur = {}
        for a in range(k):
            if masks[0] >> a & 1:
                cur.setdefault(a, {})[unit[a]] = (a,)
        for s in range(1, pp):
            if past(deadline) or sum(len(us) for us in cur.values()) > MAX_USAGE_VECTORS:
                raise TimeoutError
            ms = masks[s]
            nxt = {}
            for a, us in cur.items():
                for b in succ_list[a]:
                    if ms >> b & 1:
                        ub = unit[b]
                        tgt = None
                        for u, path in us.items():
                            v = u + ub
                            if fits(v, cnt_packed):
                                if tgt is None:
                                    tgt = nxt.setdefault(b, {})
                                if v not in tgt:
                                    tgt[v] = path + (b,)
            cur = nxt
        witness = {}
        for us in cur.values():
            for u, path in us.items():
                witness.setdefault(u, path)
        U = list(witness)
        by_class = [[u for u in U if (u >> (B * a)) & FIELD] for a in range(k)]
        most = [max([(u >> (B * a)) & FIELD for u in U] or [0]) for a in range(k)]
        least = [min([(u >> (B * a)) & FIELD for u in U] or [0]) for a in range(k)]
        d = (witness, by_class, most, least, set())
        leaf_cache[key] = d
        return d

    def solve_leaf(hub_row, rem, deadline, node_cap, support=None, hub_free=False):
        """R walks under the full hub row with usage summing to rem: rows (lists of classes), None (infeasible)
        or "TO". support: LP solution of the parent node (walks to try first). hub_free: the masks do not depend
        on the hub, so the hub row is one more walk, chosen here and returned first."""
        masks = [member_ok[s][hub_row[s]] for s in range(pp)]
        try:
            witness, by_class, most, least, dead = walk_usage_vectors(masks, deadline)
        except TimeoutError:
            return "TO"
        rem_packed = sum(rem[a] << (B * a) for a in range(k))
        chosen = []
        nodes = [0]
        prefer = {}
        if support:
            for x, col in support:
                if col[k] == 1:
                    prefer[sum(col[a] << (B * a) for a in range(k))] = x
        order = [sorted(lst, key=lambda u: -prefer.get(u, 0.0)) for lst in by_class] if prefer else by_class
        local_certs = []

        def lp_prune(res, left):
            """True: residual proved infeasible; dict: LP support to try first; otherwise falsy"""
            r = [(res >> (B * a)) & FIELD for a in range(k)]
            for y in local_certs:
                if certificate_prunes(y, masks, None, 0, r, left):
                    return True
            ok, y = lp_feasible(masks, None, 0, r, left)
            if ok is False and y is not None:
                local_certs.insert(0, (y, {}))
                if len(local_certs) > 32:
                    local_certs.pop()
            if ok:
                sup = {}
                for x, col in y:
                    if col[k] == 1:
                        u = sum(col[a] << (B * a) for a in range(k))
                        if u in witness:
                            sup[u] = sup.get(u, 0.0) + x
                return sup
            return ok is False

        def rec(res, left):
            if left == 0:
                return res == 0
            if res in dead:
                return False
            nodes[0] += 1
            if nodes[0] > node_cap or (nodes[0] & 63 == 0 and past(deadline)):
                raise TimeoutError
            sup = None
            if 2 <= left < R:
                pr = lp_prune(res, left)
                if pr is True:
                    dead.add(res)
                    return False
                if pr:
                    sup = pr
            # branch on the class with the fewest walks using it; field-wise bounds first
            branch = None
            nb = 0
            for a in range(k):
                ra = (res >> (B * a)) & FIELD
                if ra > left * most[a] or ra < left * least[a]:
                    dead.add(res)
                    return False
                if ra and (branch is None or len(by_class[a]) < nb):
                    branch, nb = a, len(by_class[a])
            if branch is None:
                dead.add(res)
                return False
            rg = res | GUARD
            cands = order[branch]
            if sup:
                first = sorted((u for u in sup if (u >> (B * branch)) & FIELD), key=lambda u: -sup[u])
                fs = set(first)
                cands = first + [u for u in cands if u not in fs]
            for u in cands:
                r2 = rg - u
                if r2 & GUARD == GUARD:
                    chosen.append(u)
                    if rec(r2 ^ GUARD, left - 1):
                        return True
                    chosen.pop()
            dead.add(res)
            return False

        try:
            if hub_free:
                hub_walks = walk_usage_vectors([ALL] * pp, deadline)[0]
                hv = list(hub_walks)
                if prefer:
                    hv.sort(key=lambda u: -prefer.get(u, 0.0))
                for u in hv:
                    if fits(u, rem_packed) and rec(rem_packed - u, R):
                        return [list(hub_walks[u])] + [list(witness[x]) for x in chosen]
                return None
            if rec(rem_packed, R):
                return [list(witness[u]) for u in chosen]
        except TimeoutError:
            return "TO"
        return None

    def search(cpu_limit, wall_deadline):
        deadline = (time.process_time() + cpu_limit, wall_deadline)
        certs = []
        hub = []
        rem = list(cnt)
        incomplete = [False]

        def node(t):
            """hub[0..t] fixed: prune by certificates / LP, then extend the hub row (or solve the leaf)"""
            if past(deadline):
                raise TimeoutError
            masks = [member_ok[s][hub[s]] for s in range(t + 1)]
            reach = 1 << hub[t]
            for s in range(t + 1, pp):
                reach = succ_of_mask[reach]
                mk = 0
                for h in range(k):
                    if reach >> h & 1 and rem[h] > 0:
                        mk |= member_ok[s][h]
                masks.append(mk)
            n_future = pp - 1 - t
            for y in certs:
                if certificate_prunes(y, masks, hub[t], n_future, rem):
                    return None
            ok, y = lp_feasible(masks, hub[t], n_future, rem)
            if ok is False:
                if y is not None:
                    certs.insert(0, (y, {}))
                    if len(certs) > 64:
                        certs.pop()
                return None
            if t == pp - 1:
                leaf_deadline = (min(deadline[0], time.process_time() + max(0.1, cpu_limit / 20)), wall_deadline)
                rows = solve_leaf(hub, rem, leaf_deadline, 20000, y if ok else None)
                if rows is None or rows == "TO":
                    if rows == "TO":
                        incomplete[0] = True
                    return None
                return [list(hub)] + rows
            nxt = [b for b in succ_list[hub[t]] if rem[b] > 0]
            nxt.sort(key=lambda b: (b != hub[t], -rem[b]))
            for b in nxt:
                hub.append(b)
                rem[b] -= 1
                r = node(t + 1)
                rem[b] += 1
                hub.pop()
                if r is not None:
                    return r
            return None

        if all(len(set(member_ok[s])) == 1 for s in range(pp)):
            # the gradient threshold does not depend on the hub: the hub row is one more free walk
            ok, _ = lp_feasible([member_ok[s][0] for s in range(pp)], None, 0, list(cnt), R + 1)
            if ok is False:
                return None
            return solve_leaf([0] * pp, list(cnt), deadline, 10 ** 9, None, True)
        try:
            for h in sorted(range(k), key=lambda h: -cnt[h]):
                hub[:] = [h]
                rem[h] -= 1
                rows = node(0)
                rem[h] += 1
                if rows is not None:
                    return rows
                hub[:] = []
            return "TO" if incomplete[0] else None
        except TimeoutError:
            return "TO"

    return search


def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    n = pp * dp
    t_start = time.time()
    cpu_start = time.process_time()
    if n <= 1:
        return list(range(n))
    TIME_CAP = 22.0       # nominal end of the search phases (seconds since the start)
    HARD_CAP = 24.0       # absolute stop (the limit is 30 s)
    HYP_END = 0.3         # initial threshold search until this fraction of TIME_CAP
    BAND_END = 0.4        # banded constructions until this fraction of TIME_CAP
    SA_END = 0.5          # surrogate SA until this fraction of TIME_CAP
    STAIR_TIME = 10.0     # window of the exact staircase
    PASS_TIME = (0.25, 1.0, 4.0)    # CPU seconds per feasibility check in the three staircase passes
    ENSEMBLE_TIME = 2.0   # near-tie re-solves
    SLACK = 1.005         # staircase also tries (C, D) the surrogate rates up to 0.5% worse (fit errors)
    VIOL_STEPS = 20000 if n >= 32 else 5000     # steps of one threshold_sa call
    SA_STEPS = 60000      # steps of one surrogate SA run
    MAX_SA_RUNS = 40
    ACT = 8e6             # activation bytes per micro-batch (task statement: "8 MB")
    WINDOW = 10e6         # TCP window (task statement: "~10 MB")
    # fp16 gradients of one middle stage: 24 / pp layers of GPT-3 XL (hidden 2048, ~12 h^2 parameters per layer)
    GRAD = 2 * 12 * 2048 ** 2 * 24 / pp
    INF = float("inf")
    rng = random.Random(12345)

    # ---- cost_fn with a cache and the call budget; tracks the best placement seen ----
    calls = 0
    best = [INF, list(range(n))]
    seen = {}

    def cost(rm):
        nonlocal calls
        key = tuple(rm)
        if key in seen:
            return seen[key]
        if calls >= budget:
            return INF
        calls += 1
        c = cost_fn(list(rm))
        seen[key] = c
        if c < best[0]:
            best[0] = c
            best[1] = list(rm)
        return c

    # ---- 1. classes of interchangeable GPUs ----
    def same_profile(i, j):
        for x in range(n):
            if x == i or x == j:
                continue
            if (delay_ms[i][x] != delay_ms[j][x] or delay_ms[x][i] != delay_ms[x][j]
                    or bandwidth_gbps[i][x] != bandwidth_gbps[j][x] or bandwidth_gbps[x][i] != bandwidth_gbps[x][j]):
                return False
        return True

    classes = []
    for g in range(n):
        for cl in classes:
            r = cl[0]
            if same_profile(g, r) and (len(cl) < 2 or (
                    delay_ms[g][r] == delay_ms[cl[1]][r] and delay_ms[r][g] == delay_ms[r][cl[1]]
                    and bandwidth_gbps[g][r] == bandwidth_gbps[cl[1]][r]
                    and bandwidth_gbps[r][g] == bandwidth_gbps[r][cl[1]])):
                cl.append(g)
                break
        else:
            classes.append([g])
    k = len(classes)
    label = [0] * n
    for a, cl in enumerate(classes):
        for g in cl:
            label[g] = a
    cnt = [len(cl) for cl in classes]

    def link_tables(act, win, eff):
        """class-level tables for activation size act, TCP window win, gradient bandwidth efficiency eff:
        pipe[a][b] = slower direction of an activation transfer, grad_lat[a][b] / grad_inv[a][b] = latency and
        seconds per byte of a gradient transfer member a -> hub b (INF on the diagonal of a 1-GPU class)"""
        pipe_ = [[INF] * k for _ in range(k)]
        lat_ = [[INF] * k for _ in range(k)]
        inv_ = [[INF] * k for _ in range(k)]
        for a in range(k):
            for b in range(k):
                i = classes[a][0]
                if a == b:
                    if cnt[a] < 2:
                        continue
                    j = classes[a][1]
                else:
                    j = classes[b][0]
                t2 = []
                for u, v in ((i, j), (j, i)):
                    lat = delay_ms[u][v] / 1e3
                    bw = bandwidth_gbps[u][v] * 1e9 / 8
                    if lat > 0:
                        bw = min(bw, win / (2 * lat))
                    t2.append(lat + act / max(bw, 1.0))
                pipe_[a][b] = max(t2)
                lat = delay_ms[i][j] / 1e3
                bw = bandwidth_gbps[i][j] * 1e9 / 8 * eff
                if lat > 0:
                    bw = min(bw, win / (2 * lat))
                lat_[a][b] = lat
                inv_[a][b] = 1.0 / max(bw, 1.0)
        return pipe_, lat_, inv_

    pipe, grad_lat, grad_inv = link_tables(ACT, WINDOW, 1.0)

    def grad_tables(ef, el):
        """per-column gradient link time member -> hub; the first / last stage carry an extra fraction ef / el
        of a middle stage's gradient (embedding / output layer)"""
        def tab(w):
            return [[grad_lat[x][y] + GRAD * w * grad_inv[x][y] for y in range(k)] for x in range(k)]
        mid, first, last = tab(1.0), tab(1.0 + ef), tab(1.0 + el)
        return [first if s == 0 else last if s == pp - 1 else mid for s in range(pp)]

    def sorted_values(tables):
        return sorted({t[x][y] for t in tables for x in range(k) for y in range(k) if t[x][y] < INF})

    def grid_to_rm(grid):
        pools = [list(cl) for cl in classes]
        rm = [0] * n
        for d in range(dp):
            for s in range(pp):
                rm[pools[grid[d][s]].pop()] = d * pp + s
        return rm

    def rm_to_grid(rm):
        grid = [[0] * pp for _ in range(dp)]
        for g, r in enumerate(rm):
            grid[r // pp][r % pp] = label[g]
        return grid

    def reversed_rows(grid):
        return [r[::-1] for r in grid]

    def add_scored(grid, both_directions=True):
        """score a grid (and its mirror image, i.e. every pipeline reversed) with cost_fn"""
        scored.append((cost(grid_to_rm(grid)), grid))
        if both_directions:
            scored.append((cost(grid_to_rm(reversed_rows(grid))), reversed_rows(grid)))

    # ---- 2. initial (C, D) candidates by annealing on violation counts ----
    viol_tabs = [grad_lat] * pp      # gradient tables used by threshold_sa

    def row_viol(grid, d, C):
        row = grid[d]
        return sum(1 for s in range(pp - 1) if pipe[row[s]][row[s + 1]] > C)

    def col_viol(grid, s, D):
        h = grid[0][s]
        tab = viol_tabs[s]
        return sum(1 for d in range(1, dp) if tab[grid[d][s]][h] > D)

    def threshold_sa(grid0, C, D, steps):
        """annealing on the number of links above (C, D); a grid with none, or None"""
        grid = [r[:] for r in grid0]
        v = sum(row_viol(grid, d, C) for d in range(dp)) + sum(col_viol(grid, s, D) for s in range(pp))
        if v == 0:
            return grid
        for it in range(steps):
            temp = 0.6 * (1 - it / steps) + 0.05
            if rng.random() < 0.05:
                # exchange the hub row with another row
                d2 = rng.randrange(1, dp) if dp > 1 else 0
                if d2 == 0:
                    continue
                before = row_viol(grid, 0, C) + row_viol(grid, d2, C) + sum(col_viol(grid, s, D) for s in range(pp))
                grid[0], grid[d2] = grid[d2], grid[0]
                after = row_viol(grid, 0, C) + row_viol(grid, d2, C) + sum(col_viol(grid, s, D) for s in range(pp))
                delta = after - before
                if delta <= 0 or rng.random() < math.exp(-delta / temp):
                    v += delta
                    if v == 0:
                        return grid
                else:
                    grid[0], grid[d2] = grid[d2], grid[0]
                continue
            d1 = rng.randrange(dp); s1 = rng.randrange(pp)
            d2 = rng.randrange(dp); s2 = rng.randrange(pp)
            a, b = grid[d1][s1], grid[d2][s2]
            if a == b:
                continue
            rows = {d1, d2}
            cols = set(range(pp)) if d1 == 0 or d2 == 0 else {s1, s2}
            before = sum(row_viol(grid, d, C) for d in rows) + sum(col_viol(grid, s, D) for s in cols)
            grid[d1][s1], grid[d2][s2] = b, a
            after = sum(row_viol(grid, d, C) for d in rows) + sum(col_viol(grid, s, D) for s in cols)
            delta = after - before
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                v += delta
                if v == 0:
                    return grid
            else:
                grid[d1][s1], grid[d2][s2] = a, b
        return None

    pipe_vals = sorted_values([pipe])

    # start grid: classes row-major along a greedy nearest-neighbour order (rows mostly single-class)
    order = [max(range(k), key=lambda x: cnt[x])]
    while len(order) < k:
        last = order[-1]
        order.append(min((x for x in range(k) if x not in order), key=lambda x: pipe[last][x]))
    seq = [x for x in order for _ in range(cnt[x])]
    grid0 = [seq[d * pp:(d + 1) * pp] for d in range(dp)]

    # smallest pipeline threshold reachable without a gradient constraint
    ci0 = 0
    while ci0 < len(pipe_vals) and time.time() - t_start < TIME_CAP * HYP_END:
        g = threshold_sa(grid0, pipe_vals[ci0], INF, VIOL_STEPS)
        if g is not None:
            grid0 = g
            break
        ci0 += 1

    # Pareto staircase by annealing, under three hypotheses on the first / last stage gradient
    candidates = []
    for ef, el in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5)):
        if time.time() - t_start > TIME_CAP * HYP_END:
            break
        tabs_h = grad_tables(ef, el)
        viol_tabs[:] = tabs_h
        dp_vals = sorted_values(tabs_h)
        grid, ci, di = grid0, ci0, len(dp_vals) - 1
        while ci < len(pipe_vals) and time.time() - t_start < TIME_CAP * HYP_END:
            C = pipe_vals[ci]
            improved = False
            while di >= 0 and time.time() - t_start < TIME_CAP * HYP_END:
                g = threshold_sa(grid, C, dp_vals[di], VIOL_STEPS)
                if g is None:
                    break
                grid, improved = g, True
                di -= 1
            if improved:
                candidates.append((C, dp_vals[di + 1], [r[:] for r in grid]))
            if di < 0:
                break
            ci += 1

    scored = []          # (cost_fn value, grid), every grid scored so far
    for _, _, g in candidates:
        add_scored(g)
    if not scored:
        add_scored(grid0, False)
    scored.sort(key=lambda x: x[0])

    # a few perturbed grids for a better-conditioned model fit
    for _, g0 in list(scored[:4]):
        for _ in range(4):
            g = [r[:] for r in g0]
            for _ in range(2):
                d1 = rng.randrange(dp); s1 = rng.randrange(pp); d2 = rng.randrange(dp); s2 = rng.randrange(pp)
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
            add_scored(g, False)
    scored.sort(key=lambda x: x[0])

    # ---- 3. surrogate T ~ a*C + b*D + c and the link-model fit ----
    def row_max(row):
        m = 0.0
        for s in range(pp - 1):
            v = pipe[row[s]][row[s + 1]]
            if v > m:
                m = v
        return m

    def col_max(g, s, tabs_):
        h = g[0][s]
        tab = tabs_[s]
        m = 0.0
        for d in range(1, dp):
            v = tab[g[d][s]][h]
            if v > m:
                m = v
        return m

    def bottlenecks(g, tabs_):
        """(C, D) of a grid"""
        return max(row_max(r) for r in g), max(col_max(g, s, tabs_) for s in range(pp))

    def lstsq3(X, y):
        """least squares with 3 parameters (normal equations, Gauss-Jordan)"""
        A = [[sum(X[i][p] * X[i][q] for i in range(len(X))) for q in range(3)] for p in range(3)]
        bvec = [sum(X[i][p] * y[i] for i in range(len(X))) for p in range(3)]
        M = [A[r][:] + [bvec[r]] for r in range(3)]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
            if abs(M[piv][col]) < 1e-12:
                return None
            M[col], M[piv] = M[piv], M[col]
            for r in range(3):
                if r != col:
                    f = M[r][col] / M[col][col]
                    for q in range(col, 4):
                        M[r][q] -= f * M[col][q]
        return [M[r][3] / M[r][r] for r in range(3)]

    def fit_link_model():
        """Best (residual, (a, b, c), (act, win, eff), ef, el) of T ~ aC + bD + c over the cost_fn values in
        `scored`, or None. The cost is affine in (C, D) when both are the bottlenecks, so the right link model
        fits almost exactly. Coordinate descent: (ef, el) under the nominal link model, then (act, win, eff),
        then (ef, el) again."""
        samples = []
        for c0, g in scored:
            if c0 < INF:
                pipe_pairs = {(r[s], r[s + 1]) for r in g for s in range(pp - 1)}
                grad_pairs = {(0 if s == 0 else 2 if s == pp - 1 else 1, g[d][s], g[0][s])
                              for d in range(1, dp) for s in range(pp)}
                samples.append((c0, list(pipe_pairs), list(grad_pairs)))
        y = [c0 for c0, _, _ in samples]
        fit = None

        def try_fit(act, win, eff, ef, el, Cs=None, tables=None):
            nonlocal fit
            if Cs is None:
                pt = link_tables(act, win, 1.0)[0]
                Cs = [max([pt[a][b] for a, b in pq] or [0.0]) for _, pq, _ in samples]
            if tables is None:
                tables = link_tables(act, win, eff)
            _, lat_, inv_ = tables
            wv = (1.0 + ef, 1.0, 1.0 + el)
            X = []
            for i, (_, _, gq) in enumerate(samples):
                D = max([lat_[r][h] + GRAD * wv[e] * inv_[r][h] for e, r, h in gq] or [0.0])
                X.append([Cs[i], D, 1.0])
            w = lstsq3(X, y)
            if w is None or w[0] <= 0 or w[1] <= 0:
                return
            res = sum((w[0] * X[i][0] + w[1] * X[i][1] + w[2] - y[i]) ** 2 for i in range(len(X)))
            if fit is None or res < fit[0] - 1e-9:
                fit = (res, w, (act, win, eff), ef, el)

        def fit_end_stages(act, win, eff):
            pt = link_tables(act, win, 1.0)[0]
            Cs = [max([pt[a][b] for a, b in pq] or [0.0]) for _, pq, _ in samples]
            tables = link_tables(act, win, eff)
            for ef in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
                for el in (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4):
                    try_fit(act, win, eff, ef, el, Cs, tables)

        if len(samples) >= 4:
            fit_end_stages(ACT, WINDOW, 1.0)
            if fit is not None:
                ef0, el0 = fit[3], fit[4]
                for act in (8e6, 8 * 1024 ** 2):
                    for win in (9.75e6, 10e6, 10.25e6, 10.5e6):
                        for eff in (1.0, 0.95, 0.9):
                            try_fit(act, win, eff, ef0, el0)
                fit_end_stages(*fit[2])
        return fit

    def add_samples(target):
        """more cost_fn values for the fit: 1-3 random swaps in one of the 8 best grids (moves the bottlenecks)"""
        tries = 0
        while sum(1 for c0, _ in scored if c0 < INF) < target and calls < budget // 4 and tries < 4 * target:
            tries += 1
            top = sorted(scored, key=lambda x: x[0])[:8]
            g = [r[:] for r in rng.choice(top)[1]]
            for _ in range(rng.randint(1, 3)):
                d1 = rng.randrange(dp); s1 = rng.randrange(pp); d2 = rng.randrange(dp); s2 = rng.randrange(pp)
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
            add_scored(g, False)

    add_samples(60)
    fit = fit_link_model() or (0, [256.0, 2.0, 0.0], (ACT, WINDOW, 1.0), 0.5, 0.0)
    _, (wa, wb, _), link_model, fit_ef, fit_el = fit
    pipe, grad_lat, grad_inv = link_tables(*link_model)
    pipe_vals = sorted_values([pipe])
    tabs = grad_tables(fit_ef, fit_el)

    def surrogate(g):
        C, D = bottlenecks(g, tabs)
        return wa * C + wb * D

    # ---- 4. surrogate SA ----
    def surrogate_sa(g0, steps, tfrac, eps):
        """annealing on wa*C + wb*D + eps * (sum of the row / column maxima) / (dp + pp)"""
        g = [r[:] for r in g0]
        rmx = [row_max(r) for r in g]
        cmx = [col_max(g, s, tabs) for s in range(pp)]

        def f(rmx, cmx):
            return wa * max(rmx) + wb * max(cmx) + eps * (wa * sum(rmx) + wb * sum(cmx)) / (dp + pp)

        cur = f(rmx, cmx)
        bestv, bestg = cur, [r[:] for r in g]
        temp0 = tfrac * cur
        for it in range(steps):
            temp = temp0 * (1 - it / steps) + 1e-9
            if rng.random() < 0.85:
                # swap two cells
                d1 = rng.randrange(dp); s1 = rng.randrange(pp)
                d2 = rng.randrange(dp); s2 = rng.randrange(pp)
                a, b = g[d1][s1], g[d2][s2]
                if a == b:
                    continue
                g[d1][s1], g[d2][s2] = b, a
                nr = rmx[:]
                nr[d1] = row_max(g[d1]); nr[d2] = row_max(g[d2])
                nc = cmx[:]
                if d1 == 0 or d2 == 0:
                    nc = [col_max(g, s, tabs) for s in range(pp)]
                else:
                    nc[s1] = col_max(g, s1, tabs); nc[s2] = col_max(g, s2, tabs)
                nv = f(nr, nc)
                if nv <= cur or rng.random() < math.exp((cur - nv) / temp):
                    cur, rmx, cmx = nv, nr, nc
                else:
                    g[d1][s1], g[d2][s2] = a, b
            else:
                # exchange the hub row with another row
                d2 = rng.randrange(1, dp) if dp > 1 else 0
                if d2 == 0:
                    continue
                g[0], g[d2] = g[d2], g[0]
                nr = rmx[:]
                nr[0], nr[d2] = nr[d2], nr[0]
                nc = [col_max(g, s, tabs) for s in range(pp)]
                nv = f(nr, nc)
                if nv <= cur or rng.random() < math.exp((cur - nv) / temp):
                    cur, rmx, cmx = nv, nr, nc
                else:
                    g[0], g[d2] = g[d2], g[0]
            if cur < bestv - 1e-12:
                bestv, bestg = cur, [r[:] for r in g]
        return bestv, bestg

    # banded constructions: classes column-major along a class order, so every pipeline walks the same order
    def banded(order):
        seq = [x for x in order for _ in range(cnt[x])]
        return [[seq[s * dp + d] for s in range(pp)] for d in range(dp)]

    if k <= 7:
        orders = [list(o) for o in itertools.permutations(range(k)) if o[0] < o[-1]]
    else:
        orders = []
        for first in range(k):
            if time.time() - t_start > TIME_CAP * BAND_END:
                break
            o = [first]
            while len(o) < k:
                o.append(min((x for x in range(k) if x not in o), key=lambda x: pipe[o[-1]][x]))
            orders.append(o)
        while len(orders) < 3000:
            o = list(range(k)); rng.shuffle(o); orders.append(o)
    band = []
    for o in orders:
        if time.time() - t_start > TIME_CAP * BAND_END:
            break
        g = banded(o)
        band.append((surrogate(g), g))
    band.sort(key=lambda x: x[0])
    for _, g in band[:4]:
        add_scored(g, False)
    scored.sort(key=lambda x: x[0])

    starts = [g for _, g in band[:4]]
    for _, g in scored:
        if all(g != h for h in starts):
            starts.append(g)
        if len(starts) >= 8:
            break
    # Under CPU contention (more than 1.2 wall seconds per CPU second so far) the surrogate SA hands part of its
    # window to the exact staircase, whose checks need a fixed amount of CPU work.
    slowdown = (time.time() - t_start) / max(time.process_time() - cpu_start, 1e-3)
    sa_end = t_start + TIME_CAP * SA_END
    stair_time = STAIR_TIME
    if slowdown > 1.2 and sa_end > time.time():
        moved = (sa_end - time.time()) * (1 - 1 / min(slowdown, 3.0))
        sa_end -= moved
        stair_time += moved
    runs = 0
    while time.time() < sa_end and runs < MAX_SA_RUNS:
        tfrac = (0.01, 0.03, 0.002)[(runs // len(starts)) % 3]
        eps = (1e-3, 0.1, 0.03)[runs % 3]
        _, g = surrogate_sa(starts[runs % len(starts)], SA_STEPS, tfrac, eps)
        add_scored(g)
        runs += 1
    scored.sort(key=lambda x: x[0])

    # ---- 5. exact (C, D) staircase ----
    def masks_for(C, D, tabs_):
        pipe_ok = [sum(1 << b for b in range(k) if pipe[a][b] <= C) for a in range(k)]
        member_ok = [[sum(1 << r for r in range(k) if tabs_[s][r][h] <= D) for h in range(k)] for s in range(pp)]
        return pipe_ok, member_ok

    def feasible_exact(C, D, cpu_limit, wall_deadline, tabs_=None):
        """grid meeting (C, D), None if proved infeasible, "TO" if undecided within cpu_limit CPU seconds or
        by wall_deadline"""
        pipe_ok, member_ok = masks_for(C, D, tabs if tabs_ is None else tabs_)
        return make_feasibility_solver(k, cnt, pp, dp, pipe_ok, member_ok)(max(cpu_limit, 0.01), wall_deadline)

    members_of_mask = [[r for r in range(k) if mm >> r & 1] for mm in range(1 << k)] if k <= MAX_K_EXACT else None

    def lns_repair(g0, C, D, time_limit):
        """Large-neighbourhood repair towards (C, D): free up to 4 rows (all rows with violations first,
        sometimes the hub row too) and refill them exactly with the same classes by a column-count DFS; the
        kept rows fix their cells and restrict the hub. Repeats until no violation is left (grid) or time out
        (None)."""
        stop = time.time() + time_limit
        pipe_ok, member_ok = masks_for(C, D, tabs)
        g = [r[:] for r in g0]

        def refill(free, with_hub):
            t0 = time.time()
            Rf = len(free)
            kept = [d for d in range(1, dp) if d not in free]
            rem = [0] * k
            for d in free:
                for s in range(pp):
                    rem[g[d][s]] += 1
            if with_hub:
                for s in range(pp):
                    rem[g[0][s]] += 1
            hub_options = []
            for s in range(pp):
                if with_hub:
                    hub_options.append([h for h in range(k) if all(member_ok[s][h] >> g[d][s] & 1 for d in kept)])
                else:
                    hub_options.append([g[0][s]])
            sol = [None] * pp
            failed = set()
            nodes = [0]

            def column_counts(s, h, prev):
                """count vectors of the freed rows' classes in column s (hub h), reachable from the previous
                column's count vector prev by allowed pipeline moves"""
                amask = member_ok[s][h]
                y = [0] * k
                if prev is None:
                    allowed = [r for r in members_of_mask[amask] if rem[r] > 0]
                    rng.shuffle(allowed)

                    def split(i, left):
                        if left == 0:
                            yield y[:]
                            return
                        if i == len(allowed):
                            return
                        r = allowed[i]
                        for v in range(min(left, rem[r]), -1, -1):
                            y[r] = v
                            yield from split(i + 1, left - v)
                        y[r] = 0
                    yield from split(0, Rf)
                    return
                src = [a for a in range(k) if prev[a]]
                rng.shuffle(src)
                succ = []
                for a in src:
                    lst = [b for b in members_of_mask[pipe_ok[a] & amask] if rem[b] > 0]
                    if not lst:
                        return
                    rng.shuffle(lst)
                    if a in lst and rng.random() < 0.8:
                        lst.remove(a)
                        lst.insert(0, a)
                    succ.append(lst)
                emitted = set()

                def move(i):
                    if i == len(src):
                        t = tuple(y)
                        if t not in emitted:
                            emitted.add(t)
                            yield list(t)
                        return
                    lst = succ[i]

                    def dist(j, left):
                        if left == 0:
                            yield from move(i + 1)
                            return
                        if j == len(lst):
                            return
                        b = lst[j]
                        lo = left if j == len(lst) - 1 else 0
                        for v in range(min(left, rem[b] - y[b]), lo - 1, -1):
                            y[b] += v
                            yield from dist(j + 1, left - v)
                            y[b] -= v
                    yield from dist(0, prev[src[i]])
                yield from move(0)

            def dfs(s, hprev, yprev):
                if s == pp:
                    return True
                nodes[0] += 1
                if nodes[0] & 63 == 0 and time.time() - t0 > 0.05:
                    raise TimeoutError
                key = (s, hprev, tuple(yprev) if yprev else None, tuple(rem))
                if key in failed:
                    return False
                hs = [h for h in hub_options[s] if (not with_hub or rem[h] > 0) and (hprev is None or pipe_ok[hprev] >> h & 1)]
                rng.shuffle(hs)
                for h in hs:
                    if with_hub:
                        rem[h] -= 1
                    for y in column_counts(s, h, yprev):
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
                failed.add(key)
                return False

            try:
                if not dfs(0, None, None):
                    return False
            except TimeoutError:
                return False
            # write the solution: hub row, then the freed rows column by column (bipartite matching of the
            # previous column's classes to this column's slots along allowed pipeline links)
            for s in range(pp):
                g[0][s] = sol[s][0]
            col = [r for r in range(k) for _ in range(sol[0][1][r])]
            for i, d in enumerate(free):
                g[d][0] = col[i]
            for s in range(1, pp):
                slots = [r for r in range(k) for _ in range(sol[s][1][r])]
                match = [-1] * Rf

                def augment(i, visited):
                    a = g[free[i]][s - 1]
                    for j in range(Rf):
                        if not visited[j] and pipe_ok[a] >> slots[j] & 1:
                            visited[j] = True
                            if match[j] < 0 or augment(match[j], visited):
                                match[j] = i
                                return True
                    return False
                for i in range(Rf):
                    augment(i, [False] * Rf)
                for j in range(Rf):
                    g[free[match[j]]][s] = slots[j]
            return True

        while time.time() < stop:
            bad = set()
            for d in range(1, dp):
                for s in range(pp):
                    if (s < pp - 1 and not pipe_ok[g[d][s]] >> g[d][s + 1] & 1) or not member_ok[s][g[0][s]] >> g[d][s] & 1:
                        bad.add(d)
                        break
            hub_bad = any(not pipe_ok[g[0][s]] >> g[0][s + 1] & 1 for s in range(pp - 1))
            if not bad and not hub_bad:
                return g
            free = list(bad)
            rng.shuffle(free)
            free = free[:4]
            others = [d for d in range(1, dp) if d not in free]
            rng.shuffle(others)
            while len(free) < 4 and others:
                free.append(others.pop())
            if not refill(sorted(free), hub_bad or rng.random() < 0.3):
                d1, d2 = rng.choice(free), rng.randrange(dp)
                s1, s2 = rng.randrange(pp), rng.randrange(pp)
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
        return None

    t_stair = time.time()
    if dp > 1 and k <= MAX_K_EXACT:
        stair_end = min(time.time() + stair_time, t_start + HARD_CAP - 1.0)
        model = None
        for round_ in range(3):
            # refit the link model with every cost_fn value so far; redo the staircase only if it changed
            add_samples(100)
            fit2 = fit_link_model()
            if fit2 is not None:
                if (fit2[2], fit2[3], fit2[4]) == model:
                    break
                model = (fit2[2], fit2[3], fit2[4])
                _, (wa, wb, _), link_model, fit_ef, fit_el = fit2
                pipe, grad_lat, grad_inv = link_tables(*link_model)
                pipe_vals = sorted_values([pipe])
                tabs = grad_tables(fit_ef, fit_el)
            elif round_ > 0:
                break
            dvals = sorted_values(tabs)
            incumbent = min(surrogate(g) for _, g in scored)
            # Passes with growing time per check: cheap proofs and finds first, so a few hard checks cannot use
            # up the window. Per pipeline threshold C: candidate D = those the surrogate rates within SLACK of the
            # incumbent; is the loosest feasible? then bisection for the smallest. Proved-infeasible and found
            # (C, D) pairs are kept across passes. Pass 0 visits C ascending, later passes descending (near the
            # incumbent's C first).
            infeasible_below = {}       # C -> largest D proved infeasible
            feasible_at = {}            # C -> smallest D with a grid
            for p_i, per in enumerate(PASS_TIME):
                for C in (pipe_vals if p_i == 0 else pipe_vals[::-1]):
                    if time.time() > stair_end:
                        break
                    cand = [D for D in dvals if wa * C + wb * D < incumbent * SLACK
                            and D > infeasible_below.get(C, -1.0) and D < feasible_at.get(C, INF)]
                    if not cand:
                        if wa * C + wb * dvals[0] >= incumbent * SLACK and p_i == 0:
                            break           # pass 0, C ascending: no larger C can help either
                        continue
                    g = feasible_exact(C, cand[-1], per, stair_end)
                    if g is None:
                        infeasible_below[C] = cand[-1]
                        continue
                    lo, hi = 0, len(cand) - 1
                    if g == "TO":
                        # undecided loosest D (many walks: hard leaves). Tighter D is often decided faster:
                        # gallop up from the tightest candidate until a grid is found
                        i, step, g = 0, 1, None
                        while i < len(cand) - 1 and time.time() < stair_end:
                            r = feasible_exact(C, cand[i], per, stair_end)
                            if isinstance(r, list):
                                g, hi = r, i
                                break
                            if r is None:
                                infeasible_below[C] = max(infeasible_below.get(C, -1.0), cand[i])
                                lo = i + 1
                            i += step
                            step *= 2
                        if g is None and p_i == 2:
                            base = [h for _, h in scored if bottlenecks(h, tabs)[0] <= C]
                            g = (lns_repair(min(base, key=surrogate), C, cand[-1], min(per / 2, stair_end - time.time()))
                                 if base else None)
                            lo, hi = 0, len(cand) - 1
                        if g is None:
                            continue
                    # cand[hi] is feasible (grid g): bisection for the smallest feasible D
                    while lo < hi and time.time() < stair_end:
                        mid = (lo + hi) // 2
                        g2 = feasible_exact(C, cand[mid], per, stair_end)
                        if g2 == "TO" and p_i == 2:
                            g2 = lns_repair(g, C, cand[mid], max(0.0, min(per / 2, stair_end - time.time())))
                        if isinstance(g2, list):
                            hi, g = mid, g2
                        else:
                            if g2 is None:
                                infeasible_below[C] = max(infeasible_below.get(C, -1.0), cand[mid])
                            lo = mid + 1
                    feasible_at[C] = cand[hi]
                    add_scored(g)
                    incumbent = min(incumbent, surrogate(g))
            if time.time() > stair_end:
                break
        scored.sort(key=lambda x: x[0])

        # rest of the window: the best grid's C with a smaller D (the most common miss)
        g = scored[0][1]
        while time.time() < stair_end - 0.2:
            C, D = bottlenecks(g, tabs)
            lower = [x for x in dvals if x < D - 1e-12]
            if not lower:
                break
            g2 = feasible_exact(C, lower[-1], (stair_end - time.time()) / 2, stair_end)
            if g2 == "TO":
                g2 = lns_repair(g, C, lower[-1], stair_end - time.time())
            if g2 is None:
                break
            g = g2
            add_scored(g)
        scored.sort(key=lambda x: x[0])

        # near-ties: the fitted model can order almost equal gradient links wrongly (e.g. a small output layer
        # on the last stage). Re-solve the best grid's C for the smallest D under nearby (ef, el); cost_fn decides.
        ens_end = min(time.time() + ENSEMBLE_TIME, t_start + HARD_CAP - 1.0)
        nearby = [(fit_ef, fit_el + 0.02), (fit_ef, fit_el + 0.05), (fit_ef + 0.05, fit_el), (fit_ef - 0.05, fit_el),
                  (fit_ef, 0.0), (fit_ef, fit_el / 2), (fit_ef + 0.05, fit_el + 0.02), (fit_ef - 0.05, fit_el + 0.02)]
        for ef_a, el_a in nearby:
            if ef_a < 0 or el_a < 0 or (ef_a, el_a) == (fit_ef, fit_el) or time.time() > ens_end:
                continue
            tabs_a = grad_tables(ef_a, el_a)
            C, D = bottlenecks(scored[0][1], tabs_a)
            lower = [x for x in sorted_values(tabs_a) if x < D - 1e-12]
            lo, hi, found = 0, len(lower), None
            while lo < hi and time.time() < ens_end:
                mid = (lo + hi) // 2
                r = feasible_exact(C, lower[mid], max(0.05, (ens_end - time.time()) / 3), ens_end, tabs_a)
                if isinstance(r, list):
                    hi, found = mid, r
                else:
                    lo = mid + 1
            if found is not None:
                add_scored(found)
                scored.sort(key=lambda x: x[0])
    refine_end = min(TIME_CAP + (time.time() - t_stair), HARD_CAP)

    # ---- 6. local search with cost_fn: cell swaps, hub-row exchanges, row-segment reversals ----
    def local_search(g, c, max_calls):
        g = [r[:] for r in g]
        stop = calls + max_calls
        stall = 0
        while calls < min(stop, budget) and time.time() - t_start < refine_end and stall < 4 * n:
            m = rng.random()
            if m < 0.8:
                d1 = rng.randrange(dp); s1 = rng.randrange(pp)
                d2 = rng.randrange(dp); s2 = rng.randrange(pp)
                if g[d1][s1] == g[d2][s2]:
                    continue
                g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]
                c2 = cost(grid_to_rm(g))
                if c2 < c:
                    c = c2; stall = 0
                else:
                    g[d1][s1], g[d2][s2] = g[d2][s2], g[d1][s1]; stall += 1
            elif m < 0.9:
                d1 = rng.randrange(1, dp) if dp > 1 else 0
                g[0], g[d1] = g[d1], g[0]
                c2 = cost(grid_to_rm(g))
                if c2 < c:
                    c = c2; stall = 0
                else:
                    g[0], g[d1] = g[d1], g[0]; stall += 1
            elif pp > 1:
                d1 = rng.randrange(dp)
                s1, s2 = sorted(rng.sample(range(pp), 2))
                g[d1][s1:s2 + 1] = g[d1][s1:s2 + 1][::-1]
                c2 = cost(grid_to_rm(g))
                if c2 < c:
                    c = c2; stall = 0
                else:
                    g[d1][s1:s2 + 1] = g[d1][s1:s2 + 1][::-1]; stall += 1
        return c, g

    remaining = budget - calls
    for i, (c, g) in enumerate(scored[:3]):
        local_search(g, c, remaining // 2 if i == 0 else remaining // 4)
    if calls < budget:
        local_search(rm_to_grid(best[1]), best[0], budget - calls)
    return best[1]
# EVOLVE-BLOCK-END
