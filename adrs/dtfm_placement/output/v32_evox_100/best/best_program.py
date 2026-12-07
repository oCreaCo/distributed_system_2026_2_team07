"""Adaptive Large Neighborhood Search (ALNS) for GPU placement in DT-FM.

A placement is rank_map: rank_map[gpu] = rank, stage = rank % pp, replica = rank // pp.
GPUs sharing a stage sync gradients through replica 0 (hundreds of MB); GPUs sharing
a replica form a pipeline (8 MB activations, 128 micro-batches).

This solver is a *ruin-and-recreate* metaheuristic, not a genetic algorithm:

  1. Effective bandwidth W[i][j] = min(bw_gbps, 40/delay_ms) models the TCP-window limit.
  2. Multi-start construction: replica-0 pipeline via greedy + 2-opt (maximin bottleneck);
     remaining replicas greedily matched by inverse-bandwidth (DP round-trip + pipeline link).
  3. Free proxy-cost simulated annealing polishes each seed (zero cost_fn calls). The proxy
     mirrors the simulator's asymmetry: the pipeline term is a *bottleneck* (max inverse-BW
     over all adjacent links, since the slowest link bounds every micro-batch) while the DP
     term is a *sum* of inverse-BW round-trips through replica 0.
  4. ALNS loop: each iteration ruins a structured part of the placement (a whole stage /
     column, a whole replica / row, or a small random subset) and recreates it with a greedy
     inverse-bandwidth repair plus a proxy swap-descent on the affected slots. Only one
     cost_fn call is spent per iteration, so thousands of neighbourhoods are explored.
  5. Adaptive operator weights (roulette selection) favour ruin operators that yield improving
     solutions; a light SA acceptance with reheating on stagnation escapes shallow traps.
"""
import math
import random


# EVOLVE-BLOCK-START
def schedule(delay_ms, bandwidth_gbps, pp, dp, cost_fn, budget):
    """Return a rank_map (a permutation of 0..pp*dp-1) with low predicted iteration time.

    delay_ms[i][j], bandwidth_gbps[i][j]: link from GPU i to GPU j.
    cost_fn(rank_map) -> predicted seconds per training iteration. Each call counts toward
    `budget`; calling it more than `budget` times raises an error, so stop before that.
    """
    n = pp * dp
    rng = random.Random(0)
    calls = 0

    def cost(rm):
        nonlocal calls
        calls += 1
        return cost_fn(rm)

    # Effective bandwidth: min(nominal, TCP-window limit 40/delay_ms).
    W = [[0.0] * n for _ in range(n)]
    for i in range(n):
        Wi = W[i]
        for j in range(n):
            if i == j:
                Wi[j] = float('inf')
            else:
                bw = bandwidth_gbps[i][j]
                d = delay_ms[i][j]
                Wi[j] = min(bw, 40.0 / d) if d > 0 else bw

    def inv(a, b):
        w = W[a][b]
        return 1.0 / w if w > 0 else 1e9

    # --- Structure-aware proxy (zero cost_fn calls) --------------------------
    def proxy_rank(rank_gpu):
        # DP gradient sync: sum of bidirectional inverse-BW round-trips to the
        # stage hub (replica 0).
        dp_c = 0.0
        for s in range(pp):
            hub = rank_gpu[s]
            for r in range(1, dp):
                g = rank_gpu[s + pp * r]
                dp_c += inv(hub, g) + inv(g, hub)
        # Pipeline: the slowest adjacent link bounds every micro-batch, so the
        # pipeline term is a bottleneck (max), scaled by pp for comparability.
        pm = 0.0
        for r in range(dp):
            base = pp * r
            for s in range(pp - 1):
                a = rank_gpu[base + s]
                b = rank_gpu[base + s + 1]
                v = inv(a, b) + inv(b, a)
                if v > pm:
                    pm = v
        return pp * pm + dp_c

    def proxy(rm):
        rank_gpu = [0] * n
        for g in range(n):
            rank_gpu[rm[g]] = g
        return proxy_rank(rank_gpu)

    # --- Structure-aware construction ---------------------------------------
    def path_bottleneck(path):
        if len(path) < 2:
            return float('inf')
        return min(W[path[i]][path[i + 1]] for i in range(len(path) - 1))

    def two_opt(path):
        # 2-opt: reverse segments to raise the minimum (bottleneck) effective
        # link bandwidth along the pipeline path.
        best = path[:]
        bs = path_bottleneck(best)
        improved = True
        while improved:
            improved = False
            for i in range(len(best) - 1):
                for j in range(i + 1, len(best)):
                    new = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                    sc = path_bottleneck(new)
                    if sc > bs:
                        best, bs = new, sc
                        improved = True
        return best

    def build_seed(seed):
        rng2 = random.Random(seed)
        starts = list(range(n))
        rng2.shuffle(starts)
        best_path = None
        best_bn = -1.0
        for start in starts:
            path = [start]
            rem = set(range(n))
            rem.discard(start)
            for _ in range(pp - 1):
                last = path[-1]
                cands = sorted(rem, key=lambda g: -W[last][g])
                if seed == 0:
                    nxt = cands[0]
                else:
                    top = cands[:min(3, len(cands))]
                    nxt = rng2.choice(top)
                path.append(nxt)
                rem.discard(nxt)
            path = two_opt(path)
            bn = path_bottleneck(path)
            if bn > best_bn:
                best_bn = bn
                best_path = path

        rank_map = [0] * n
        rank_inv = {}
        for s, g in enumerate(best_path):
            rank_map[g] = s
            rank_inv[(s, 0)] = g
        assigned = set(best_path)
        # Remaining replicas: greedily minimise inverse-BW of the DP round-trip
        # to replica 0 plus the pipeline link from the previous stage.
        for r in range(1, dp):
            for s in range(pp):
                cands = [g for g in range(n) if g not in assigned]
                if not cands:
                    break

                def score(g, s=s, r=r):
                    v = inv(best_path[s], g) + inv(g, best_path[s])
                    if s > 0:
                        prev = rank_inv[(s - 1, r)]
                        v += inv(prev, g) + inv(g, prev)
                    return -v

                g = max(cands, key=score)
                rank_inv[(s, r)] = g
                assigned.add(g)
                rank_map[g] = s + pp * r
        return rank_map

    # --- Proxy-cost simulated annealing (free polish) -----------------------
    def propose(rm, prng):
        new = rm[:]
        if dp > 1 and prng.random() < 0.5:
            s = prng.randrange(pp)
            group = [g for g in range(n) if new[g] % pp == s]
            if len(group) >= 2:
                x, y = prng.sample(group, 2)
            else:
                x, y = prng.sample(range(n), 2)
        else:
            x, y = prng.sample(range(n), 2)
        new[x], new[y] = new[y], new[x]
        return new

    def proxy_sa(rm, iters, seed):
        prng = random.Random(seed)
        cur = rm[:]
        cur_p = proxy(cur)
        best = cur[:]
        best_p = cur_p
        T0 = max(1e-3, 0.05 * cur_p)
        for it in range(iters):
            T = T0 * (0.005 ** (it / max(1, iters)))
            new = propose(cur, prng)
            new_p = proxy(new)
            delta = new_p - cur_p
            if delta < 0 or prng.random() < math.exp(-delta / (T + 1e-12)):
                cur = new
                cur_p = new_p
                if cur_p < best_p:
                    best = cur[:]
                    best_p = cur_p
        return best

    # --- ALNS ruin & recreate -----------------------------------------------
    def slot_incr(rank_gpu, slot, g):
        # Additive inverse-BW contribution of placing GPU g at rank `slot`.
        s = slot % pp
        r = slot // pp
        c = 0.0
        if r == 0:
            for rr in range(1, dp):
                o = rank_gpu[s + pp * rr]
                if o >= 0:
                    c += inv(g, o) + inv(o, g)
        else:
            hub = rank_gpu[s]
            if hub >= 0:
                c += inv(hub, g) + inv(g, hub)
        if s > 0:
            p = rank_gpu[slot - 1]
            if p >= 0:
                c += inv(p, g) + inv(g, p)
        if s < pp - 1:
            nx = rank_gpu[slot + 1]
            if nx >= 0:
                c += inv(g, nx) + inv(nx, g)
        return c

    def polish_slots(rank_gpu, slots, prng, iters):
        # First-improvement swap descent on the proxy over the affected slots.
        if len(slots) < 2:
            return
        cur_p = proxy_rank(rank_gpu)
        for _ in range(iters):
            a, b = prng.sample(slots, 2)
            rank_gpu[a], rank_gpu[b] = rank_gpu[b], rank_gpu[a]
            np_ = proxy_rank(rank_gpu)
            if np_ < cur_p:
                cur_p = np_
            else:
                rank_gpu[a], rank_gpu[b] = rank_gpu[b], rank_gpu[a]

    def ruin_recreate(rm, prng, op):
        rank_gpu = [0] * n
        for g in range(n):
            rank_gpu[rm[g]] = g

        if op == 0:
            k = min(n, prng.randint(2, 5))
            slots = prng.sample(range(n), k)
        elif op == 1 and pp >= 2:
            s = prng.randrange(pp)
            slots = [s + pp * r for r in range(dp)]
        elif op == 2:
            r = prng.randrange(dp)
            slots = [pp * r + s for s in range(pp)]
        else:
            slots = prng.sample(range(n), 2)

        removed = [rank_gpu[sl] for sl in slots]
        for sl in slots:
            rank_gpu[sl] = -1

        hubs = [sl for sl in slots if sl < pp]
        others = [sl for sl in slots if sl >= pp]
        prng.shuffle(hubs)
        prng.shuffle(others)
        avail = list(removed)
        for sl in hubs + others:
            best_g = None
            best_v = None
            for g in avail:
                v = slot_incr(rank_gpu, sl, g)
                if best_v is None or v < best_v:
                    best_v = v
                    best_g = g
            rank_gpu[sl] = best_g
            avail.remove(best_g)

        polish_slots(rank_gpu, slots, prng, 3 * len(slots))

        new_rm = [0] * n
        for rank in range(n):
            new_rm[rank_gpu[rank]] = rank
        return new_rm

    # --- Multi-start: seed, polish (free), then evaluate with cost_fn -------
    num_seeds = min(5, max(2, budget // 300))
    sa_iters = max(800, 40 * n)
    candidates = []
    for k in range(num_seeds):
        seed_rm = build_seed(seed=k)
        candidates.append(seed_rm)
        candidates.append(proxy_sa(seed_rm, iters=sa_iters, seed=1000 + k))
    rand_rm = list(range(n))
    rng.shuffle(rand_rm)
    candidates.append(rand_rm)

    scored = []
    for rm in candidates:
        if calls >= budget:
            break
        scored.append((cost(rm), rm))
    scored.sort(key=lambda x: x[0])
    best_c, best_rm = scored[0]

    # --- ALNS loop with adaptive operator weights ---------------------------
    cur_rm = best_rm[:]
    cur_c = best_c
    prng = random.Random(777)
    num_ops = 4
    weights = [1.0] * num_ops
    scores = [0.0] * num_ops
    uses = [0] * num_ops
    stall = 0
    T = max(1e-3, 0.02 * best_c)
    while calls < budget:
        tot = sum(weights)
        r = prng.random() * tot
        op = 0
        acc = 0.0
        for i in range(num_ops):
            acc += weights[i]
            if r <= acc:
                op = i
                break
        cand = ruin_recreate(cur_rm, prng, op)
        cc = cost(cand)
        uses[op] += 1
        if cc < cur_c:
            cur_rm = cand
            cur_c = cc
            scores[op] += 1.0
            stall = 0
            if cc < best_c:
                best_c = cc
                best_rm = cand[:]
        else:
            if prng.random() < math.exp(-(cc - cur_c) / (T + 1e-12)):
                cur_rm = cand
                cur_c = cc
                scores[op] += 0.3
            stall += 1
        if sum(uses) >= 30:
            for i in range(num_ops):
                if uses[i] > 0:
                    weights[i] = 0.7 * weights[i] + 0.3 * (scores[i] / uses[i] + 0.1)
            scores = [0.0] * num_ops
            uses = [0] * num_ops
        if stall > 40:
            cur_rm = best_rm[:]
            cur_c = best_c
            stall = 0
            T = max(1e-3, 0.02 * best_c)

    return best_rm
# EVOLVE-BLOCK-END
