"""Scratch: exact pure-Python re-implementation of stepsim v3.1 predict() with incremental evaluation.

grid[d][s] = pod at (replica d, stage s).  rank_map[pod] = d * S + s.
Verified against stepsim.predict by verify() (random placements, all N).
Offline use only (reference search); not part of the deliverable.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DT = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.dirname(os.path.dirname(DT))
sys.path.insert(0, DT)
sys.path.insert(0, os.path.join(ROOT, "sim"))

import topologies as _T  # noqa: E402
_T.PARALLELISM.setdefault(128, (8, 16))   # N128 (outside the scored set): PP8 x DP16, as opt_v2's N128 tests

LAYER_PARAMS = 50_358_272
EMB_PARAMS = 63_582_208
HEAD_PARAMS = 4_200_450
A = float(2048 * 2048 * 2)
NF = float(1 << 20)
M, G = 64, 2


def load_theta(path=None):
    return list(json.load(open(path or os.path.join(ROOT, "sim", "theta.json"))).values())


class Model:
    def __init__(self, topo, theta=None):
        th = theta or load_theta()
        (f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, lat_fixed, tcp_win, dp_eff) = th[:10]
        sock_buf, fill_k = th[11], th[12]
        assert lat_fixed < 1e-12
        n, S, D, L = topo["n"], topo["pp"], topo["dp"], topo["layers"]
        self.n, self.S, self.D = n, S, D
        self.beta, self.fill_k = beta, fill_k
        delay, bw = topo["delay_ms"], topo["bandwidth_gbps"]
        self.dl = [[delay[i][j] / 1e3 for j in range(n)] for i in range(n)]
        self.B = [[bw[i][j] * 1e9 / 8 for j in range(n)] for i in range(n)]
        self.delay_raw, self.bw_raw = delay, bw
        fs = [f_layer * L + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * L + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        self.cf, self.cb = fs, bs[::-1]           # compute in flow order
        ch = 2 if S <= 4 else 1
        self.w = w = ch * sock_buf * (1 << 20)
        self.big = A > w
        # per-hop window/rate term
        self.xw = [[A * max(1 / self.B[i][j], 2 * self.dl[i][j] / w) if i != j else 0 for j in range(n)] for i in range(n)]
        params = [L * LAYER_PARAMS + (EMB_PARAMS if s == 0 else HEAD_PARAMS if s == S - 1 else 0) for s in range(S)]
        self.grad = [p * 2 for p in params]
        self.opt0 = opt_pg * max(params) / 1e9
        # DP link: (lat, bw)
        def link(a, b):
            lat = delay[a][b] / 1e3
            bwv = bw[a][b] * 1e9 / 8 * dp_eff
            if lat > 0:
                bwv = min(bwv, tcp_win * 1e6 / (2 * lat))
            return lat, bwv
        self.dlink = [[link(i, j) if i != j else (0.0, float("inf")) for j in range(n)] for i in range(n)]

    def shared(self, mid, prv, nxt):
        return self.delay_raw[mid][prv] == self.delay_raw[mid][nxt] and self.bw_raw[mid][prv] == self.bw_raw[mid][nxt]

    def phase(self, order, c):
        S = self.S
        dl, B, w, xw = self.dl, self.B, self.w, self.xw
        P = max(c)
        sd = 0.0
        for h in range(S - 1):
            a, b = order[h], order[h + 1]
            sd += dl[a][b]
            if xw[a][b] > P:
                P = xw[a][b]
        if S == 1:
            return M * c[0]
        if self.big:
            a, b = order[0], order[1]
            v = 2 * dl[a][b] + (A - w) / B[a][b]
            if v > P: P = v
            a, b = order[-2], order[-1]
            v = 2 * dl[a][b] + max(0.0, A - w - NF) / B[a][b]
            if v > P: P = v
            for i in range(1, S - 1):
                p, m, nx = order[i - 1], order[i], order[i + 1]
                d_in, B_in, d_out, B_out = dl[p][m], B[p][m], dl[m][nx], B[m][nx]
                q = max(0.0, w - 2 * d_out * B_out) / B_out if self.shared(m, p, nx) else 0.0
                v = c[i] + 2 * d_in + max(0.0, A - w - NF) / B_in + 2 * d_out + max(0.0, A - w) / B_out + q
                if v > P: P = v
        else:
            for i in range(1, S - 1):
                p, m, nx = order[i - 1], order[i], order[i + 1]
                d_in, d_out, B_out = dl[p][m], dl[m][nx], B[m][nx]
                v = max((2 * d_out + c[i] + max(0.0, 2 * A - w) / B_out) / 2,
                        (2 * d_in + 2 * d_out + c[i] + max(0.0, 4 * A - 2 * w - NF) / B_out) / 3)
                if self.shared(m, p, nx):
                    v = max(v, (2 * d_out + c[i] + max(0.0, 3 * A - w - NF) / B_out) / 2)
                if v > P: P = v
        return (M - 1) * P + sum(c) + self.fill_k * sd

    def replica(self, row):
        """(fwd, bwd) phase times of one replica (row = pods by stage)."""
        return self.phase(row, self.cf), self.phase(row[::-1], self.cb)

    def dp(self, col, s):
        """DP sync time of stage s, col = pods by replica."""
        D = self.D
        if D == 1:
            return 0.0
        t = 0.0
        dlink = self.dlink
        for chain in ([(d, (d + 1) % D) for d in range(1, D)], [(d, d + 1) for d in range(D - 1)]):
            mb, sl = float("inf"), 0.0
            for a, b in chain:
                lat, bwv = dlink[col[a]][col[b]]
                sl += lat
                if bwv < mb: mb = bwv
            t += self.grad[s] / mb + sl
        return t

    def combine(self, fw, bw_, dps):
        tdp = max(dps)
        x, y = self.opt0, tdp
        return G * (max(fw) + max(bw_)) + max(x, y) + self.beta * min(x, y)

    def full(self, grid):
        S, D = self.S, self.D
        reps = [self.replica(grid[d]) for d in range(D)]
        dps = [self.dp([grid[d][s] for d in range(D)], s) for s in range(S)]
        return self.combine([r[0] for r in reps], [r[1] for r in reps], dps)

    def grid_from_rank_map(self, rm):
        g = [[None] * self.S for _ in range(self.D)]
        for pod, r in enumerate(rm):
            g[r // self.S][r % self.S] = pod
        return g

    def rank_map(self, grid):
        rm = [0] * self.n
        for d in range(self.D):
            for s in range(self.S):
                rm[grid[d][s]] = d * self.S + s
        return rm


def verify(trials=200):
    import random
    import reference as REF
    import topologies as T
    theta = REF.load_theta()
    rng = random.Random(0)
    worst = 0
    for n in (8, 16, 32, 64):
        for seed in (6000, 6001, 6002):
            topo = T.make_topology(n, seed)
            m = Model(topo)
            for _ in range(trials // 4):
                rm = list(range(n))
                rng.shuffle(rm)
                a = REF.predict(theta, topo, rm)
                b = m.full(m.grid_from_rank_map(rm))
                worst = max(worst, abs(a - b) / a)
    print("max rel err", worst)


if __name__ == "__main__":
    verify()


def dp_smooth(m, col, s):
    """mean over both chains' links of grad / link bw (a smooth proxy of the bottleneck chain time)."""
    D = m.D
    if D == 1:
        return 0.0
    tot = 0.0
    for chain in ([(d, (d + 1) % D) for d in range(1, D)], [(d, d + 1) for d in range(D - 1)]):
        for a, b in chain:
            tot += m.grad[s] / m.dlink[col[a]][col[b]][1]
    return tot / (2 * (D - 1))
