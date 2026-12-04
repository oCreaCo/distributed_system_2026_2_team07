"""Round 5 model candidates (v3.1 variants) for r5_cand.py. Each returns a candidate dict for harness.loto.
  kc      : A > w middle-stage cycle with kappa * c_s instead of c_s (kappa fitted, theta[12] -> extra slot)
  soft    : smooth regime switch (goal 2): see period_soft
"""
import numpy as np
import r4_v31 as V31
import harness as H
SS = H.SS
MiB = 1 << 20; A = SS.ACT_BYTES; NF = MiB


def period_kc(c, dl, bw, sh, w, kc):
    S = len(c)
    P = max(c.max(), (A * np.maximum(1 / bw, 2 * dl / w)).max())
    if A > w:
        P = max(P, 2 * dl[0] + (A - w) / bw[0], 2 * dl[-1] + max(0.0, A - w - NF) / bw[-1])
        for s in range(1, S - 1):
            v = kc * c[s] + 2 * dl[s - 1] + max(0.0, A - w - NF) / bw[s - 1] + 2 * dl[s] + (A - w) / bw[s]
            if sh[s]: v += max(0.0, w - 2 * dl[s] * bw[s]) / bw[s]
            P = max(P, v)
        return P
    return max(P, V31.period(c, dl, bw, sh, w))


def replica_inputs(spec, pp, latfix):
    S = spec.pp
    if spec.delay is None:
        dl = np.full(S - 1, latfix / 1e3); bw = np.full(S - 1, 10e9 / 8); sh = np.zeros(S, bool); sh[1:-1] = True
        return dl, bw, sh
    dl = np.array([spec.delay[pp[h], pp[h + 1]] / 1e3 + latfix / 1e3 for h in range(S - 1)])
    bw = np.array([spec.bw[pp[h], pp[h + 1]] * 1e9 / 8 for h in range(S - 1)])
    sh = np.zeros(S, bool)
    for s in range(1, S - 1):
        sh[s] = (spec.delay[pp[s], pp[s - 1]] == spec.delay[pp[s], pp[s + 1]] and spec.bw[pp[s], pp[s - 1]] == spec.bw[pp[s], pp[s + 1]])
    return dl, bw, sh


def make_generic(name, period_fn, extra, frozen=()):
    """theta = 10 base + [sock_buf_mb, fill_k] + extra params; period_fn(c, dl, bw, sh, w, *extra_values)."""
    ne = len(extra)

    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, latfix, W, dp_eff, sbuf, kf = theta[:12]
        ex = theta[12:12 + ne]
        S, M, G = spec.pp, spec.M, spec.G
        fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        w = (spec.p2p_channels or (2 if S <= 4 else 1)) * sbuf * MiB
        t_f = t_b = 0.0
        for d in range(spec.dp):
            pods = [spec.pod[(s, d)] for s in range(S)]
            for ph, comp in (("F", fs), ("B", bs)):
                pp = pods if ph == "F" else pods[::-1]
                c = np.array(comp if ph == "F" else comp[::-1])
                if S == 1:
                    T = M * c[0]
                else:
                    dl, bw, sh = replica_inputs(spec, pp, latfix)
                    T = (M - 1) * period_fn(c, dl, bw, sh, w, *ex) + c.sum() + kf * dl.sum()
                if ph == "F": t_f = max(t_f, T)
                else: t_b = max(t_b, T)
        t_dp = max(SS._dp_v3(spec, s, latfix, W, dp_eff) for s in range(S))
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        return {"iter": G * (t_f + t_b) + t_opt, "fwd": t_f, "bwd": t_b, "opt": t_opt}
    return dict(name=name, pb=pb, extra=[("sock_buf_mb", 4.5, 2.0, 8.0), ("fill_k", 14.0, 0.0, 40.0)] + list(extra),
                frozen=[10, 11] + list(frozen), net_idx=[5, 7, 8, 9])


def kc(fixed=None):
    if fixed is None:
        return make_generic("kc free", period_kc, [("kc", 1.0, 0.0, 1.0)])
    return make_generic(f"kc {fixed}", period_kc, [("kc", fixed, 0.0, 1.0)], frozen=[12])
