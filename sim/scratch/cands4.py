"""Round 3 candidates: pipeline activation transfer at NOMINAL tc bandwidth x efficiency e_pp (no TCP window), suggested by
the homogeneous sweep (period = x_nominal + 2 l, d = 10..100 ms) and by nominal-x implied lambda being S-independent on
the same links (c2s305 PP4 0.83-0.93 vs PP8 0.95; T1 all-cross PP4 1.03 vs PP8 0.98). DP keeps the TCP-window model.
  sfun: lam scaling with S ('const', 'S', 'S1')
  extra params: hop_lat, e_pp
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cands3 as C3
H = C3.H; SS = H.SS; ACT = SS.ACT_BYTES


def make(name, sfun="const", lam0=0.8, e0=0.9, dphead=False, **kw):
    extra = [("hop_lat", lam0, 0, 3), ("e_pp", e0, 0.3, 1.0)]

    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, latfix, W, dp_eff = theta[:10]
        hop_lat, e_pp = theta[10], theta[11]
        S, M, G = spec.pp, spec.M, spec.G
        lam = hop_lat * C3.sfac(sfun, S)
        fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        pf = pbk = 0.0
        for d in range(spec.dp):
            ls, xs = [], []
            for h in range(S - 1):
                a, b = spec.pod[(h, d)], spec.pod[(h + 1, d)]
                if spec.delay is None:
                    l, bw = latfix / 1e3, 10e9 / 8
                else:
                    l, bw = spec.delay[a, b] / 1e3 + latfix / 1e3, spec.bw[a, b] * 1e9 / 8
                ls.append(l); xs.append(ACT / (bw * e_pp))
            hop = 0.0
            if xs:
                bb = max(range(S - 1), key=lambda h: xs[h] - lam * ls[h])
                hop = lam * (sum(ls) - ls[bb])
            for s in range(S):
                c = max(xs[s - 1] if s > 0 else 0.0, xs[s] if s < S - 1 else 0.0)
                pf = max(pf, max(fs[s], c) + alpha * min(fs[s], c) + hop)
                pbk = max(pbk, max(bs[s], c) + alpha * min(bs[s], c) + hop)
        t_fwd = G * (M + S - 1) * pf; t_bwd = G * (M + S - 1) * pbk
        t_dp = 0.0
        for s in range(S):
            t = SS._dp_v3(spec, s, latfix, W, dp_eff)
            if dphead: t -= s * pbk
            t_dp = max(t_dp, t)
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        return {"iter": t_fwd + t_bwd + t_opt, "fwd": t_fwd / G, "bwd": t_bwd / G, "opt": t_opt}
    return dict(name=name, pb=pb, extra=extra, **kw)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        c = eval(a)
        print("==", c["name"], flush=True)
        C3.run(c)
