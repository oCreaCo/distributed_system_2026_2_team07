"""Scratch: candidate step-time models (v2 + extra pipeline terms), evaluated with harness.loto."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
SS = H.SS
ACT = SS.ACT_BYTES


def make_pb(kind):
    """kind selects the extra pipeline term; theta[10:] holds its parameters."""
    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, lat_fixed_ms, W, dp_eff = theta[:10]
        ex = theta[10:]
        S, M, G = spec.pp, spec.M, spec.G
        fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        pf = pbk = 0.0
        for d in range(spec.dp):
            lat, xx = [], []
            for s in range(S - 1):
                l, bw = spec.link(spec.pod[(s, d)], spec.pod[(s + 1, d)], lat_fixed_ms, W)
                lat.append(l); xx.append(ACT / bw)
            lat = np.array(lat); xx = np.array(xx)
            a_lat = ex[1] if kind in ("hop_a",) else 0.0 if kind.startswith("x_") else 1.0
            t = a_lat * lat + xx if S > 1 else np.zeros(0)
            cin = np.r_[0, t]; cout = np.r_[t, 0]
            cs = np.maximum(cin, cout)
            if kind == "stage_k":
                cs = cs + ex[0] * np.minimum(cin, cout)
            extra = 0.0
            if S > 1:
                if kind in ("hop", "hop_a"):
                    extra = ex[0] * lat.sum()
                elif kind == "hop_rest":
                    extra = ex[0] * (lat.sum() - lat[np.argmax(t)])
                elif kind == "hop_rest2":
                    extra = ex[0] * (lat.sum() - lat[np.argmax(t)]) + ex[1] * lat[np.argmax(t)]
                elif kind == "x_rest":          # c = x; lam*(sum l - l_bottleneck)
                    extra = ex[0] * (lat.sum() - lat[np.argmax(t)])
                elif kind == "x_rest2":         # + mu * l_bottleneck
                    extra = ex[0] * (lat.sum() - lat[np.argmax(t)]) + ex[1] * lat[np.argmax(t)]
                elif kind == "x_all":
                    extra = ex[0] * lat.sum()
                elif kind == "sumall":
                    extra = ex[0] * (t.sum() - t.max())
            pf = max(pf, max(max(f, c) + alpha * min(f, c) for f, c in zip(fs, cs)) + extra)
            pbk = max(pbk, max(max(b, c) + alpha * min(b, c) for b, c in zip(bs, cs)) + extra)
        t_fwd = G * (M + S - 1) * pf
        t_bwd = G * (M + S - 1) * pbk
        dp_terms = []
        for s in range(S):
            gb = spec.params(s) * 2
            for d in range(1, spec.dp):
                l, bw = spec.link(spec.pod[(s, d)], spec.pod[(s, 0)], lat_fixed_ms, W, dp_eff)
                dp_terms.append(2 * (l + gb / bw))
        t_dp = max(dp_terms) if dp_terms else 0.0
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        return {"iter": t_fwd + t_bwd + t_opt, "fwd": t_fwd / G, "bwd": t_bwd / G, "opt": t_opt}
    return pb


CANDS = {
    "v2-reimpl": dict(pb=make_pb("none"), extra=[]),
    "hop": dict(pb=make_pb("hop"), extra=[("lam", 0.1, 0, 3)]),
    "hop_rest": dict(pb=make_pb("hop_rest"), extra=[("lam", 0.1, 0, 3)]),
    "hop_rest2": dict(pb=make_pb("hop_rest2"), extra=[("lam", 0.1, 0, 3), ("lam_max", 0.0, -1, 3)]),
    "hop_a": dict(pb=make_pb("hop_a"), extra=[("lam", 0.1, 0, 3), ("a_lat", 1.0, 0, 3)]),
    "stage_k": dict(pb=make_pb("stage_k"), extra=[("k", 0.1, 0, 1)]),
    "sumall": dict(pb=make_pb("sumall"), extra=[("k", 0.1, 0, 1)]),
}

if __name__ == "__main__":
    for n in (sys.argv[1:] or CANDS):
        c = dict(CANDS[n], name=n)
        m, _ = H.loto(c)
        print("   theta_all extras:", np.round(m["theta_all"][8:], 4))
