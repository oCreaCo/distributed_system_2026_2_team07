"""Scratch: generic candidate family. opts:
  c_lat:   coefficient on the one-way latency inside the per-link time c = c_lat*l + x  (v2: 1)
  hop:     None | 'all' | 'rest'   extra per-micro-batch term lam * sum(l) or lam * (sum(l) - l_bottleneck)
  wpp:     True -> separate TCP window for pipeline links (extra param), else shared W
  hopx:    extra term k * (sum(x) - x_bottleneck) (fraction of the other hops' transfer time)
  const:   per-hop constant eps * (S-1)
Extra parameters are appended in this order: lam (hop), wpp, k (hopx), eps (const)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
SS = H.SS
ACT = SS.ACT_BYTES


def make(name, c_lat=0.0, hop="rest", wpp=False, hopx=False, const=False, lam0=0.5, wpp0=20.0, net_idx=None, kpair=False,
         sat=None, sat0=0.5, gw=False, gw_a=2.0, mu=False, mu0=0.3, dp="star", sscale=None, gam0=1.0, **kw):
    extra = []
    if hop: extra.append(("lam", lam0, 0, 3))
    if wpp: extra.append(("W_pp", wpp0, 0.5, 1000))
    if hopx: extra.append(("k_x", 0.05, 0, 1))
    if const: extra.append(("eps", 0.005, 0, 0.1))
    if kpair: extra.append(("kpair", 0.2, 0, 1))
    if sat: extra.append(("sat", sat0, 0.01, 10))
    if gw: extra.append(("kappa", 0.33, 0, 1))
    if mu: extra.append(("mu", mu0, 0, 2))
    if sscale == "fit": extra.append(("gamma", gam0, -2, 3))

    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, lat_fixed_ms, W, dp_eff = theta[:10]
        ex = list(theta[10:]); i = 0
        lam = ex[i] if hop else 0.0; i += bool(hop)
        Wp = ex[i] if wpp else W; i += bool(wpp)
        kx = ex[i] if hopx else 0.0; i += bool(hopx)
        eps = ex[i] if const else 0.0; i += bool(const)
        kp = ex[i] if kpair else 0.0; i += bool(kpair)
        sv = ex[i] if sat else 0.0; i += bool(sat)
        kap = ex[i] if gw else 0.0; i += bool(gw)
        muv = ex[i] if mu else 0.0; i += bool(mu)
        gam = ex[i] if sscale == "fit" else (sscale if isinstance(sscale, (int, float)) else 0.0)
        lam = lam * (spec.pp / 4.0) ** gam      # hop penalty grows with pipeline communicator size
        S, M, G = spec.pp, spec.M, spec.G
        fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        pf = pbk = 0.0
        for d in range(spec.dp):
            lat = np.zeros(S - 1); xx = np.zeros(S - 1)
            for s in range(S - 1):
                l, bw = spec.link(spec.pod[(s, d)], spec.pod[(s + 1, d)], lat_fixed_ms, Wp)
                lat[s] = l; xx[s] = ACT / bw
            t = c_lat * lat + xx
            cs = np.maximum(np.r_[0, t], np.r_[t, 0]) + kp * np.minimum(np.r_[0, t], np.r_[t, 0])
            extra_t = 0.0
            if S > 1:
                ib = int(np.argmax(t))
                if sat == "minx":      # hop latency penalty saturates at sat * x_h
                    lat = np.minimum(lat, sv * xx)
                elif sat == "x0":      # hop latency penalty scaled by min(1, x_h / sat)
                    lat = lat * np.minimum(1.0, xx / sv)
                elif sat == "minc":    # hop latency penalty capped at a constant (sat in units of 10 ms)
                    lat = np.minimum(lat, sv * 0.01)
                if hop == "all": extra_t += lam * lat.sum()
                elif hop == "rest": extra_t += lam * (lat.sum() - lat[ib])
                elif hop == "restv":   # bottleneck = hop maximising x_h + lam * (L - l_h)
                    ib = int(np.argmax(xx - lam * lat)); extra_t += lam * (lat.sum() - lat[ib])
                elif hop == "restw":   # other hops' latency weighted by their utilisation x_h / x_bottleneck
                    w = xx / xx[ib]; extra_t += lam * (np.dot(lat, w) - lat[ib])
                elif hop == "restw_lb":  # + bottleneck latency weighted by mu (=ex param 'lam' reused? no: c_lat)
                    w = xx / xx[ib]; extra_t += lam * (np.dot(lat, w) - lat[ib])
                if hopx: extra_t += kx * (xx.sum() - xx[ib])
                if mu: extra_t += muv * lat[ib]
                if const: extra_t += eps * (S - 1)
            g = kap * float(np.sum(gw_a * lat + xx)) if (gw and S > 1) else 0.0   # global in-flight window
            pf = max(pf, max(max(f, c) + alpha * min(f, c) for f, c in zip(fs, cs)) + extra_t, g)
            pbk = max(pbk, max(max(b, c) + alpha * min(b, c) for b, c in zip(bs, cs)) + extra_t, g)
        t_fwd = G * (M + S - 1) * pf
        t_bwd = G * (M + S - 1) * pbk
        dp_terms = []
        D = spec.dp
        for s in range(S):
            gb = spec.params(s) * 2
            if dp == "star" or D == 1:
                for d in range(1, D):
                    l, bw = spec.link(spec.pod[(s, d)], spec.pod[(s, 0)], lat_fixed_ms, W, dp_eff)
                    dp_terms.append(2 * (l + gb / bw))
            else:
                nxt = (lambda d: (d + 1) % D) if dp == "chain" else (lambda d: (d - 1) % D)
                # NCCL ring reduce to rank 0 (chain ends at 0) + ring broadcast from rank 0 (chain starts at 0)
                red, bc, d = [], [], 0
                for _ in range(D - 1):
                    bc.append((d, nxt(d))); d = nxt(d)
                d = nxt(0)
                for _ in range(D - 1):
                    red.append((d, nxt(d))); d = nxt(d)
                t = 0.0
                for links in (red, bc):
                    ls = [spec.link(spec.pod[(s, a)], spec.pod[(s, b)], lat_fixed_ms, W, dp_eff) for a, b in links]
                    t += max(gb / bw for _, bw in ls) + sum(l for l, _ in ls)
                dp_terms.append(t)
        t_dp = max(dp_terms) if dp_terms else 0.0
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        return {"iter": t_fwd + t_bwd + t_opt, "fwd": t_fwd / G, "bwd": t_bwd / G, "opt": t_opt}
    c = dict(name=name, pb=pb, extra=extra, **kw)
    if net_idx is not None: c["net_idx"] = net_idx
    return c


def run(c):
    m, runs = H.loto(c)
    th = m["theta_all"]
    print("   W %.2f dp_eff %.3f alpha %.3f beta %.3f latfix %.2f extras %s" % (th[8], th[9], th[4], th[5], th[7],
          [(e[0], round(v, 4)) for e, v in zip(c["extra"], th[10:])]))
    return m, runs


if __name__ == "__main__":
    import sys as _s
    if len(_s.argv) > 1:
        for a in _s.argv[1:]:
            run(eval(a))
        raise SystemExit
    for c in [make("x_rest+Wpp", wpp=True), make("x_all+Wpp", hop="all", wpp=True),
              make("x_rest+Wpp+hopx", wpp=True, hopx=True), make("x_rest+const", const=True),
              make("x_rest+hopx", hopx=True), make("cl1_rest+Wpp", c_lat=1.0, wpp=True)]:
        run(c)
