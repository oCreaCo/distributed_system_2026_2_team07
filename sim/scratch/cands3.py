"""Round 2 candidates built on v3 (pipeline hop term + NCCL ring chain DP). Options (extra params appended in order):
  mu:      + mu * (S/4)^g_mu * l_b   (latency of the bottleneck hop, partly visible)                       [param mu]
  sfun:    lam scaling with S: 'S' (v3, S/4), 'S1' ((S-1)/3), 'const' (1), 'S2' ((S/4)^2), 'hops' (number of
           non-bottleneck hops with l > thr, normalised to 2)
  cmu:     + c0 per micro-batch per non-bottleneck hop (constant handshake cost)                           [param c0]
  posw:    weight hops by position: 'up' / 'down' (only hops upstream / downstream of the bottleneck count)
           (not a parameter, a structural variant)
  updn:    separate lam for hops upstream (lam) and downstream (lam * r) of the bottleneck                  [param r]
  dpchunk: DP chain adds chunk/bw per chain link (pipelining fill), chunk in MB                            (fixed)
  dpring:  'chain' (v3) | 'star' (v2)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
SS = H.SS
ACT = SS.ACT_BYTES


def sfac(sfun, S):
    return {"S": S / 4, "S1": (S - 1) / 3, "const": 1.0, "S2": (S / 4) ** 2, "sqrt": (S / 4) ** 0.5}[sfun]


def make(name, mu=False, mu_s=True, sfun="S", cmu=False, updn=False, posw=None, dpchunk=0.0, dpring="chain",
         lam0=0.5, posabs=None, wsat=None, dphead=0.0, dphead2=False, **kw):
    extra = [("hop_lat", lam0, 0, 3)]
    if mu: extra.append(("mu", 0.1, 0, 2))
    if cmu: extra.append(("c0", 0.002, 0, 0.05))
    if updn: extra.append(("r", 1.0, 0, 5))
    if wsat == "mix": extra.append(("lam2", 0.2, 0, 3))

    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, latfix, W, dp_eff = theta[:10]
        ex = list(theta[10:]); hop_lat = ex.pop(0)
        muv = ex.pop(0) if mu else 0.0
        c0 = ex.pop(0) if cmu else 0.0
        rr = ex.pop(0) if updn else 1.0
        lam2 = ex.pop(0) if wsat == "mix" else 0.0
        S, M, G = spec.pp, spec.M, spec.G
        fac = sfac(sfun, S)
        lam = hop_lat * fac
        muS = muv * (fac if mu_s else 1.0)
        fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        pf = pbk = 0.0
        for d in range(spec.dp):
            ls, xs = [], []
            for h in range(S - 1):
                l, bw = spec.link(spec.pod[(h, d)], spec.pod[(h + 1, d)], latfix, W)
                ls.append(l); xs.append(ACT / bw)
            hopf = hopb = 0.0
            if xs:
                if posabs:   # absolute-position weights per phase (forward flows 0 -> S-1, backward S-1 -> 0)
                    wu = [(h + 1) / 2 for h in range(S - 1)]; wd = [(S - 1 - h) / 2 for h in range(S - 1)]
                    if posabs == "lin": wf, wb = wu, wd
                    elif posabs == "linrev": wf, wb = wd, wu
                    elif posabs == "lin2": wf, wb = [w * w / 2 for w in wu], [w * w / 2 for w in wd]
                    def pcost(w):
                        L = sum(hop_lat * wi * li for wi, li in zip(w, ls))
                        b = max(range(S - 1), key=lambda h: xs[h] - hop_lat * w[h] * ls[h])
                        return L - hop_lat * w[b] * ls[b]
                    hopf, hopb = pcost(wf), pcost(wb)
                elif wsat:   # other hops weighted by their load x_h / x_b (saturated hops expose their latency)
                    def wcost(b):
                        w = [min(1.0, xs[h] / xs[b]) for h in range(S - 1)]
                        if wsat == "w1": rest = lam * sum(w[h] * ls[h] for h in range(S - 1) if h != b)
                        elif wsat == "w2": rest = lam * sum(w[h] ** 2 * ls[h] for h in range(S - 1) if h != b)
                        else: rest = sum((lam + lam2 * fac * w[h]) * ls[h] for h in range(S - 1) if h != b)
                        return xs[b] + rest
                    b = max(range(S - 1), key=wcost)
                    hopf = hopb = wcost(b) - xs[b]
                else:
                    def cost(b):
                        up = sum(ls[:b]); dn = sum(ls[b + 1:])
                        if posw == "up": dn = 0.0
                        if posw == "down": up = 0.0
                        return xs[b] + lam * (up + rr * dn) + muS * ls[b] + c0 * (S - 2)
                    b = max(range(S - 1), key=cost)
                    hopf = hopb = cost(b) - xs[b]
            for s in range(S):
                c = max(xs[s - 1] if s > 0 else 0.0, xs[s] if s < S - 1 else 0.0)
                pf = max(pf, max(fs[s], c) + alpha * min(fs[s], c) + hopf)
                pbk = max(pbk, max(bs[s], c) + alpha * min(bs[s], c) + hopb)
        t_fwd = G * (M + S - 1) * pf
        t_bwd = G * (M + S - 1) * pbk
        D = spec.dp
        t_dp = 0.0
        ends = []
        for s in range(S):
            gb = spec.params(s) * 2
            if D == 1:
                ends.append(opt_pg * spec.params(s) / 1e9 * (1.0 if spec.offload else 0.3) - s * pbk)
                continue
            if dpring == "star":
                for d in range(1, D):
                    l, bw = spec.link(spec.pod[(s, d)], spec.pod[(s, 0)], latfix, W, dp_eff)
                    t_dp = max(t_dp, 2 * (l + gb / bw))
                continue
            t = 0.0
            for chain in ([(d, (d + 1) % D) for d in range(1, D)], [(d, d + 1) for d in range(D - 1)]):
                lk = [spec.link(spec.pod[(s, a)], spec.pod[(s, b_)], latfix, W, dp_eff) for a, b_ in chain]
                t += gb / min(bw for _, bw in lk) + sum(l for l, _ in lk)
                if dpchunk:
                    t += sum(dpchunk * 1e6 / bw for _, bw in lk[:-1])
            t_dp = max(t_dp, t - dphead * s * pbk)   # stage s finishes its backward s periods before stage 0
            o_s = opt_pg * spec.params(s) / 1e9 * (1.0 if spec.offload else 0.3)
            ends.append(max(o_s, t) + beta * min(o_s, t) - s * pbk)
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        if dphead2:   # per stage: its own optimizer work overlapped with its own DP sync, from its own backward end
            t_opt = max(ends)
        return {"iter": t_fwd + t_bwd + t_opt, "fwd": t_fwd / G, "bwd": t_bwd / G, "opt": t_opt}
    return dict(name=name, pb=pb, extra=extra, **kw)


def strict(cand):
    """PP8-excluded fit -> PP8 runs; 11-03-only fit -> 11-15 runs. Same start point as loto (v1 + 0.9 + extras)."""
    th0 = H.V1 + [0.9] + [e[1] for e in cand["extra"]]
    out = {}
    tr = [r for r in H.RUNS if r["spec"].pp != 8]
    th = H.fit_two_stage(cand, [dict(r) for r in tr], th0)
    te = [r for r in H.RUNS if r["spec"].pp == 8 and r["topology"] != "notc"]
    e = [cand["pb"](th, r["spec"])["iter"] / r["measured"] - 1 for r in te]
    out["pp8_excl_mape"] = 100 * float(np.mean(np.abs(e))); out["pp8_excl_bias"] = 100 * float(np.mean(e))
    out["pp8_excl_theta_extra"] = th[10:]
    tr = [r for r in H.RUNS if "group" not in r]
    th = H.fit_two_stage(cand, [dict(r) for r in tr], th0)
    te = [dict(r) for r in H.RUNS if "group" in r]
    for r in te:
        r["loo"] = cand["pb"](th, r["spec"])["iter"]
    m = H.metrics(te)
    out["date_split"] = dict(mape=m["mape_all"], pp8=m["mape_pp8"], pairs=f"{m['pairs']}/{m['pairs_tot']}",
                             rho=m["spearman"], regret=(m["regret_mean"], m["regret_max"]))
    return out


def run(c, do_strict=True):
    m, runs = H.loto(c)
    th = m["theta_all"]
    print("   W %.2f dp_eff %.3f beta %.3f extras %s" % (th[8], th[9], th[5], [(e[0], round(v, 4)) for e, v in zip(c["extra"], th[10:])]))
    if do_strict:
        s = strict(c)
        print("   strict: PP8-excluded MAPE %.1f bias %.1f (extras %s) | date split %s" % (
            s["pp8_excl_mape"], s["pp8_excl_bias"], [round(v, 3) for v in s["pp8_excl_theta_extra"]], s["date_split"]))
        m["strict"] = s
    return m, runs


if __name__ == "__main__":
    for a in sys.argv[1:]:
        run(eval(a))
