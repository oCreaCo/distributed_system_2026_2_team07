"""Round 4 candidates for the measured-run checks (same LOTO as compare_versions via harness.loto, strict checks as r3_iter).
theta = 10 base + [hop_lat, sock_buf_mb].
  hyb   : pipeline per replica = v3 form if the per-peer socket buffer c(S) * b >= one activation, else the local
          serialized-stage form (r4_model), fill (M - 1) P + sum c + k_f sum d.
  hybS  : same, local fill = (M + S - 1) P (v3's fill).
  python r4_cand.py <variant> [frozen_b]"""
import os, sys, io, contextlib, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stderr(io.StringIO()):
    import harness as H
SS = H.SS
MiB = 1 << 20
A = SS.ACT_BYTES
NF = MiB


def chan(S):
    return 2 if S <= 4 else 1


def local_P(c, dl, bw, sh, w):
    S = len(c)
    gs = 2 * dl + max(0.0, A - w) / bw
    gr = 2 * dl + max(0.0, A - w - NF) / bw
    P = max(c[0], gs[0], c[-1], gr[-1], A / bw.min())
    for s in range(1, S - 1):
        q = max(0.0, w - 2 * dl[s] * bw[s]) / bw[s] if sh[s] else 0.0
        P = max(P, c[s] + gr[s - 1] + gs[s] + q)
    return P


def make(variant, k_f=14.0, frozen_b=True):
    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, latfix, W, dp_eff, hop_lat, sbuf = theta[:12]
        S, M, G = spec.pp, spec.M, spec.G
        w = chan(S) * sbuf * MiB
        fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        if S == 1 or A <= w:
            pf, pbw = SS._pipe_v3(spec, fs, bs, alpha, latfix, W, hop_lat)
            if variant == "hybF" and S > 1:
                sd = 0.0
                for d in range(spec.dp):
                    sd = max(sd, sum(spec.link(spec.pod[(h, d)], spec.pod[(h + 1, d)], latfix, W)[0] for h in range(S - 1)))
                t_f = (M - 1) * pf + sum(fs) + k_f * sd
                t_b = (M - 1) * pbw + sum(bs) + k_f * sd
            else:
                t_f, t_b = (M + S - 1) * pf, (M + S - 1) * pbw
        else:
            t_f = t_b = 0.0
            for d in range(spec.dp):
                pods = [spec.pod[(s, d)] for s in range(S)]
                for ph, comp in (("F", fs), ("B", bs)):
                    pp = pods if ph == "F" else pods[::-1]
                    c = np.array(comp if ph == "F" else comp[::-1])
                    if spec.delay is None:
                        dl = np.full(S - 1, latfix / 1e3); bw = np.full(S - 1, 10e9 / 8); sh = np.zeros(S, bool)
                        if S > 2: sh[1:-1] = True
                    else:
                        dl = np.array([spec.delay[pp[h], pp[h + 1]] / 1e3 + latfix / 1e3 for h in range(S - 1)])
                        bw = np.array([spec.bw[pp[h], pp[h + 1]] * 1e9 / 8 for h in range(S - 1)])
                        sh = np.zeros(S, bool)
                        for s in range(1, S - 1):
                            sh[s] = (spec.delay[pp[s], pp[s - 1]] == spec.delay[pp[s], pp[s + 1]] and
                                     spec.bw[pp[s], pp[s - 1]] == spec.bw[pp[s], pp[s + 1]])
                    P = local_P(c, dl, bw, sh, w)
                    T = (M - 1) * P + c.sum() + k_f * dl.sum() if variant in ("hyb", "hybF") else (M + S - 1) * P
                    if ph == "F": t_f = max(t_f, T)
                    else: t_b = max(t_b, T)
        t_dp = max(SS._dp_v3(spec, s, latfix, W, dp_eff) for s in range(S))
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        return {"iter": G * (t_f + t_b) + t_opt, "fwd": t_f, "bwd": t_b, "opt": t_opt}
    c = dict(name=f"{variant}{'' if frozen_b else '_bfree'}", pb=pb, extra=[("hop_lat", 0.5, 0, 3), ("sock_buf_mb", 4.5, 2.0, 8.0)])
    if frozen_b:
        c["frozen"] = [11]
    return c


import r4_v31 as V31


def make31(k_f=14.0, b0=4.5, frozen=(10, 11), name="v3.1"):
    """theta = 10 base + [sock_buf_mb, fill_k]; pipeline = r4_v31 (no fitted pipeline parameter)."""
    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, latfix, W, dp_eff, sbuf, kf = theta[:12]
        S, M, G = spec.pp, spec.M, spec.G
        fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        t_f = t_b = 0.0
        for d in range(spec.dp):
            pods = [spec.pod[(s, d)] for s in range(S)]
            for ph, comp in (("F", fs), ("B", bs)):
                pp = pods if ph == "F" else pods[::-1]
                c = np.array(comp if ph == "F" else comp[::-1])
                if S == 1:
                    T = M * c[0]
                else:
                    if spec.delay is None:
                        dl = np.full(S - 1, latfix / 1e3); bw = np.full(S - 1, 10e9 / 8); sh = np.zeros(S, bool); sh[1:-1] = True
                    else:
                        dl = np.array([spec.delay[pp[h], pp[h + 1]] / 1e3 + latfix / 1e3 for h in range(S - 1)])
                        bw = np.array([spec.bw[pp[h], pp[h + 1]] * 1e9 / 8 for h in range(S - 1)])
                        sh = np.zeros(S, bool)
                        for s in range(1, S - 1):
                            sh[s] = (spec.delay[pp[s], pp[s - 1]] == spec.delay[pp[s], pp[s + 1]] and
                                     spec.bw[pp[s], pp[s - 1]] == spec.bw[pp[s], pp[s + 1]])
                    T = V31.phase_time(c, dl, bw, sh, M, b=sbuf * MiB, k_f=kf)
                if ph == "F": t_f = max(t_f, T)
                else: t_b = max(t_b, T)
        t_dp = max(SS._dp_v3(spec, s, latfix, W, dp_eff) for s in range(S))
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        return {"iter": G * (t_f + t_b) + t_opt, "fwd": t_f, "bwd": t_b, "opt": t_opt}
    return dict(name=name, pb=pb, extra=[("sock_buf_mb", b0, 2.0, 8.0), ("fill_k", k_f, 0.0, 40.0)], frozen=list(frozen),
                net_idx=[5, 7, 8, 9])


V3 = dict(name="v3 (harness)", pb=SS.predict_breakdown, extra=[("hop_lat", 0.5, 0, 3)])


def strict(cand, th_all):
    """fit without PP8 -> PP8 runs; date split (fit 11-03 -> test 11-15). Start = the all-run fit (as r3_iter)."""
    th0 = H.V1 + [0.9] + [e[1] for e in cand.get("extra", [])]
    tr = [r for r in H.RUNS if r["spec"].pp != 8]
    th = H.fit_two_stage(cand, [dict(r) for r in tr], th0)
    te = [r for r in H.RUNS if r["spec"].pp == 8 and r["topology"] != "notc"]
    e = [cand["pb"](th, r["spec"])["iter"] / r["measured"] - 1 for r in te]
    out = dict(pp8x_mape=100 * np.mean(np.abs(e)), pp8x_bias=100 * np.mean(e))
    tr = [r for r in H.RUNS if "group" not in r]
    th = H.fit_two_stage(cand, [dict(r) for r in tr], th0)
    te = [dict(r) for r in H.RUNS if "group" in r]
    for r in te:
        r["loo"] = cand["pb"](th, r["spec"])["iter"]
    md = H.metrics(te)
    out.update(date=md)
    print("   strict PP8-excluded: MAPE %.1f bias %+.1f | date split: MAPE %.2f PP8 %.1f pairs %s/%s rho %.3f regret %.2f/%.2f" % (
        out["pp8x_mape"], out["pp8x_bias"], md["mape_all"], md["mape_pp8"], md["pairs"], md["pairs_tot"], md["spearman"],
        md["regret_mean"], md["regret_max"]))
    return out


if __name__ == "__main__":
    v = sys.argv[1]
    cand = V3 if v == "v3" else make31() if v == "v31" else make31(frozen=(), name="v3.1 free b,k_f") if v == "v31free" else make(v, frozen_b=(len(sys.argv) < 3 or sys.argv[2] != "free"))
    t0 = time.time()
    with contextlib.redirect_stderr(io.StringIO()):
        m, runs = H.loto(cand)
        print("   theta_all", np.round(m["theta_all"], 4).tolist())
        strict(cand, m["theta_all"])
    print("   %.0f s" % (time.time() - t0))
