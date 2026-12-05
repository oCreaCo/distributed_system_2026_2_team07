"""Round 10 candidates on the measured runs (same LOTO / strict / start band as r5_cand / r6_cand).
  python r10_cand.py <variant> [rank0|ph] [band]
variants: v31 | v32 (Wf 4, SB 5, RB 4.5, eff 1448/1514, mode mix) | h1 (v32 without eff) | h6 (eff only) |
          v32split | v32_pp2nofill / v31_pp2nofill (diagnostic: no slow-start fill for PP2) | v32_w<x> (Wf = x, SB = x + 1)"""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import r5_cand as R5
    import r4_cand as C
H, SS = R5.H, R5.H.SS
import r10_v32 as X
MiB = 1 << 20


def make(name, Wf=4.0, SB=5.0, RB=4.5, eff=X.EFF, mode="mix", pp2fill=True, v31=False):
    import r4_v31 as V31

    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, latfix, W, dp_eff = theta[:10]
        S, M, G = spec.pp, spec.M, spec.G
        fs = [f_layer * spec.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)]
        bs = [b_layer * spec.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)]
        kf = 14.0 if (pp2fill or S != 2) else 0.0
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
                    if v31:
                        T = V31.phase_time(c, dl, bw, sh, M, k_f=kf)
                    else:
                        T = X.phase_time(c, dl, bw, sh, M, k_f=kf, Wf=Wf, SB=SB, RB=RB, eff=eff, mode=mode)
                if ph == "F": t_f = max(t_f, T)
                else: t_b = max(t_b, T)
        t_dp = max(SS._dp_v3(spec, s, latfix, W, dp_eff) for s in range(S))
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        return {"iter": G * (t_f + t_b) + t_opt, "fwd": t_f, "bwd": t_b, "opt": t_opt}
    return dict(name=name, pb=pb, extra=[], net_idx=[5, 7, 8, 9])


VAR = {"v31": lambda: make("v3.1", v31=True), "v31_pp2nofill": lambda: make("v3.1 PP2 no fill", v31=True, pp2fill=False),
       "v32": lambda: make("v3.2"), "v32split": lambda: make("v3.2 split", mode="split"),
       "h1": lambda: make("H1 only", eff=1.0), "h6": lambda: make("H6 only", Wf=4.5, SB=4.5, RB=4.5),
       "v32_pp2nofill": lambda: make("v3.2 PP2 no fill", pp2fill=False)}

def stepsim_v32():
    """v3.2 as implemented in sim/stepsim.py (theta length 15; wire_eff applies to tc hops only)."""
    return dict(name="v3.2 (stepsim)", pb=SS.predict_breakdown, net_idx=[5, 7, 8, 9], frozen=[10, 11, 12, 13, 14],
                extra=[("hop_lat", 0.0, 0, 3), ("sock_buf_mb", 4.5, 1, 16), ("fill_k", 14.0, 0, 40),
                       ("inflight_mb", 4.0, 0.5, 16), ("wire_eff", X.EFF, 0.5, 1.0)])


VAR["v32ss"] = stepsim_v32

if __name__ == "__main__":
    v = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "orig"
    if v.startswith("v32_w"):
        x = float(v[5:]); cand = make(v, Wf=x, SB=x + 1)
    elif v.startswith("v32_rb"):
        x = float(v[6:]); cand = make(v, RB=x)
    elif v.startswith("v32_e"):
        x = float(v[5:]); cand = make(v, eff=x)
    else:
        cand = VAR[v]()
    if len(sys.argv) > 3 and sys.argv[3] == "band":
        R5.band(cand, mode)
    else:
        R5.run(cand, mode)

