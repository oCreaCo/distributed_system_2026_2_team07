"""Round 10: ranking vs the event model (iteration = G (max_d T_F + max_d T_B) + v3 DP/opt with the event-fit theta) on
r4_rep_<set>.json event data (b4.5 = round-4 event config, *_h16 = round-10 config). Candidates use the same compute
(theta_v3, as the event runs) and DP/opt; only the pipeline differs.
  python r10_rank.py <set> [<set> ...]"""
import os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ARGS = sys.argv[1:]
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import r4_rank_fresh as RF
    import r4_rank as RK
import r4_v31 as V31, r10_v32 as X
TH = RK.TH


def pipe(spec, fn):
    S, L = spec.pp, spec.layers
    cf = np.full(S, TH["f_layer"] * L); cf[0] += TH["f_emb"]; cf[-1] += TH["f_emb"]
    cb = np.full(S, TH["b_layer"] * L); cb[0] += TH["b_emb"]; cb[-1] += TH["b_emb"]
    T = {"F": 0.0, "B": 0.0}
    for d in range(spec.dp):
        pods = [spec.pod[(s, d)] for s in range(S)]
        for ph, c in (("F", cf), ("B", cb[::-1])):
            pp = pods if ph == "F" else pods[::-1]
            dl = np.array([spec.delay[pp[h], pp[h + 1]] / 1e3 for h in range(S - 1)])
            bw = np.array([spec.bw[pp[h], pp[h + 1]] * 1e9 / 8 for h in range(S - 1)])
            sh = np.zeros(S, bool)
            for s in range(1, S - 1):
                sh[s] = spec.delay[pp[s], pp[s - 1]] == spec.delay[pp[s], pp[s + 1]] and spec.bw[pp[s], pp[s - 1]] == spec.bw[pp[s], pp[s + 1]]
            T[ph] = max(T[ph], fn(c, dl, bw, sh, spec.M))
    return spec.G * (T["F"] + T["B"]) + RK.dpopt(spec, RK.RB.TH_EV)


CANDS = {"v3.1": lambda sp: pipe(sp, V31.phase_time),
         "v3.2": lambda sp: pipe(sp, lambda *a: X.phase_time(*a, mode="mix")),
         "v3.2 split": lambda sp: pipe(sp, lambda *a: X.phase_time(*a, mode="split"))}

if __name__ == "__main__":
    for nm in ARGS:
        RF.evaluate(nm, CANDS)
