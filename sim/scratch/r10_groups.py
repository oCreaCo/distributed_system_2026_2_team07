"""Round 10: per-group LOTO (pairs, MAPE, bias) v3.1 vs v3.2 (rank0 targets), and the window-bound runs."""
import io, contextlib, itertools
import numpy as np
import r10_cand as RC
H = RC.H
res = {}
for k in ("v31", "v32ss"):
    RC.R5.retarget("orig")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        m, runs = H.loto(RC.VAR[k](), verbose=False)
    res[k] = {r["tag"]: r for r in runs if r["topology"] != "notc"}
groups = {}
for t, r in res["v31"].items():
    groups.setdefault(r.get("group", r["topology"]), []).append(t)
for g, ts in sorted(groups.items()):
    line = f"{g:16s} n {len(ts):2d}"
    for k in res:
        rs = [res[k][t] for t in ts]
        e = np.array([r["loo"] / r["measured"] - 1 for r in rs])
        agree = tot = 0
        for a, b in itertools.combinations(rs, 2):
            if abs(a["measured"] - b["measured"]) / min(a["measured"], b["measured"]) < 0.01: continue
            tot += 1; agree += (a["loo"] < b["loo"]) == (a["measured"] < b["measured"])
        line += f" | {k} MAPE {100*np.mean(abs(e)):4.1f} bias {100*np.mean(e):+5.1f} pairs {agree}/{tot}"
    print(line)
for t in ("T2_dplocal", "T2_identity", "T2_rnd0", "homo_d100_b1", "homo_d50_b1", "p2d4_c2s305_best", "p2d4_c2s305_bestrev", "p8d1_T1_identity", "T4_paper"):
    print(f"{t:22s}" + " ".join(f"{k} {100*(res[k][t]['loo']/res[k][t]['measured']-1):+5.1f}" for k in res))
