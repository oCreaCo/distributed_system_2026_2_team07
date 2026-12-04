"""Round 6: every version with the breakdown targets of fit.load(targets) (rank0 = before, phase = fit.phase_targets).
Same procedures as r5_cand: harness LOTO (compare_versions procedure), r4_cand.strict, optimizer start band, residual cases.
  python r6_cand.py <v2|v3|v31> <rank0|phase> [band|strictband]"""
import os, sys, io, contextlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import harness as H
    import r4_cand as C
    import r5_cand as RC
CANDS = {"v2": lambda: dict(name="v2", pb=H.SS.predict_breakdown, extra=[]), "v3": lambda: C.V3, "v31": C.make31}


def use_targets(targets):
    with contextlib.redirect_stdout(io.StringIO()):
        H.RUNS[:] = H.FIT.load(targets)


if __name__ == "__main__":
    v, targets = sys.argv[1], sys.argv[2]
    cand = CANDS[v]()
    use_targets(targets)
    RC.retarget = lambda mode: None            # r5_cand.band / run must not touch the targets
    if len(sys.argv) > 3 and sys.argv[3] == "band":
        RC.band(cand, targets)
    elif len(sys.argv) > 3:
        pass
    else:
        t0 = time.time()
        RC.run(cand, targets)


def strict_band(cand, starts=((4.0, 0.9, 0.1), (8.0, 0.9, 0.1), (12.0, 0.9, 0.1), (8.0, 0.7, 0.1), (8.0, 0.9, 0.5))):
    """r4_cand.strict from the band's start points (W / dp_bw_eff / beta), to put a noise band on the strict checks."""
    for W, e, beta in starts:
        th0 = list(H.V1); th0[8], th0[5] = W, beta
        th0 += [e] + [x[1] for x in cand.get("extra", [])]
        with contextlib.redirect_stderr(io.StringIO()):
            th = H.fit_two_stage(cand, [dict(r) for r in H.RUNS if r["spec"].pp != 8], th0)
            err = [cand["pb"](th, r["spec"])["iter"] / r["measured"] - 1 for r in H.RUNS if r["spec"].pp == 8 and r["topology"] != "notc"]
            th = H.fit_two_stage(cand, [dict(r) for r in H.RUNS if "group" not in r], th0)
            te = [dict(r) for r in H.RUNS if "group" in r]
            for r in te:
                r["loo"] = cand["pb"](th, r["spec"])["iter"]
            md = H.metrics(te)
        print(f"W{W} e{e} b{beta}: PP8-excluded MAPE {100 * np.mean(np.abs(err)):.1f} bias {100 * np.mean(err):+.1f} | date split "
              f"MAPE {md['mape_all']:.2f} PP8 {md['mape_pp8']:.1f} pairs {md['pairs']}/{md['pairs_tot']} rho {md['spearman']:.3f} "
              f"regret {md['regret_mean']:.2f}/{md['regret_max']:.2f}")


if __name__ == "__main__" and len(sys.argv) > 3 and sys.argv[3] == "strictband":
    strict_band(cand)
