"""Round 5 candidates on the measured-run checks (harness LOTO = compare_versions procedure, strict = r4_cand.strict).
  python r5_cand.py <variant>
variants:
  v31        v3.1 as adopted (rank-0 fwd / bwd / opt breakdown targets)
  v31_tgt    v3.1, breakdown targets = phase times: fwd = last pipeline rank's forward (replica 0), bwd = rank-0 fwd + bwd - that
             (rank 0's logged bwd includes the barrier wait for the last stage's forward), opt unchanged
  v31_tgt_noopt   v31_tgt without the opt target
  v31_nobd   v3.1 fitted on iteration times only
  v31_ph     v3.1, targets from r5_steps.py (absolute per-rank timing: fwd = stage-0 start -> last stage's forward end,
             bwd = that -> rank 0's backward end, step means); ph_noopt without the opt target
Other variants are defined below (model changes)."""
import os, sys, io, contextlib, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import harness as H
    import r4_cand as C
SUMM = json.load(open(os.path.join(H.ROOT, "A100_results", "summary.json")))
PH = json.load(open(os.path.join(H.ROOT, "sim", "scratch", "r5_phases.json")))     # r5_steps.py


def retarget(mode):
    for r in H.RUNS:
        rk = {int(k): v for k, v in SUMM.get(r["tag"], {}).get("ranks", {}).items()}
        S = r["spec"].pp
        bd = r.setdefault("bd_orig", dict(r["breakdown"]))
        if mode == "orig":
            r["breakdown"] = dict(bd)
        elif mode == "nobd":
            r["breakdown"] = {}
        elif mode.startswith("ph") and r["tag"] in PH:     # absolute-time phases (r5_steps.py)
            p = PH[r["tag"]]
            r["breakdown"] = {"fwd": float(np.mean(p["Tf"])), "bwd": float(np.mean(p["Tb"])),
                              "opt": None if mode == "ph_noopt" else bd.get("opt")}
        elif rk and all(s in rk for s in range(S)):
            tf = max(rk[s]["fwd"] for s in range(S)); tb = rk[0]["fwd"] + rk[0]["bwd"] - tf
            r["breakdown"] = {"fwd": tf, "bwd": tb, "opt": None if mode == "tgt_noopt" else bd.get("opt")}
        else:
            r["breakdown"] = dict(bd)


def run(cand, mode="orig"):
    retarget(mode)
    t0 = time.time()
    with contextlib.redirect_stderr(io.StringIO()):
        m, runs = H.loto(cand, verbose=False)
        print(H.fmt(cand["name"] + "/" + mode, m))
        print("   theta_all", np.round(m["theta_all"], 4).tolist())
        s = C.strict(cand, m["theta_all"])
    per = {}
    for r in runs:
        if r["topology"] != "notc":
            per[r["tag"]] = r["loo"] / r["measured"] - 1
    print("   residual cases:", {k: round(100 * per[k], 1) for k in ("p8d1_T1_identity", "p8d1_T1_rev", "T2_dplocal", "T2_identity") if k in per},
          "c2s323 PP8 mean %+.1f" % (100 * np.mean([v for k, v in per.items() if k.startswith("p8_c2s323")])),
          "T2 MAPE %.1f" % (100 * np.mean([abs(v) for k, v in per.items() if k.startswith("T2_")])))
    print("   %.0f s" % (time.time() - t0))
    return m, s, per


def main():
    v = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == "band":
        if v in VARIANTS:
            band(VARIANTS[v](), sys.argv[3] if len(sys.argv) > 3 else "ph")
        else:
            band(C.make31() if v.startswith("v31") else C.V3, v.split("_", 1)[1] if "_" in v else "orig")
        return
    if v.startswith("v31"):
        mode = v[4:] or "orig"
        run(C.make31(), mode)
    elif v.startswith("v3_"):
        run(C.V3, v[3:])
    elif v.startswith("v2_"):
        run(dict(name="v2", pb=H.SS.predict_breakdown, extra=[]), v[3:])
    else:
        run(VARIANTS[v](), sys.argv[2] if len(sys.argv) > 2 else "ph")


def band(cand, mode, starts=((4.0, 0.9, 0.1), (8.0, 0.9, 0.1), (12.0, 0.9, 0.1), (8.0, 0.7, 0.1), (8.0, 0.9, 0.5))):
    """optimizer start band (as round 4 #62): start W / dp_bw_eff / beta varied, everything else as loto()."""
    retarget(mode)
    v1 = list(H.V1)
    for W, e, beta in starts:
        H.V1[8], H.V1[5] = W, beta
        runs = [dict(r) for r in H.RUNS]
        th0 = H.V1 + [e] + [x[1] for x in cand.get("extra", [])]
        with contextlib.redirect_stderr(io.StringIO()):
            th_all = H.fit_two_stage(cand, runs, th0)
            for t in sorted({r["topology"] for r in runs} - {"notc"}):
                th = H.fit_two_stage(cand, [r for r in runs if r["topology"] != t], th_all)
                for r in runs:
                    if r["topology"] == t:
                        r["loo"] = cand["pb"](th, r["spec"])["iter"]
        print(H.fmt(f"{cand['name']}/{mode} W{W} e{e} b{beta}", H.metrics(runs)))
    H.V1[:] = v1


import r5_forms as F
import r5_soft as SOFT
VARIANTS = {"share_none": lambda: SOFT.candidate("none"), "soft0.1": lambda: SOFT.candidate("soft", 0.1),
            "soft0.3": lambda: SOFT.candidate("soft", 0.3), "share_exact": lambda: SOFT.candidate("exact"),
            "kc": F.kc, "kc1": lambda: F.kc(1.0), "kc0.5": lambda: F.kc(0.5), "kc0": lambda: F.kc(0.0)}

if __name__ == "__main__":
    main()