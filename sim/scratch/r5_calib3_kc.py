"""Round 5: k8s/calib3 run predictions of the kappa candidate (#66: v3.1 with kappa * c_s in the A > w middle-stage
cycle, phase targets; fitted on all 120 runs) next to v3.1, with the same channel / buffer overrides as
make_calib3_configs.py (v3.1_mech)."""
import os, sys, io, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import r5_cand as RC
    sys.path.insert(0, os.path.join(RC.H.ROOT, "k8s"))
    import make_calib3_configs as MC
H = RC.H
cand = RC.F.kc()
RC.retarget("ph")
with contextlib.redirect_stderr(io.StringIO()):
    th = H.fit_two_stage(cand, [dict(r) for r in H.RUNS], H.V1 + [0.9, 4.5, 14.0, 1.0])
print("kappa theta", [round(x, 4) for x in th])
pred = json.load(open(os.path.join(H.ROOT, "k8s", "calib3", "predictions.json")))
for batch in ("mech", "dp"):
    for r in json.load(open(os.path.join(H.ROOT, "k8s", "calib3", f"{batch}.json")))["runs"]:
        sp = MC.spec_of(r)
        k = cand["pb"](th, sp)["iter"]
        ch = int(r.get("env", {}).get("NCCL_NCHANNELS_PER_NET_PEER", 0)) or None
        line = f"{r['tag']:26s} v3.1 {pred[r['tag']]['v3.1']:6.1f}  kappa {k:6.1f}"
        if ch or r.get("sysctl"):
            sp.p2p_channels = ch; t2 = list(th); t2[10] = 16 if r.get("sysctl") else 4.5
            line += f"  | mech: v3.1 {pred[r['tag']]['v3.1_mech']:6.1f}  kappa {cand['pb'](t2, sp)['iter']:6.1f}"
        print(line)
