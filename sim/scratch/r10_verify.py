"""Round 10: stepsim with the v3.2 path == the pre-round-10 copy for every old theta file (all four predict_breakdown
values, exact float equality) over measured runs, big-N placements and random placements on generated N8-N64 topologies
(v3.1 thetas also with p2p_channels 1 / 2 / 3); and stepsim v3.2 == r10_cand's v3.2 on the tc runs.
  python r10_verify.py <pre-round-10 stepsim copy>"""
import os, sys, io, contextlib, json, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import r4_cand as C
    import r2_rank as RR
    import r10_cand as RC
H = C.H; SS = H.SS
sp_ = importlib.util.spec_from_file_location("ss_old", sys.argv[1]); OLD = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(OLD)
S = os.path.join(H.ROOT, "sim"); O = os.path.join(H.ROOT, "adrs", "dtfm_placement", "output")
FILES = [os.path.join(O, "sim_v2", "theta.json")] + [os.path.join(S, f) for f in (
    "theta_v2_phase.json", "theta_v3.json", "theta_v3_phase.json", "theta.json", "theta_v31_phase.json", "theta_v31_deploy.json")]
specs = [r["spec"] for r in H.RUNS]
for t in [t for s in ("train", "heldout") for t in RR.T.topology_set(s)[0]]:
    specs += [RR.spec_of(t, rm) for rm in RR.placements(t["name"]).values()] if t["n"] >= 32 else []
rng = np.random.default_rng(10)
for n in (8, 16, 32, 64):
    for seed in range(1000, 1006):
        t = RR.T.make_topology(n, seed)
        specs += [RR.spec_of(t, [int(x) for x in rng.permutation(n)]) for _ in range(8)]


def conv(sp):
    o = OLD.RunSpec.__new__(OLD.RunSpec); o.__dict__.update(sp.__dict__); return o


for f in FILES:
    th = list(json.load(open(f)).values())
    var = [None, 1, 2, 3] if len(th) == 13 else [None]
    bad = n = 0
    for sp in specs:
        for ch in var:
            sp.p2p_channels = ch
            a, b = SS.predict_breakdown(th, sp), OLD.predict_breakdown(th, conv(sp))
            n += 1; bad += any(a[k] != b[k] for k in a)
        sp.p2p_channels = None
    print(f"{os.path.relpath(f, H.ROOT):45s} len {len(th)}: {n} evaluations, {bad} differ")
th = list(json.load(open(os.path.join(S, "theta.json"))).values()) + [4.0, 1448 / 1514]
cand = RC.VAR["v32"]()
d = [abs(SS.predict_breakdown(th, r["spec"])[k] / cand["pb"](th, r["spec"])[k] - 1) for r in H.RUNS if r["spec"].delay is not None
     for k in ("iter", "fwd", "bwd")]
print("stepsim v3.2 vs r10_cand v3.2 (tc runs): max rel diff %.2e" % max(d))
