"""Round 5: stepsim after the p2p_channels argument == HEAD for v2 / v3 / v3.1 (theta files) over the 120 measured specs +
the big-N placements, and the override changes only what it should.  python r5_verify.py <HEAD stepsim copy>"""
import os, sys, io, contextlib, json, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import r4_cand as C
    import r2_rank as RR
H = C.H; SS = H.SS
sp_ = importlib.util.spec_from_file_location("ss_head", sys.argv[1]); OLD = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(OLD)
TH = {"v2": os.path.join(H.ROOT, "adrs", "dtfm_placement", "output", "sim_v2", "theta.json"),
      "v3": os.path.join(H.ROOT, "sim", "theta_v3.json"), "v3.1": os.path.join(H.ROOT, "sim", "theta.json")}
specs = [r["spec"] for r in H.RUNS]
for t in [t for s in ("train", "heldout") for t in RR.T.topology_set(s)[0]]:
    if t["n"] >= 32:
        specs += [RR.spec_of(t, rm) for rm in RR.placements(t["name"]).values()]
def conv(sp):
    o = OLD.RunSpec.__new__(OLD.RunSpec); o.__dict__.update(sp.__dict__); return o
for k, p in TH.items():
    th = list(json.load(open(p)).values())
    print(k, "max |new - HEAD| = %.3g over %d specs" % (max(abs(SS.predict(th, s) - OLD.predict(th, conv(s))) for s in specs), len(specs)))
th = list(json.load(open(TH["v3.1"])).values())
s8 = [s for s in specs if s.pp == 8][0]; s8.p2p_channels = 1
s4 = [s for s in specs if s.pp == 4 and s.delay is not None][0]; s4.p2p_channels = 2
print("explicit default channels give the same value:", SS.predict(th, s8) == OLD.predict(th, conv(s8)), SS.predict(th, s4) == OLD.predict(th, conv(s4)))
