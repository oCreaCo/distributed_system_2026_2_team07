"""Check: stepsim v2/v3 unchanged vs HEAD; stepsim v3.1 == scratch make31; timing per call."""
import os, sys, io, contextlib, time, json, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    import r4_cand as C
    import r2_rank as RR
H = C.H; SS = H.SS
spec_ = importlib.util.spec_from_file_location("ss_head", sys.argv[1]); OLD = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(OLD)
TH3 = list(json.load(open(os.path.join(H.ROOT, "sim", "theta_v3.json"))).values())
TH2 = list(json.load(open(os.path.join(H.ROOT, "adrs", "dtfm_placement", "output", "sim_v2", "theta.json"))).values())
specs = [r["spec"] for r in H.RUNS]
topos = [t for s in ("train", "heldout") for t in RR.T.topology_set(s)[0]]
big = []
for t in topos:
    if t["n"] >= 32:
        for k, rm in RR.placements(t["name"]).items():
            big.append(RR.spec_of(t, rm))
allspecs = specs + big
def conv(sp):   # same spec object for the old module
    o = OLD.RunSpec.__new__(OLD.RunSpec); o.__dict__.update(sp.__dict__); return o
d2 = max(abs(SS.predict(TH2, s) - OLD.predict(TH2, conv(s))) for s in allspecs)
d3 = max(abs(SS.predict(TH3, s) - OLD.predict(TH3, conv(s))) for s in allspecs)
print("max |new - HEAD| v2 %.3g  v3 %.3g over %d specs" % (d2, d3, len(allspecs)))
th31 = TH3[:10] + [TH3[10], 4.5, 14.0]
c = C.make31()
th_c = TH3[:10] + [4.5, 14.0]
dmax = max(abs(SS.predict_breakdown(th31, s)["iter"] - c["pb"](th_c, s)["iter"]) / c["pb"](th_c, s)["iter"] for s in allspecs)
print("max rel |stepsim v3.1 - scratch| %.3g" % dmax)
n64 = [s for s in big if s.pp * s.dp == 64][:20]
for lab, th in (("v2", TH2), ("v3", TH3), ("v3.1", th31)):
    t0 = time.perf_counter(); k = 0
    while time.perf_counter() - t0 < 2:
        for s in n64:
            SS.predict(th, s); k += 1
    print(f"{lab}: {1e3 * (time.perf_counter() - t0) / k:.3f} ms per N64 call")
