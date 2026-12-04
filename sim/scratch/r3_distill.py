"""Can v3's closed form approximate the event model at N32 / N64? Refit v3's pipeline-network parameters
(hop_lat, tcp_window_mb, alpha) to event-model iteration times of the 218 big-N placements (r3_bigN.json), leave one
topology out, and compare Kendall tau (vs event) before / after. Also a variant with lam scaled by 2/c(S) and a free
exponent on S."""
import json, os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import kendalltau
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import r2_rank as RR
SS = RR.SS; T = RR.T
HERE = os.path.dirname(os.path.abspath(__file__))
ev = json.load(open(os.path.join(HERE, "r3_bigN.json")))
TH = list(json.load(open(os.path.join(RR.H.ROOT, "sim", "theta_v3.json"))).values())
topos = [t for s in ("train", "heldout") for t in T.topology_set(s)[0] if t["n"] >= 32]
data = []
for t in topos:
    P = RR.placements(t["name"])
    for k, rm in P.items():
        if k in ev[t["name"]]:
            data.append((t["name"], RR.spec_of(t, rm), ev[t["name"]][k]))
IDX = [10, 8, 4]   # hop_lat, tcp_window_mb, alpha
def pred(x, spec):
    th = list(TH)
    for i, v in zip(IDX, x): th[i] = v
    return SS.predict(th, spec)
def fit(rows):
    r = lambda x: [np.log(pred(x, s) / y) for _, s, y in rows]
    return least_squares(r, [TH[i] for i in IDX], bounds=([0, 0.5, 0], [3, 100, 1])).x
taus0, taus1, regs0, regs1 = [], [], [], []
xs = []
for t in topos:
    tr = [d for d in data if d[0] != t["name"]]; te = [d for d in data if d[0] == t["name"]]
    x = fit(tr); xs.append(x)
    y = [d[2] for d in te]; p0 = [SS.predict(TH, d[1]) for d in te]; p1 = [pred(x, d[1]) for d in te]
    taus0.append(kendalltau(p0, y).statistic); taus1.append(kendalltau(p1, y).statistic)
    regs0.append(100 * (y[int(np.argmin(p0))] / min(y) - 1)); regs1.append(100 * (y[int(np.argmin(p1))] / min(y) - 1))
print("v3 theta:           tau vs event mean %.3f min %.3f, regret mean %.2f max %.2f" % (np.mean(taus0), np.min(taus0), np.mean(regs0), np.max(regs0)))
print("v3 refit to event:  tau vs event mean %.3f min %.3f, regret mean %.2f max %.2f (LOTO over 12 topologies)" % (np.mean(taus1), np.min(taus1), np.mean(regs1), np.max(regs1)))
print("refit params (hop_lat, W, alpha) mean", np.round(np.mean(xs, axis=0), 3), "v3", [round(TH[i], 3) for i in IDX])
x = fit(data)
e = [pred(x, s) / y - 1 for _, s, y in data]
print("refit on all: MAPE vs event %.1f%% (v3 theta %.1f%%)" % (100 * np.mean(np.abs(e)), 100 * np.mean([abs(SS.predict(TH, s) / y - 1) for _, s, y in data])))
