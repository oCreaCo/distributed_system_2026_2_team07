"""Big-N ranking of a candidate pipeline model vs the event model on the 218 placements (same DP/opt term as r3_bigN:
v3's DP chain with the event fit's theta)."""
import os, sys, json, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import kendalltau
import r4_an as R
import r4_model as Mo
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import r2_rank as RR
    import r3_bigN as RB
SS = RR.SS; TH = R.TH
ev = json.load(open(os.path.join(R.HERE, "r3_bigN.json")))
r2 = json.load(open(os.path.join(R.HERE, "r2_rank.json")))
topos = [t for s in ("train", "heldout") for t in RR.T.topology_set(s)[0] if t["n"] >= 32]


def dpopt(spec, th):
    S = spec.pp
    t_dp = max(SS._dp_v3(spec, s, th[7], th[8], th[9]) for s in range(S))
    t0 = th[6] * max(spec.params(s) for s in range(S)) / 1e9
    return max(t0, t_dp) + th[5] * min(t0, t_dp)


def cand_iter(spec, **kw):
    L = spec.layers; S = spec.pp
    cf = [TH["f_layer"] * L] * S; cf[0] += TH["f_emb"]; cf[-1] += TH["f_emb"]
    cb = [TH["b_layer"] * L] * S; cb[0] += TH["b_emb"]; cb[-1] += TH["b_emb"]
    Dm = spec.delay / 1e3; Bm = spec.bw * 1e9 / 8
    Tf = max(Mo.phase_time(*Mo.replica_inputs(spec, d, Dm, Bm, "F", cf, cb), spec.M, **kw) for d in range(spec.dp))
    Tb = max(Mo.phase_time(*Mo.replica_inputs(spec, d, Dm, Bm, "B", cf, cb), spec.M, **kw) for d in range(spec.dp))
    return spec.G * (Tf + Tb) + dpopt(spec, RB.TH_EV)


def compare(pred_fn, label):
    taus, same, reg, mape = [], 0, [], []
    for t in topos:
        b = ev[t["name"]]; P = RR.placements(t["name"]); keys = sorted(set(P) & set(b))
        p = {k: pred_fn(RR.spec_of(t, P[k])) for k in keys}
        taus.append(kendalltau([p[k] for k in keys], [b[k] for k in keys]).statistic)
        kp = min(keys, key=p.get); ke = min(keys, key=b.get); same += kp == ke
        reg.append(100 * (b[kp] / b[ke] - 1)); mape += [abs(p[k] / b[k] - 1) for k in keys]
    print(f"{label:34s} vs event: tau mean {np.mean(taus):.3f} min {np.min(taus):.3f} top-1 {same}/12 regret mean {np.mean(reg):.2f} max {np.max(reg):.2f}  MAPE {100*np.mean(mape):.1f}")


if __name__ == "__main__":
    TH3 = list(TH.values())
    compare(lambda sp: SS.predict(TH3, sp), "v3 (theta.json)")
    compare(lambda sp: cand_iter(sp), "local model (b 4.5, k_f 13)")
    compare(lambda sp: cand_iter(sp, sh_on=False), "local, no shared-queue term")
    compare(lambda sp: cand_iter(sp, k_f=0), "local, fill = sum c")
