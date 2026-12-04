"""Round 2: per-run implied lambda (per-micro-batch multiplier on the non-bottleneck hops' latency sum) with v3 theta.
lam_i solves predict(theta with hop_lat = lam * 4 / S) = measured. Prints features to look for what lam depends on."""
import json, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
SS = H.SS
ROOT = H.ROOT
TH = list(json.load(open(os.path.join(ROOT, "sim", "theta_v3.json"))).values())


def feats(spec, th):
    out = []
    for d in range(spec.dp):
        ls, xs = [], []
        for h in range(spec.pp - 1):
            l, bw = spec.link(spec.pod[(h, d)], spec.pod[(h + 1, d)], th[7], th[8])
            ls.append(l); xs.append(SS.ACT_BYTES / bw)
        out.append((ls, xs))
    return out


def implied(r, th=TH):
    spec, m = r["spec"], r["measured"]
    S = spec.pp
    def f(lam):
        t = list(th); t[10] = lam * 4 / S
        return SS.predict(t, spec) - m
    try:
        return brentq(f, 0.0, 6.0)
    except ValueError:
        return float("nan")


if __name__ == "__main__":
    rows = []
    for r in H.RUNS:
        s = r["spec"]
        if r["topology"] == "notc" or s.pp < 4 or s.delay is None:
            continue
        lam = implied(r)
        fs = feats(s, TH)
        # slowest replica by v3 hop term
        lam_v3 = TH[10] * s.pp / 4
        best = None
        for ls, xs in fs:
            b = max(range(len(xs)), key=lambda h: xs[h] - lam_v3 * ls[h])
            rest = sum(ls) - ls[b]
            nslow = sum(1 for h, l in enumerate(ls) if h != b and l > 0.005)
            cand = (xs[b] + lam_v3 * rest, xs[b], rest, nslow, ls, b)
            best = max(best, cand) if best else cand
        p, xb, rest, nslow, ls, b = best
        rows.append(dict(tag=r["tag"], topo=r["topology"], S=s.pp, D=s.dp, lam=lam, xb=xb, rest=rest, nslow=nslow,
                         pos=b, ls=[round(1e3 * l, 1) for l in ls], meas=r["measured"]))
    rows.sort(key=lambda q: (q["S"], q["topo"], q["tag"]))
    for q in rows:
        print(f"{q['tag']:28s} S{q['S']} D{q['D']} lam {q['lam']:5.2f}  xb {q['xb']:.3f} rest {q['rest']:.3f} nslow {q['nslow']} "
              f"b@{q['pos']} lat_ms {q['ls']}")
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_implied.json"), "w"), indent=0)
    for S in (4, 8):
        v = [q for q in rows if q["S"] == S and q["rest"] > 0.02 and np.isfinite(q["lam"])]
        lam = np.array([q["lam"] for q in v])
        print(f"S={S}: n={len(v)} lam median {np.median(lam):.2f} IQR {np.percentile(lam, 25):.2f}-{np.percentile(lam, 75):.2f}")
        for k in ("nslow", "rest", "xb"):
            x = np.array([q[k] for q in v], float)
            print(f"   corr(lam, {k}) = {np.corrcoef(x, lam)[0, 1]:+.2f}")
