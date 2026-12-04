"""Round 5 goal 1: per-phase / per-rank view of v3.1's residual cases (in-sample theta.json).
Per run: measured iter / rank-0 fwd, bwd, opt (per GA step) vs v3.1; per replica-phase the binding cycle."""
import json, os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
SS = R.SS
TH = list(json.load(open(os.path.join(R.ROOT, "sim", "theta.json"))).values())
MiB = 1 << 20; A = SS.ACT_BYTES; NF = MiB


def cycles(c, dl, bw, sh, w):
    S = len(c); out = {"comp": c.max(), "xw": (A * np.maximum(1 / bw, 2 * dl / w)).max()}
    if A > w:
        out["first"] = 2 * dl[0] + (A - w) / bw[0]; out["last"] = 2 * dl[-1] + max(0, A - w - NF) / bw[-1]
        for s in range(1, S - 1):
            v = c[s] + 2 * dl[s - 1] + max(0, A - w - NF) / bw[s - 1] + 2 * dl[s] + (A - w) / bw[s]
            if sh[s]: v += max(0, w - 2 * dl[s] * bw[s]) / bw[s]
            out[f"mid{s}"] = v
    else:
        for s in range(1, S - 1):
            out[f"k2_{s}"] = (2 * dl[s] + c[s] + max(0, 2 * A - w) / bw[s]) / 2
            out[f"k3_{s}"] = (2 * dl[s - 1] + 2 * dl[s] + c[s] + max(0, 4 * A - 2 * w - NF) / bw[s]) / 3
            if sh[s]: out[f"sh_{s}"] = (2 * dl[s] + c[s] + max(0, 3 * A - w - NF) / bw[s]) / 2
    return out


def phase_rows(sp, th):
    f_layer, b_layer, f_emb, b_emb = th[:4]; latfix = th[7]; S, M = sp.pp, sp.M
    fs = np.array([f_layer * sp.layers + (f_emb if s in (0, S - 1) else 0) for s in range(S)])
    bs = np.array([b_layer * sp.layers + (b_emb if s in (0, S - 1) else 0) for s in range(S)])
    w = (2 if S <= 4 else 1) * th[11] * MiB
    rows = []
    for d in range(sp.dp):
        pods = [sp.pod[(s, d)] for s in range(S)]
        for ph, pp, c in (("F", pods, fs), ("B", pods[::-1], bs[::-1])):
            dl = np.array([sp.delay[pp[h], pp[h + 1]] / 1e3 + latfix / 1e3 for h in range(S - 1)])
            bw = np.array([sp.bw[pp[h], pp[h + 1]] * 1e9 / 8 for h in range(S - 1)])
            sh = np.zeros(S, bool)
            for s in range(1, S - 1):
                sh[s] = sp.delay[pp[s], pp[s - 1]] == sp.delay[pp[s], pp[s + 1]] and sp.bw[pp[s], pp[s - 1]] == sp.bw[pp[s], pp[s + 1]]
            cy = cycles(c, dl, bw, sh, w); k = max(cy, key=cy.get); P = cy[k]
            fill = c.sum() + th[12] * dl.sum()
            rows.append(dict(d=d, ph=ph, P=P, bind=k, fill=fill, T=(M - 1) * P + fill, dl=(dl * 1e3).round(1).tolist(),
                             bw=(bw * 8 / 1e9).round(2).tolist(), sh=sh.astype(int).tolist(), c=round(float(c.mean()), 4)))
    return rows


if __name__ == "__main__":
    pat = sys.argv[1:] or ["p8d1_T1", "p8_c2s323", "T2_"]
    for dd in R.DATA:
        if not any(p in dd["tag"] for p in pat) or dd["spec"].delay is None: continue
        sp = dd["spec"]; bd = SS.predict_breakdown(TH, sp)
        rk = dd["ranks"]
        mf = rk.get(0, {}).get("fwd"); mb = rk.get(0, {}).get("bwd"); mo = rk.get(0, {}).get("opt")
        print(f"\n{dd['tag']}  S{sp.pp} D{sp.dp} M{sp.M} G{sp.G} L{sp.layers}  meas {dd['meas']:.2f} pred {bd['iter']:.2f} ({100*(bd['iter']/dd['meas']-1):+.1f}%)"
              f"  fwd {mf} / {bd['fwd']:.2f}  bwd {mb} / {bd['bwd']:.2f}  opt {mo} / {bd['opt']:.2f}")
        if rk:
            print("   per-rank fwd", [round(rk[r]['fwd'], 2) for r in sorted(rk)], " bwd", [round(rk[r]['bwd'], 2) for r in sorted(rk)])
        for row in phase_rows(sp, TH):
            print("   ", row)
