"""Candidate phase-time formula vs event model (b4.5) per replica-phase on the measured runs (cached r3_iter_b4.5.json)."""
import os, sys, json, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stderr(io.StringIO()):
    import harness as H
import r4_model as Mo
import r4_an as R
TH = R.TH
ev = json.load(open(os.path.join(R.HERE, "r3_iter_b4.5.json")))
def rows():
    out = []
    for r in H.RUNS:
        sp = r["spec"]; S = sp.pp
        if S == 1 or sp.delay is None: continue
        L = sp.layers
        cf = [TH["f_layer"] * L] * S; cf[0] += TH["f_emb"]; cf[-1] += TH["f_emb"]
        cb = [TH["b_layer"] * L] * S; cb[0] += TH["b_emb"]; cb[-1] += TH["b_emb"]
        Dm = sp.delay / 1e3; Bm = sp.bw * 1e9 / 8
        e = ev[r["tag"]]
        for d in range(sp.dp):
            for ph, fin in (("F", e["finF"][d]), ("B", e["finB"][d])):
                out.append(dict(tag=r["tag"], S=S, ph=ph, inp=Mo.replica_inputs(sp, d, Dm, Bm, ph, cf, cb), M=sp.M, T=max(fin)))
    return out
if __name__ == "__main__":
    rs = rows()
    def stat(label, f):
        for S in (2, 4, 8):
            q = [r for r in rs if r["S"] == S]
            e = np.array([f(r) / r["T"] - 1 for r in q])
            print(f"{label:30s} PP{S} n {len(q):3d} MAPE {100*np.mean(abs(e)):5.1f} bias {100*np.mean(e):+5.1f} q05 {100*np.quantile(e,.05):+5.1f} q95 {100*np.quantile(e,.95):+5.1f}")
    stat("local model", lambda r: Mo.phase_time(*r["inp"], r["M"]))
