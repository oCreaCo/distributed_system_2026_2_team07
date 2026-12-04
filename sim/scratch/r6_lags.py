"""Round 6 (kappa, D4 follow-up): per-stage drain lags from absolute per-rank end times (r5_steps.parse).
lag_f(s) = Fend(s) - Fend(s-1)  (s = 1..S-1: last micro-batch crosses hop s-1, stage s computes it, sends it)
lag_b(s) = Bend(s) - Bend(s+1)  (s = 0..S-2, backward runs S-1 -> 0)
Means over iterations >= 1 and GA steps, replica 0."""
import os, sys, json, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r5_steps as R
ROOT = R.ROOT
sys.path.insert(0, os.path.join(ROOT, "sim"))
with contextlib.redirect_stdout(io.StringIO()):
    import fit as FIT


def ends(tag, S):
    per = R.parse(tag)
    G = max(k[1] for k in per[0][0] if isinstance(k, tuple)) + 1
    n = min(len(per[r]) for r in range(S))
    Fe = np.zeros((S, G)); Be = np.zeros((S, G))
    for i in range(n):
        for r in range(S):
            t = 0.0
            for k in range(G):
                t += per[r][i][("f", k)]; Fe[r, k] += t / n
                t += per[r][i][("b", k)]; Be[r, k] += t / n
    return Fe, Be


def lags(tag, S):
    Fe, Be = ends(tag, S)
    lf = np.diff(Fe, axis=0).mean(axis=1)               # S-1 values, s = 1..S-1
    lb = (Be[:-1] - Be[1:]).mean(axis=1)                # s = 0..S-2
    return lf, lb


if __name__ == "__main__":
    runs = FIT.load("phase")
    out = {}
    for r in runs:
        S = r["spec"].pp
        if S < 2: continue
        lf, lb = lags(r["tag"], S)
        out[r["tag"]] = dict(S=S, lf=lf.tolist(), lb=lb.tolist())
        if r["topology"] == "notc" or r["tag"].startswith("p8") or "homo" in r["tag"] or r["tag"].startswith("T4"):
            print(f"{r['tag']:28s} S{S} lag_f ms", np.round(1e3 * lf).astype(int).tolist(), " lag_b ms", np.round(1e3 * lb).astype(int).tolist())
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r6_lags.json"), "w"), indent=0)
