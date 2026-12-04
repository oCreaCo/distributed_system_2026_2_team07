"""Scratch DES: GPipe forward with NCCL ops serialized per GPU (R_i, S_i order) and a receive-side buffer that
accepts the first q*size bytes of a message before the receiver's kernel is running (rest needs credit: +l)."""
import os, sys, io, contextlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    import phasefit2 as PF

def des(l, x, c, q, M=64, serial=True):
    S = len(c)
    endR = np.zeros((S, M)); endS = np.zeros((S, M))
    lastop = np.zeros(S); comp = np.zeros(S)
    for i in range(M):
        comp[0] = comp[0] + c[0]
        for s in range(1, S):
            h = s - 1
            if h == 0:
                a = max(comp[0], lastop[0])
            else:
                a = max(endR[h, i] + c[h], lastop[h])
            r = lastop[s] if serial else (endR[s, i - 1] if i else 0.0)   # receiver kernel start
            t1 = a + q * x[h]                                          # buffered part
            start2 = max(t1, r + l[h])
            eS = start2 + (1 - q) * x[h]
            eR = max(eS + l[h], r)
            endS[h, i] = eS; endR[s, i] = eR
            lastop[h] = eS; lastop[s] = eR
    return endR[S - 1, M - 1] + c[S - 1]

def evaluate(q, serial=True, W=None, verbose=False):
    errs = []
    for d in PF.data:
        best = 0
        for f, b, h in d["reps"]:
            l = h[:, 0]; bw = h[:, 1]
            if W: bw = np.minimum(bw, W * 1e6 / (2 * l + 1e-9))
            x = PF.ACT / bw
            S = d["S"]; c = np.full(S, PF.TH["f_layer"] * (24 // S)); c[0] += PF.TH["f_emb"]; c[-1] += PF.TH["f_emb"]
            best = max(best, des(l, x, c, q, serial=serial) / (64 + S - 1))
        errs.append((d["tag"], d["S"], d["m"], best))
    e = np.array([p / m - 1 for _, _, m, p in errs]); S = np.array([s for _, s, _, _ in errs])
    print(f"q={q:.2f} serial={serial} W={W}: MAPE {100*np.abs(e).mean():.1f}%  PP2 {100*np.abs(e[S==2]).mean():.1f} PP4 {100*np.abs(e[S==4]).mean():.1f} PP8 {100*np.abs(e[S==8]).mean():.1f} bias {100*e.mean():+.1f}")
    if verbose:
        for t, s, m, p in errs:
            print(f"   {t:28s} meas {m:.3f} des {p:.3f} {100*(p/m-1):+.0f}%")

if __name__ == "__main__":
    for q in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        evaluate(q)
