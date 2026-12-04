"""Scratch: discrete-event models of one GPipe forward phase with per-message protocols; compare the steady
per-micro-batch period with measured forward per-slot (last stage, slowest replica)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phasefit2 as PF   # loads data (PH=f)

def des(l, x, c, M=64, proto="P1", buf=0.0):
    """l, x: per-hop arrays (S-1); c: per-stage compute (S). Returns completion time of last stage's last recv."""
    S = len(c)
    endR = np.zeros((S, M)); endS = np.zeros((S, M)); postR = np.zeros((S, M))
    lastop = np.zeros(S)        # end of previous NCCL op on the stage (serialized protocols)
    compend = np.zeros(S)
    for i in range(M):
        for s in range(S):
            # receive side posting
            if s > 0:
                if proto in ("P1", "P1b"):
                    postR[s, i] = lastop[s]
                else:  # P3: independent recv stream
                    postR[s, i] = endR[s, i - 1] if i else 0.0
        for s in range(S):
            if s == 0:
                cstart = compend[0]
                compend[0] = cstart + c[0]
            else:
                # transfer on hop s-1 for micro-batch i
                if s - 1 == 0:
                    readyS = max(compend[0], endS[0, i - 1] if i else 0.0)
                else:
                    readyS = max(endR[s - 1, i] + c[s - 1], endS[s - 1, i - 1] if i else 0.0)
                    if proto in ("P1", "P1b"):
                        readyS = max(readyS, endR[s - 1, i])
                cts = postR[s, i] + l[s - 1] if proto != "P1b" else postR[s, i] - buf
                start = max(readyS, cts)
                endS[s - 1, i] = start + x[s - 1]
                endR[s, i] = start + l[s - 1] + x[s - 1]
                if proto in ("P1", "P1b"):
                    lastop[s - 1] = endS[s - 1, i]
                    lastop[s] = endR[s, i]
                if s == 1:
                    lastop[0] = endS[0, i]
        # fix ordering for P1: stage s's lastop after recv i then send i is handled sequentially above
    return endR[S - 1, M - 1] + c[S - 1]

for proto in ("P1", "P3"):
    errs = []
    for d in PF.data:
        best = 0
        for f, b, h in d["reps"]:
            l = h[:, 0]; x = PF.ACT / h[:, 1]
            S = d["S"]; c = np.full(S, PF.TH["f_layer"] * (24 // S)); c[0] += PF.TH["f_emb"]; c[-1] += PF.TH["f_emb"]
            T = des(l, x, c, proto=proto)
            best = max(best, T / (64 + S - 1))
        errs.append((d["tag"], d["m"], best))
    e = np.array([p / m - 1 for _, m, p in errs])
    print(proto, "MAPE %.1f%%" % (100 * np.abs(e).mean()), " PP8 %.1f%%" % (100 * np.abs(e[[d['S'] == 8 for d in PF.data]]).mean()))
    if os.environ.get("V"):
        for t, m, p in errs:
            print(f"   {t:28s} meas {m:.3f} des {p:.3f} {100*(p/m-1):+.0f}%")
