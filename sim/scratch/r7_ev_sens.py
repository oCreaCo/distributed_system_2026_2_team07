"""Round 7: compute sensitivity of the event model (r3_net, config b4.5) on the 6 PP8 same-hop-sequence phase pairs
(as r6_kappa.py) plus period level, for event-model variants passed as k=v (phase kwargs) on the command line."""
import os, sys, io, contextlib, json, ast
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r3_net as N
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
with contextlib.redirect_stdout(io.StringIO()):
    import fit as FIT
MiB = 1 << 20
TH = json.load(open(os.path.join(ROOT, "sim", "theta_v31_phase.json")))
KW = dict(W=int(4.5 * MiB), SB=int(4.5 * MiB), RB=int(4.5 * MiB), iw=10 * 1448, ss=True, shared=True, serial=True,
          u=MiB // 8, eff=1.0)


def rows(kw, cscale=1.0, phases=None):
    out = []
    for r in FIT.load("phase"):
        sp = r["spec"]
        if sp.pp != 8 or sp.delay is None:
            continue
        S, L = 8, sp.layers
        fs = [cscale * (TH["f_layer"] * L + (TH["f_emb"] if s in (0, S - 1) else 0)) for s in range(S)]
        bs = [cscale * (TH["b_layer"] * L + (TH["b_emb"] if s in (0, S - 1) else 0)) for s in range(S)]
        pods = [sp.pod[(s, 0)] for s in range(S)]
        Dm = sp.delay / 1e3; Bm = sp.bw * 1e9 / 8
        for ph, pp, c, T in (("F", pods, fs, r["breakdown"]["fwd"]), ("B", pods[::-1], bs[::-1], r["breakdown"]["bwd"])):
            dl = np.array([Dm[pp[h], pp[h + 1]] for h in range(S - 1)])
            bw = np.array([Bm[pp[h], pp[h + 1]] for h in range(S - 1)])
            sh = [bool(Dm[pp[s], pp[s - 1]] == Dm[pp[s], pp[s + 1]] and Bm[pp[s], pp[s - 1]] == Bm[pp[s], pp[s + 1]]) for s in range(1, S - 1)]
            fill = sum(c) + TH["fill_k"] * dl.sum()
            fin, last = N.phase(pp, Dm, Bm, c, M=sp.M, **kw)
            Pev = (last[-1] - last[-17]) / 16
            out.append(dict(tag=r["tag"], ph=ph, hops=tuple(np.round(dl * 1e3, 1)) + tuple(np.round(bw * 8e-9, 2)) + tuple(sh),
                            c_mid=c[3], Pm=(T - fill) / (sp.M - 1), Pev=Pev, Tev=max(fin), T=T))
    return out


def report(rs, label=""):
    by = {}
    for x in rs:
        by.setdefault(x["hops"], []).append(x)
    sm, se = [], []
    for h, xs in by.items():
        for xf in [x for x in xs if x["ph"] == "F"]:
            for xb in [x for x in xs if x["ph"] == "B"]:
                dc = xb["c_mid"] - xf["c_mid"]
                sm.append((xb["Pm"] - xf["Pm"]) / dc); se.append((xb["Pev"] - xf["Pev"]) / dc)
    e = np.array([x["Pev"] / x["Pm"] - 1 for x in rs]); eT = np.array([x["Tev"] / x["T"] - 1 for x in rs])
    print(f"{label:40s} sens meas {np.mean(sm):.2f} ev {np.mean(se):.2f} ({' '.join(f'{v:.2f}' for v in se)}) | "
          f"period MAPE {100*np.mean(abs(e)):.1f} bias {100*np.mean(e):+.1f} | phase MAPE {100*np.mean(abs(eT)):.1f} bias {100*np.mean(eT):+.1f}")


if __name__ == "__main__":
    kw = dict(KW)
    for a in sys.argv[1:]:
        k, v = a.split("=")
        kw[k] = ast.literal_eval(v)
    rs = rows(kw)
    for x in rs:
        print(f"  {x['tag']:22s} {x['ph']} meas {1e3*x['Pm']:6.1f} ev {1e3*x['Pev']:6.1f}")
    report(rs, " ".join(sys.argv[1:]) or "b4.5")
