"""Round 6 kappa (D4 follow-up). (1) Compute sensitivity of the measured PP8 period from phase pairs with the same hop
sequence (same hops, same direction, same netem sharing; only the compute differs: forward vs backward).
(2) Measured PP8 periods vs cycle forms (no fit): v3.1 (1-token, A > w), the A <= w (2-/3-token) forms of v3.1 applied
with the same w, the same with w = 2 b (send + receive buffer), kappa 0.53. Periods: (phase - v3.1 fill) / (M - 1),
phase = fit.phase_targets, compute from sim/theta_v31_phase.json."""
import os, sys, io, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r4_v31 as V31
from r5_forms import period_kc
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
with contextlib.redirect_stdout(io.StringIO()):
    import fit as FIT
MiB = 1 << 20; A = V31.A; NF = V31.NF
TH = json.load(open(os.path.join(ROOT, "sim", "theta_v31_phase.json")))


def tokens_form(c, dl, bw, sh, w):
    """v3.1's A <= w branch regardless of A vs w."""
    S = len(c)
    P = max(c.max(), (A * np.maximum(1 / bw, 2 * dl / w)).max())
    k2, ksh, k3 = max(0.0, 2 * A - w), max(0.0, 3 * A - w - NF), max(0.0, 4 * A - 2 * w - NF)
    for s in range(1, S - 1):
        v = max((2 * dl[s] + c[s] + k2 / bw[s]) / 2, (2 * dl[s - 1] + 2 * dl[s] + c[s] + k3 / bw[s]) / 3)
        if sh[s]:
            v = max(v, (2 * dl[s] + c[s] + ksh / bw[s]) / 2)
        P = max(P, v)
    return P


rows = []
for r in FIT.load("phase"):
    sp = r["spec"]
    if sp.pp != 8 or sp.delay is None:
        continue
    S, L = 8, sp.layers
    fs = np.array([TH["f_layer"] * L + (TH["f_emb"] if s in (0, S - 1) else 0) for s in range(S)])
    bs = np.array([TH["b_layer"] * L + (TH["b_emb"] if s in (0, S - 1) else 0) for s in range(S)])
    pods = [sp.pod[(s, 0)] for s in range(S)]
    for ph, pp, c, T in (("F", pods, fs, r["breakdown"]["fwd"]), ("B", pods[::-1], bs[::-1], r["breakdown"]["bwd"])):
        dl = np.array([sp.delay[pp[h], pp[h + 1]] / 1e3 for h in range(S - 1)])
        bw = np.array([sp.bw[pp[h], pp[h + 1]] * 1e9 / 8 for h in range(S - 1)])
        sh = np.zeros(S, bool)
        for s in range(1, S - 1):
            sh[s] = sp.delay[pp[s], pp[s - 1]] == sp.delay[pp[s], pp[s + 1]] and sp.bw[pp[s], pp[s - 1]] == sp.bw[pp[s], pp[s + 1]]
        fill = c.sum() + TH["fill_k"] * dl.sum()
        w = 4.5 * MiB
        rows.append(dict(tag=r["tag"], ph=ph, hops=tuple(np.round(dl * 1e3, 1)) + tuple(np.round(bw * 8e-9, 2)), c_mid=c[3],
                         Pm=(T - fill) / (sp.M - 1), v31=V31.period(c, dl, bw, sh, w), tok45=tokens_form(c, dl, bw, sh, w),
                         tok9=tokens_form(c, dl, bw, sh, 2 * w), kc=period_kc(c, dl, bw, sh, w, 0.53)))

print("(1) same hop sequence, forward vs backward (only compute differs)")
by = {}
for x in rows:
    by.setdefault(x["hops"], []).append(x)
sens = []
for h, xs in by.items():
    f = [x for x in xs if x["ph"] == "F"]; b = [x for x in xs if x["ph"] == "B"]
    for xf in f:
        for xb in b:
            dc = xb["c_mid"] - xf["c_mid"]
            s = {k: (xb[k] - xf[k]) / dc for k in ("Pm", "v31", "tok45", "tok9", "kc")}
            sens.append(s)
            print(f"  {xf['tag']:20s} F {1e3*xf['Pm']:6.1f} | {xb['tag']:20s} B {1e3*xb['Pm']:6.1f} | dP/dc measured {s['Pm']:.2f}  "
                  f"v3.1 {s['v31']:.2f}  2/3-token w4.5 {s['tok45']:.2f}  w9 {s['tok9']:.2f}  kappa {s['kc']:.2f}")
print("  mean dP/dc:", {k: round(float(np.mean([s[k] for s in sens])), 2) for k in sens[0]})
print("(2) period error vs measured over the 20 PP8 phases: MAPE / bias %")
for k in ("v31", "tok45", "tok9", "kc"):
    e = np.array([x[k] / x["Pm"] - 1 for x in rows])
    print(f"  {k:6s} {100*np.mean(np.abs(e)):5.1f} / {100*np.mean(e):+5.1f}   worst {rows[int(np.argmax(np.abs(e)))]['tag']} "
          f"{rows[int(np.argmax(np.abs(e)))]['ph']} {100*e[int(np.argmax(np.abs(e)))]:+.1f}")
