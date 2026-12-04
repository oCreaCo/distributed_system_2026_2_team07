"""Round 7: is the reduced compute sensitivity PP8-specific (protocol) or common (compute in tc runs)? v3.1 phase times
with the per-micro-batch compute scaled by lambda in the cycle terms only (fill keeps the full compute), per PP group,
against the phase targets. Also F - B residual difference per group."""
import os, sys, io, contextlib, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim"))
with contextlib.redirect_stdout(io.StringIO()):
    import fit as FIT
import stepsim as SS
TH = json.load(open(os.path.join(ROOT, "sim", "theta_v31_phase.json")))
th = [TH[k] for k in SS.PARAM_NAMES]
runs = [r for r in FIT.load("phase") if r["spec"].delay is not None and r["spec"].pp > 1]


def phases(sp, lam):
    S = sp.pp
    fs = [th[0] * sp.layers + (th[2] if s in (0, S - 1) else 0) for s in range(S)]
    bs = [th[1] * sp.layers + (th[3] if s in (0, S - 1) else 0) for s in range(S)]
    f1, b1 = SS._pipe_v31(sp, [lam * x for x in fs], [lam * x for x in bs], th[7], th[11], th[12])
    # restore the fill's compute sum to the unscaled value
    return f1 + (1 - lam) * sum(fs), b1 + (1 - lam) * sum(bs)


lams = (0.3, 0.5, 0.7, 0.85, 1.0, 1.2)
groups = {}
for r in runs:
    groups.setdefault(r["spec"].pp, []).append(r)
for pp, rs in sorted(groups.items()):
    line = []
    for lam in lams:
        e = []
        for r in rs:
            f, b = phases(r["spec"], lam)
            e += [f / r["breakdown"]["fwd"] - 1, b / r["breakdown"]["bwd"] - 1]
        e = np.array(e)
        line.append(f"lam {lam}: {100*np.mean(abs(e)):4.1f}/{100*np.mean(e):+5.1f}")
    # F vs B residual at lam = 1, and the model's own F->B compute sensitivity (numerical)
    dres = []
    for r in rs:
        f, b = phases(r["spec"], 1.0)
        dres.append((r["breakdown"]["bwd"] - b) / r["spec"].M - (r["breakdown"]["fwd"] - f) / r["spec"].M)
    print(f"PP{pp} n={len(rs)} MAPE/bias %: " + " | ".join(line) + f" | mean (B resid - F resid) per mb {1e3*np.mean(dres):+.1f} ms")
