"""Round 10: event model (r10_net) per run, replica-0 forward phase vs measured Tf (r5_phases.json, clean target).
  python r10_ev.py <name> W=<MiB/conn> SB=<MiB/conn> RB=<MiB/conn> [k=v ...]   (extra k=v go to r10_net.phase)
Per connection sizes are multiplied by the channel count c(S) (2 for S <= 4, else 1). Output r10_ev_<name>.json."""
import json, os, sys, io, contextlib
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    import r3_data as R
import r10_net as N
HERE = os.path.dirname(os.path.abspath(__file__))
PH = json.load(open(os.path.join(HERE, "r5_phases.json")))
TH = json.load(open(os.path.join(R.ROOT, "sim", "theta_v31_phase.json")))
MB = 1 << 20
WIN = ["T2_dplocal", "T2_identity", "T2_rnd0", "homo_d100_b1", "homo_d50_b1", "p2d4_c2s305_best", "p2d4_c2s305_bestrev"]


def comp(sp):
    S, L = sp.pp, sp.layers
    c = [TH["f_layer"] * L] * S
    c[0] += TH["f_emb"]; c[-1] += TH["f_emb"]
    return c


def one(args):
    i, cfg = args
    dd = R.DATA[i]; sp = dd["spec"]; S = sp.pp
    c = 2 if S <= 4 else 1
    kw = dict(cfg)
    W, SB, RB = kw.pop("W"), kw.pop("SB"), kw.pop("RB")
    kw2 = dict(W=int(c * W * MB), SB=int(c * SB * MB), RB=int(c * RB * MB), iw=c * 10 * 1448, ss=True, shared=True,
               serial=True, u=MB // 8, eff=1.0)
    if "rb0" in kw:
        kw["rb0"] = int(c * kw["rb0"])
    kw2.update(kw)
    pods = [sp.pod[(s, 0)] for s in range(S)]
    f, _ = N.phase(pods, sp.delay / 1e3, sp.bw * 1e9 / 8, comp(sp), M=sp.M, **kw2)
    return dd["tag"], max(f)


def run(name, cfg):
    idx = [i for i, dd in enumerate(R.DATA) if dd["spec"].delay is not None and dd["spec"].pp > 1]
    with Pool(3) as p:
        out = dict(p.map(one, [(i, cfg) for i in idx], chunksize=1))
    json.dump(out, open(os.path.join(HERE, f"r10_ev_{name}.json"), "w"))
    return out


def report(name, out):
    e = {t: out[t] / float(np.mean(PH[t]["Tf"])) - 1 for t in out}
    S = {dd["tag"]: dd["spec"].pp for dd in R.DATA}
    g = lambda f: (100 * np.mean([abs(v) for t, v in e.items() if f(t)]), 100 * np.mean([v for t, v in e.items() if f(t)]))
    parts = [f"all {g(lambda t: True)[0]:.1f}/{g(lambda t: True)[1]:+.1f}"]
    for pp in (2, 4, 8):
        parts.append(f"PP{pp} {g(lambda t: S[t] == pp)[0]:.1f}/{g(lambda t: S[t] == pp)[1]:+.1f}")
    parts.append(f"win-bound {g(lambda t: t in WIN)[0]:.1f}/{g(lambda t: t in WIN)[1]:+.1f}")
    parts.append(f"rest {g(lambda t: t not in WIN)[0]:.1f}/{g(lambda t: t not in WIN)[1]:+.1f}")
    print(f"{name:28s} Tf MAPE/bias: " + " | ".join(parts))
    print("    " + " ".join(f"{t}:{100*e[t]:+.1f}" for t in WIN))
    return e


if __name__ == "__main__":
    name = sys.argv[1]
    cfg = {}
    for a in sys.argv[2:]:
        k, v = a.split("=")
        cfg[k] = v == "True" if v in ("True", "False") else float(v)
    report(name, run(name, cfg))
