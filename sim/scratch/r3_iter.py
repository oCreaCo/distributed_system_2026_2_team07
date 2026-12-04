"""Round 3: iteration-level candidate built on the event model (r3_net) for the pipeline phases.

  T_iter = G * (T_fwd + T_bwd) + T_opt
  T_fwd / T_bwd = event-simulated phase time (all replicas; tidy_profiling syncs the GPU at the end of each phase and the
                  gloo barrier separates phases), T_opt = v3's DP chain + optimizer overlap (theta: beta, W, dp_eff, opt).
Pipeline phase times depend only on the network, the compute parameters (theta.json, fitted on no-tc runs only, identical
in every LOTO fold) and the fixed event-model constants, so they are cached per run.

  python r3_iter.py cache <name> [k=v ...]     # simulate all runs (3 processes) -> r3_iter_<name>.json
  python r3_iter.py loto <name>                # LOTO + strict checks with the cached pipeline times
"""
import json, os, sys, io, contextlib, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import harness as H
import r3_net as N
SS = H.SS
HERE = os.path.dirname(os.path.abspath(__file__))
TH = json.load(open(os.path.join(H.ROOT, "sim", "theta_v3.json")))
MB = 1 << 20

CONFIGS = {
    # NCCL 2.20.5 p2p channels per net peer: 2, halved while 2 * nRanks > 4 * p2pnChannels (assumed 2) -> 1 for PP8
    "chan": dict(sb=4, rb=4, chan=lambda S: 2 if S <= 4 else 1),
    "chan2": dict(sb=4, rb=4, chan=lambda S: 2),          # ablation: 2 channels everywhere
    "chan_rb5": dict(sb=4, rb=5, chan=lambda S: 2 if S <= 4 else 1),
    "chan_rb3": dict(sb=4, rb=3, chan=lambda S: 2 if S <= 4 else 1),
    "chan_sb5": dict(sb=5, rb=4, chan=lambda S: 2 if S <= 4 else 1),
    "chan_sb3": dict(sb=3, rb=4, chan=lambda S: 2 if S <= 4 else 1),
}
for _b in (3.5, 4.5, 5, 6, 8):
    CONFIGS[f"b{_b}"] = dict(sb=_b, rb=_b, chan=lambda S: 2 if S <= 4 else 1)
    CONFIGS[f"b{_b}_c2"] = dict(sb=_b, rb=_b, chan=lambda S: 2)
CONFIGS["b4"] = CONFIGS["chan"]
# ablations of b4.5 (one mechanism removed at a time)
_C = lambda S: 2 if S <= 4 else 1
CONFIGS["abl_noss"] = dict(sb=4.5, rb=4.5, chan=_C, kw=dict(ss=False))          # no slow start / idle restart
CONFIGS["abl_noshare"] = dict(sb=4.5, rb=4.5, chan=_C, kw=dict(shared=False))    # one netem queue per destination
CONFIGS["abl_noserial"] = dict(sb=4.5, rb=4.5, chan=_C, kw=dict(serial=False))   # NCCL kernels not serialized
CONFIGS["abl_rbinf"] = dict(sb=4.5, rb=4.5, chan=_C, kw=dict(RB=None))           # unbounded receive buffer


def comp(spec, kind):
    S, L = spec.pp, spec.layers
    a, e = (TH["f_layer"], TH["f_emb"]) if kind == "f" else (TH["b_layer"], TH["b_emb"])
    c = [a * L] * S
    c[0] += e
    c[-1] += e
    return c


def sim_run(args):
    tag, cfgname, u = args
    cfg = CONFIGS[cfgname]
    r = [q for q in H.RUNS if q["tag"] == tag][0]
    sp = r["spec"]
    S = sp.pp
    n = len(sp.pod)
    if sp.delay is None:
        Dm = np.zeros((n, n)); Bm = np.full((n, n), 10e9 / 8)
    else:
        Dm = sp.delay / 1e3; Bm = sp.bw * 1e9 / 8
    c = cfg["chan"](S)
    kw = dict(W=int(c * cfg["sb"] * MB), SB=int(c * cfg["sb"] * MB), RB=int(c * cfg["rb"] * MB), iw=c * 10 * 1448,
              ss=True, shared=True, serial=True, u=u, eff=1.0)
    kw.update(cfg.get("kw", {}))
    finF, finB = [], []
    cf, cb = comp(sp, "f"), comp(sp, "b")
    for d in range(sp.dp):
        pods = [sp.pod[(s, d)] for s in range(S)]
        if S == 1:
            finF.append([cf[0] * sp.M]); finB.append([cb[0] * sp.M]); continue
        f, _ = N.phase(pods, Dm, Bm, cf, M=sp.M, **kw)
        b, _ = N.phase(pods[::-1], Dm, Bm, cb[::-1], M=sp.M, **kw)
        finF.append(f); finB.append(b[::-1])      # backward: index by stage
    Tf = max(max(x) for x in finF); Tb = max(max(x) for x in finB)
    fwd0 = finF[0][0]
    bwd0 = (Tf - fwd0) + finB[0][0]
    return tag, dict(Tf=Tf, Tb=Tb, fwd0=fwd0, bwd0=bwd0, finF=finF, finB=finB)


def cache(name, u=MB // 8):
    t0 = time.time()
    with Pool(3) as p:
        out = dict(p.map(sim_run, [(r["tag"], name, u) for r in H.RUNS], chunksize=1))
    json.dump(out, open(os.path.join(HERE, f"r3_iter_{name}.json"), "w"))
    print(f"cached {len(out)} runs in {time.time() - t0:.0f} s")


def make(name):
    pipe = json.load(open(os.path.join(HERE, f"r3_iter_{name}.json")))
    by_spec = {id(r["spec"]): pipe[r["tag"]] for r in H.RUNS}

    def pb(theta, spec):
        f_layer, b_layer, f_emb, b_emb, alpha, beta, opt_pg, latfix, W, dp_eff = theta[:10]
        p = by_spec[id(spec)]
        S, G = spec.pp, spec.G
        t_dp = max(SS._dp_v3(spec, s, latfix, W, dp_eff) for s in range(S))
        t_opt0 = opt_pg * max(spec.params(s) for s in range(S)) / 1e9 * (1.0 if spec.offload else 0.3)
        t_opt = max(t_opt0, t_dp) + beta * min(t_opt0, t_dp)
        return {"iter": G * (p["Tf"] + p["Tb"]) + t_opt, "fwd": p["fwd0"], "bwd": p["bwd0"], "opt": t_opt}
    return dict(name=f"event:{name}", pb=pb, extra=[], net_idx=[5, 8, 9])


def loto(cand):
    th0 = [TH[k] for k in SS.PARAM_NAMES[:10]]
    runs = [dict(r) for r in H.RUNS]
    th_all = H.fit_two_stage(cand, runs, th0)
    for t in sorted({r["topology"] for r in runs} - {"notc"}):
        th = H.fit_two_stage(cand, [r for r in runs if r["topology"] != t], th_all)
        for r in runs:
            if r["topology"] == t:
                r["loo"] = cand["pb"](th, r["spec"])["iter"]
    m = H.metrics(runs)
    m["theta_all"] = th_all
    print(H.fmt(cand["name"], m))
    print("   beta %.3f opt %.2f W %.2f dp_eff %.3f" % (th_all[5], th_all[6], th_all[8], th_all[9]))
    # strict 1: fit without PP8 runs -> PP8 runs (the event model has no pipeline parameter: only beta/W/dp_eff move)
    tr = [r for r in H.RUNS if r["spec"].pp != 8]
    th = H.fit_two_stage(cand, [dict(r) for r in tr], th0)
    te = [r for r in H.RUNS if r["spec"].pp == 8 and r["topology"] != "notc"]
    e = [cand["pb"](th, r["spec"])["iter"] / r["measured"] - 1 for r in te]
    print("   strict PP8-excluded: MAPE %.1f bias %+.1f" % (100 * np.mean(np.abs(e)), 100 * np.mean(e)))
    # strict 2: date split
    tr = [r for r in H.RUNS if "group" not in r]
    th = H.fit_two_stage(cand, [dict(r) for r in tr], th0)
    te = [dict(r) for r in H.RUNS if "group" in r]
    for r in te:
        r["loo"] = cand["pb"](th, r["spec"])["iter"]
    md = H.metrics(te)
    print("   strict date split: MAPE %.2f PP8 %.1f pairs %s/%s rho %.3f regret %.2f/%.2f" % (
        md["mape_all"], md["mape_pp8"], md["pairs"], md["pairs_tot"], md["spearman"], md["regret_mean"], md["regret_max"]))
    return m, runs


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache(sys.argv[2])
    else:
        with contextlib.redirect_stderr(io.StringIO()):
            loto(make(sys.argv[2]))
