"""Round 3: does v3 (closed form) rank big-N placements like the event model? Same placement set as r2_rank.py
(N32 / N64 train + heldout, ~21 placements each). Event model = r3_iter config b4.5 + v3 DP/optimizer with its own fit."""
import os, sys, json, io, contextlib, math, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import kendalltau
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import r2_rank as RR
    import r3_iter as RI
H = RI.H; SS = H.SS; T = RR.T
NAME = sys.argv[1] if len(sys.argv) > 1 else "b4.5"
CFG = RI.CONFIGS[NAME]
with contextlib.redirect_stderr(io.StringIO()):
    TH_EV = H.fit_two_stage(RI.make(NAME), [dict(r) for r in H.RUNS], [RI.TH[k] for k in SS.PARAM_NAMES[:10]])
MB = RI.MB


def ev_time(args):
    tn, key, topo, rm = args
    spec = RR.spec_of(topo, rm)
    S = spec.pp; c = CFG["chan"](S)
    Dm = spec.delay / 1e3; Bm = spec.bw * 1e9 / 8
    kw = dict(W=int(c * CFG["sb"] * MB), SB=int(c * CFG["sb"] * MB), RB=int(c * CFG["rb"] * MB), iw=c * 10 * 1448,
              ss=True, shared=True, serial=True, u=MB // 8, eff=1.0)
    kw.update(CFG.get("kw", {}))
    cf, cb = RI.comp(spec, "f"), RI.comp(spec, "b"); Tf = Tb = 0.0
    for d in range(spec.dp):
        pods = [spec.pod[(s, d)] for s in range(S)]
        f, _ = RI.N.phase(pods, Dm, Bm, cf, M=spec.M, **kw); b, _ = RI.N.phase(pods[::-1], Dm, Bm, cb[::-1], M=spec.M, **kw)
        Tf = max(Tf, max(f)); Tb = max(Tb, max(b))
    th = TH_EV
    t_dp = max(SS._dp_v3(spec, s, th[7], th[8], th[9]) for s in range(S))
    t0 = th[6] * max(spec.params(s) for s in range(S)) / 1e9
    return tn, key, spec.G * (Tf + Tb) + max(t0, t_dp) + th[5] * min(t0, t_dp)


if __name__ == "__main__":
    t_start = time.time()
    topos = [t for s in ("train", "heldout") for t in T.topology_set(s)[0] if t["n"] >= 32]
    r2 = json.load(open(os.path.join(RI.HERE, "r2_rank.json")))
    jobs = []
    for t in topos:
        for k, rm in RR.placements(t["name"]).items():
            jobs.append((t["name"], k, t, rm))
    with Pool(3) as p:
        out = p.map(ev_time, jobs, chunksize=1)
    ev = {}
    for tn, k, v in out:
        ev.setdefault(tn, {})[k] = v
    json.dump(ev, open(os.path.join(RI.HERE, "r3_bigN.json" if NAME == "b4.5" else f"r3_bigN_{NAME}.json"), "w"), indent=1)
    gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
    taus, same, reg, sc = [], 0, [], {p: {32: [], 64: [], "v3_32": [], "v3_64": []} for p in ("agent_cc/v3", "evox/v3", "adaevolve/v3")}
    for t in topos:
        a = r2[t["name"]]["v3"]; b = ev[t["name"]]; keys = sorted(set(a) & set(b))
        tau = kendalltau([a[k] for k in keys], [b[k] for k in keys]).statistic; taus.append(tau)
        k3 = min(keys, key=a.get); ke = min(keys, key=b.get); same += k3 == ke
        reg.append(100 * (b[k3] / b[ke] - 1))
        print(f"{t['name']:10s} n={len(keys)} tau {tau:.3f} v3-best {k3:28s} event-best {ke:28s} regret {reg[-1]:5.2f}%  "
              f"ratio ev/v3 (paper_ga) {b['paper_ga']/a['paper_ga']:.3f}")
        for p in sc:
            if p in b:
                sc[p][t["n"]].append(b["paper_ga"] / b[p]); sc[p][f"v3_{t['n']}"].append(a["paper_ga"] / a[p])
    print(f"tau mean {np.mean(taus):.3f} min {np.min(taus):.3f}; top-1 same {same}/{len(topos)}; v3-top1 regret under event mean {np.mean(reg):.2f}% max {np.max(reg):.2f}%")
    for p, d in sc.items():
        print(f"{p:14s} score (paper_ga / program) N32 / N64: event {gm(d[32]):.3f} / {gm(d[64]):.3f}   v3 {gm(d['v3_32']):.3f} / {gm(d['v3_64']):.3f}")
    print(f"time {time.time() - t_start:.0f} s for {len(jobs)} placements")
