"""Round 3: the single final holdout check of the event model (b4.5, chosen without PP8 data) vs v3.
17 holdout runs (11-15 agent_cc vs DT-FM scoring runs, not in the calibration set). Not used for any choice."""
import glob, json, math, os, sys, io, contextlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import harness as H, r3_iter as RI
SS = H.SS
NAME = sys.argv[1] if len(sys.argv) > 1 else "b4.5"
summary = json.load(open(os.path.join(H.ROOT, "A100_results", "summary.json")))
calib = {r["tag"] for r in H.RUNS}
runs = {}
for path in sorted(glob.glob(os.path.join(H.ROOT, "adrs", "dtfm_placement", "output", "a100_N8_*.json"))):
    cfg = json.load(open(path))
    for r in cfg["runs"]:
        runs.setdefault(r["tag"], dict(r, args=cfg["common_args"] + r.get("args", [])))
v3 = dict(name="v3", pb=SS.predict_breakdown, extra=[("hop_lat", 0.5, 0, 3)])
with contextlib.redirect_stderr(io.StringIO()):
    th_v3 = H.fit_two_stage(v3, H.RUNS, H.V1 + [0.9, 0.5])
    ev = RI.make(NAME)
    th_ev = H.fit_two_stage(ev, [dict(r) for r in H.RUNS], [RI.TH[k] for k in SS.PARAM_NAMES[:10]])
cfg = RI.CONFIGS[NAME]
def ev_pred(spec):
    # simulate this spec directly (same code path as r3_iter.sim_run)
    S = spec.pp; n = len(spec.pod)
    Dm = spec.delay / 1e3; Bm = spec.bw * 1e9 / 8; c = cfg["chan"](S); MB = RI.MB
    kw = dict(W=int(c * cfg["sb"] * MB), SB=int(c * cfg["sb"] * MB), RB=int(c * cfg["rb"] * MB), iw=c * 10 * 1448,
              ss=True, shared=True, serial=True, u=MB // 8, eff=1.0)
    cf, cb = RI.comp(spec, "f"), RI.comp(spec, "b"); Tf = Tb = 0.0
    for d in range(spec.dp):
        pods = [spec.pod[(s, d)] for s in range(S)]
        f, _ = RI.N.phase(pods, Dm, Bm, cf, M=spec.M, **kw); b, _ = RI.N.phase(pods[::-1], Dm, Bm, cb[::-1], M=spec.M, **kw)
        Tf = max(Tf, max(f)); Tb = max(Tb, max(b))
    th = th_ev
    t_dp = max(SS._dp_v3(spec, s, th[7], th[8], th[9]) for s in range(S))
    t0 = th[6] * max(spec.params(s) for s in range(S)) / 1e9
    return spec.G * (Tf + Tb) + max(t0, t_dp) + th[5] * min(t0, t_dp)
rows = []
for tag in sorted(runs):
    if not tag.endswith("_agentcc"): continue
    topo = tag[len("adrs_"):-len("_agentcc")]; dt = f"adrs_{topo}_dtfm"
    if tag not in summary or dt not in summary: continue
    row = {"topo": topo}
    for k, t in (("dtfm", dt), ("pol", tag)):
        spec = SS.spec_from_summary(runs[t], {})
        row[k] = dict(meas=summary[t]["iter_s"], holdout=t not in calib, v3=SS.predict_breakdown(th_v3, spec)["iter"], ev=ev_pred(spec))
    rows.append(row)
hold = [r[k] for r in rows for k in ("dtfm", "pol") if r[k]["holdout"]]
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
print(f"{len(hold)} holdout runs, {len(rows)} topologies")
for n in ("v3", "ev"):
    mape = 100 * np.mean([abs(d[n] / d["meas"] - 1) for d in hold])
    rm = [r["dtfm"]["meas"] / r["pol"]["meas"] for r in rows]; rp = [r["dtfm"][n] / r["pol"][n] for r in rows]
    rerr = 100 * np.mean([abs(p / m - 1) for p, m in zip(rp, rm)]); sign = sum((p > 1) == (m > 1) for p, m in zip(rp, rm))
    print(f"{n:4s} holdout MAPE {mape:5.1f}%  ratio |err| {rerr:4.1f}%  sign {sign}/{len(rows)}  geomean ratio {gm(rp):.3f} (meas {gm(rm):.3f})")
