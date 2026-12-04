"""Third calibration plan (2026-12-05, simulator v3 round 3): runs that settle the open simulator questions in the
fewest A100 runs. Writes k8s/calib3/{mech,dp}.json + predictions.json (configs only; see k8s/calib3/README.md).

  skydiscover/.venv/bin/python k8s/make_calib3_configs.py

Per run: an optional "env" dict (NCCL_* variables) and "sysctl" list, which k8s/test.py does not support yet
(k8s/calib3/test_py.patch adds both). Predictions printed for each hypothesis:
  v3      sim/stepsim.py + sim/theta_v3.json (closed form, lam = hop_lat * S / 4; sim/theta.json is v3.1 since round 4)
  event   sim/scratch/r3_iter.py event model (b4.5: 4.5 MiB socket buffers per TCP connection, p2p channels per peer
          from the NCCL 2.20.5 rule, TCP slow start / idle restart), with the run's channel count / buffers / batch
  star    v3 with the v2 star DP model (round 2 variant #28 theta), for the DP runs only
  v3.1    sim/stepsim.py + sim/theta.json (current default, closed form distilled from the event model)
  v3.1_mech  v3.1 with the run's channels per peer (RunSpec.p2p_channels) or socket buffer (sock_buf_mb 16 for the
          sysctl run, as event_mech), prediction-only overrides; the default v3.1 path derives channels from S
"""
import io
import itertools
import contextlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "sim", "scratch"))
import stepsim as SS  # noqa: E402
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import harness as H  # noqa: E402
    import r3_iter as RI  # noqa: E402
    import cands3 as C3  # noqa: E402

OUT = os.path.join(ROOT, "k8s", "calib3")
COMMON = json.load(open(os.path.join(ROOT, "k8s", "calib", "manifest.json")))["common_args"]
TOPO = json.load(open(os.path.join(ROOT, "k8s", "calib", "manifest.json")))["topologies"]
C2 = {r["tag"]: r for r in json.load(open(os.path.join(ROOT, "k8s", "calib2", "p2d4.json")))["runs"]}
TH3 = list(json.load(open(os.path.join(ROOT, "sim", "theta_v3.json"))).values())
TH31 = list(json.load(open(os.path.join(ROOT, "sim", "theta.json"))).values())
assert len(TH31) == 13, "sim/theta.json is expected to be the v3.1 theta"
MB = 1 << 20
NCCL_DEBUG = {"NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,GRAPH,P2P,NET,TUNING"}
PP8 = ["--pipeline-group-size", "8", "--data-group-size", "1", "--num-layers", "3"]
PP2 = ["--pipeline-group-size", "2", "--data-group-size", "4", "--num-layers", "12"]
T1_REV = [0, 2, 4, 6, 7, 5, 3, 1]          # p8d1_T1_rev: every hop crosses the 11 ms / 1.12 Gbit region boundary
T1_RND0 = [3, 1, 7, 5, 2, 0, 4, 6]         # T1_rnd0 (PP4 x DP2): replica 0 crosses on all 3 hops
# TCP autotuning limits (per network namespace since Linux 4.15; net.core.* are global and not needed for autotuning)
BIG_BUF = ["net.ipv4.tcp_rmem=4096 131072 33554432", "net.ipv4.tcp_wmem=4096 65536 33554432"]


def arg(args, name, default):
    idx = [i for i, a in enumerate(args) if a == name]
    return int(args[idx[-1] + 1]) if idx else default


def spec_of(run):
    a = COMMON + run.get("args", [])
    return SS.RunSpec(run["delay_ms"], run["bandwidth_gbps"], run["rank_map"], pp=arg(a, "--pipeline-group-size", 4),
                      dp=arg(a, "--data-group-size", 2), micro_batches=arg(a, "--batch-size", 64),
                      ga_steps=arg(a, "--gradient-accumulate-step", 2), layers=arg(a, "--num-layers", 6))


with contextlib.redirect_stderr(io.StringIO()):
    TH_EV = H.fit_two_stage(RI.make("b4.5"), [dict(r) for r in H.RUNS], [RI.TH[k] for k in SS.PARAM_NAMES[:10]])
STAR = C3.make("star DP (#28)", dpring="star")
TH_STAR = json.load(open(os.path.join(ROOT, "sim", "scratch", "r2_variant_thetas.json")))["star DP (#28)"]


def event_pred(spec, chan=None, buf=4.5):
    S = spec.pp
    c = chan or (2 if S <= 4 else 1)
    kw = dict(W=int(c * buf * MB), SB=int(c * buf * MB), RB=int(c * buf * MB), iw=c * 10 * 1448, ss=True, shared=True,
              serial=True, u=MB // 8, eff=1.0)
    Dm = spec.delay / 1e3; Bm = spec.bw * 1e9 / 8
    cf, cb = RI.comp(spec, "f"), RI.comp(spec, "b"); tf = tb = 0.0
    for d in range(spec.dp):
        pods = [spec.pod[(s, d)] for s in range(S)]
        f, _ = RI.N.phase(pods, Dm, Bm, cf, M=spec.M, **kw)
        b, _ = RI.N.phase(pods[::-1], Dm, Bm, cb[::-1], M=spec.M, **kw)
        tf, tb = max(tf, max(f)), max(tb, max(b))
    th = TH_EV
    t_dp = max(SS._dp_v3(spec, s, th[7], th[8], th[9]) for s in range(S))
    t0 = th[6] * max(spec.params(s) for s in range(S)) / 1e9
    return spec.G * (tf + tb) + max(t0, t_dp) + th[5] * min(t0, t_dp)


def t1(tag, rm, args, env=None, sysctl=None):
    r = {"tag": tag, "rank_map": rm, "delay_ms": TOPO["T1"]["delay_ms"], "bandwidth_gbps": TOPO["T1"]["bandwidth_gbps"],
         "args": args, "env": dict(NCCL_DEBUG, **(env or {}))}
    if sysctl:
        r["sysctl"] = sysctl
    return r


def dp_pair():
    """PP2 x DP4 placements on c2s305 where the NCCL ring-chain DP model and the star model disagree most (both orders
    flip, each by >= 8 %), searched over all 8! placements."""
    base = C2["p2d4_c2s305_best"]
    cand = []
    for p in itertools.permutations(range(8)):
        if p[0] != 0:     # pod 0 hosts DT-FM rank 0 in every placement: removes the symmetric duplicates
            continue
        run = dict(base, rank_map=list(p), args=PP2)
        sp = spec_of(run)
        cand.append((SS.predict(TH3, sp), STAR["pb"](TH_STAR, sp)["iter"], list(p)))
    best = None
    for i in range(0, len(cand), 7):             # subsample pairs for speed
        a = cand[i]
        for b in cand[3::97]:
            ca, sa, _ = a; cb_, sb, _ = b
            if ca < cb_ * 0.92 and sa > sb * 1.08:
                gap = min(cb_ / ca, sa / sb)
                if best is None or gap > best[0]:
                    best = (gap, a, b)
    return base, best


def main():
    os.makedirs(OUT, exist_ok=True)
    mech = [
        t1("c3_p8_T1rev", T1_REV, PP8),                                                        # repeat of p8d1_T1_rev
        t1("c3_p8_T1rev_ch2", T1_REV, PP8, env={"NCCL_NCHANNELS_PER_NET_PEER": "2"}),
        t1("c3_p4_T1rnd0_ch1", T1_RND0, [], env={"NCCL_NCHANNELS_PER_NET_PEER": "1"}),
        t1("c3_p8_T1rev_b16", T1_REV, PP8 + ["--batch-size", "16"]),
        t1("c3_p8_T1rev_bigbuf", T1_REV, PP8, sysctl=BIG_BUF),
        t1("c3_p4_T1rnd0", T1_RND0, []),                                                       # repeat of T1_rnd0
    ]
    base, best = dp_pair()
    dp = []
    for name, rm in (("c3_p2d4_c2s305_chainA", best[1][2]), ("c3_p2d4_c2s305_chainB", best[2][2])):
        dp.append({"tag": name, "rank_map": rm, "delay_ms": base["delay_ms"], "bandwidth_gbps": base["bandwidth_gbps"],
                   "args": PP2, "env": dict(NCCL_DEBUG)})
    for tag in ("p4d2_c2s305_best", "p4d2_c2s305_bestrev"):
        r = json.load(open(os.path.join(ROOT, "k8s", "calib2", "p4d2.json")))
        r = [q for q in r["runs"] if q["tag"] == tag][0]
        dp.append(dict(r, tag="c3_" + tag, env=dict(NCCL_DEBUG)))
    preds = {}
    for batch, runs in (("mech", mech), ("dp", dp)):
        cfg = {"common_args": COMMON, "run_timeout_s": 1500, "runs": runs}
        json.dump(cfg, open(os.path.join(OUT, f"{batch}.json"), "w"), indent=1)
        for r in runs:
            sp = spec_of(r)
            ch = int(r.get("env", {}).get("NCCL_NCHANNELS_PER_NET_PEER", 0)) or None
            buf = 16 if r.get("sysctl") else 4.5
            p = {"v3": SS.predict(TH3, sp), "event": event_pred(sp), "star": STAR["pb"](TH_STAR, sp)["iter"],
                 "v3.1": SS.predict(TH31, sp)}
            if ch or r.get("sysctl"):
                p["event_mech"] = event_pred(sp, chan=ch, buf=buf)     # event model with the run's channels / buffers
                sp.p2p_channels = ch                                   # v3.1 with the same overrides
                th = list(TH31); th[11] = buf
                p["v3.1_mech"] = SS.predict(th, sp)
            preds[r["tag"]] = {k: round(v, 1) for k, v in p.items()}
            print(f"{batch:4s} {r['tag']:26s} " + "  ".join(f"{k} {v:6.1f}" for k, v in preds[r["tag"]].items()))
    json.dump(preds, open(os.path.join(OUT, "predictions.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
