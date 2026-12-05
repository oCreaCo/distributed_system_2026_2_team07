"""Compare simulator versions with the same fitting procedure: leave-one-topology-out (LOTO) on the 120 measured runs,
plus the holdout check (agent_cc vs DT-FM scoring runs of 2026-11-15 that are not in the calibration set).

  skydiscover/.venv/bin/python sim/compare_versions.py      # -> one table row pair per variant + sim/loto_versions.json

Variants (VARIANTS: parameter counts per stage, whether dp_bw_eff is fitted, theta length = model, fit targets):
  v1      embedding parameters on the first and the last stage, dp_bw_eff fixed at 1, v2 pipeline model (10 entries)
  P only  v2 parameter counts (embedding on stage 0, classification head on the last stage), dp_bw_eff fixed at 1
  v2      P only + dp_bw_eff fitted (10 entries)
  v3      11 entries: v3 pipeline model (hop_lat) + NCCL-chain DP
  v3.1    13 entries (current sim/theta.json): cycle-mean pipeline model, sock_buf_mb 4.5 and fill_k 14 fixed;
          alpha and hop_lat unused (start value 0)
  v3.2    15 entries (sim/theta_v32.json): v3.1 + inflight_mb 4 (TCP in-flight bytes per connection) and wire_eff
          1448/1514 (netem rate counts header bytes), both fixed (round 10)
  "... phase": the same model fitted to fit.load("phase") breakdown targets (fit.phase_targets) instead of rank 0's
          logged fwd / bwd (round 6); their fit on all runs is sim/theta_v2_phase.json / theta_v3_phase.json /
          theta_v31_phase.json / theta_v32_phase.json.
Procedure per variant: stepsim.fit_two_stage on all runs from the common start (v1 theta + dp_bw_eff 0.9, or 1.0 where
fixed, + hop_lat 0.5 for v3, + [hop_lat 0, sock_buf_mb 4.5, fill_k 14] for v3.1, + [inflight_mb 4, wire_eff 1448/1514] for v3.2) gives "fit on all"; then for every
topology a refit from that point on the other topologies' runs predicts the held-out topology. MAPE over all tc runs;
ranking metrics compare placements within one (topology, PP x DP) group, skipping pairs closer than 1% in measured time.
Holdout: each variant's fit on all runs predicts the 17 holdout runs; DT-FM / agent_cc ratio per topology as in
adrs/dtfm_placement/a100_score.py (the DT-FM runs of seeds 100-102 are calibration runs and only enter the ratio).
"""
import glob
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
import fit as FIT  # noqa: E402
import stepsim as SS  # noqa: E402

V2_PARAMS = SS.RunSpec.params
NET_V2 = list(SS.NET_IDX)


def v1_params(self, s):
    """v1 parameter count of stage s (the embedding counted on the first and the last stage)."""
    return self.layers * SS.LAYER_PARAMS + (SS.EMB_PARAMS if s in (0, self.pp - 1) else 0)


# name -> (parameter counts, dp_bw_eff fitted, start values after the 10 v2 entries (selects the model: [] v2,
# [hop_lat] v3, [hop_lat, sock_buf_mb, fill_k] v3.1, + [inflight_mb, wire_eff] v3.2), breakdown targets of fit.load)
VARIANTS = {"v1": (v1_params, False, [], "rank0"),
            "P only": (V2_PARAMS, False, [], "rank0"),
            "v2": (V2_PARAMS, True, [], "rank0"),
            "v3": (V2_PARAMS, True, [0.5], "rank0"),
            "v3.1": (V2_PARAMS, True, [0.0, 4.5, 14.0], "rank0"),
            "v2 phase": (V2_PARAMS, True, [], "phase"),
            "v3 phase": (V2_PARAMS, True, [0.5], "phase"),
            "v3.1 phase": (V2_PARAMS, True, [0.0, 4.5, 14.0], "phase"),
            "v3.2": (V2_PARAMS, True, [0.0, 4.5, 14.0, 4.0, 1448 / 1514], "rank0"),
            "v3.2 phase": (V2_PARAMS, True, [0.0, 4.5, 14.0, 4.0, 1448 / 1514], "phase")}


def fit(runs, theta0, dp_eff_free):
    """fit_two_stage on runs; with dp_eff_free False, dp_bw_eff stays at its start value."""
    SS.NET_IDX[:] = NET_V2 if dp_eff_free else [i for i in NET_V2 if i != 9]
    return SS.fit_two_stage([r["spec"] for r in runs], [r["measured"] for r in runs], [r["breakdown"] for r in runs],
                            [r["topology"] == "notc" for r in runs], theta0=theta0)


def holdout_runs(calib_tags):
    """(topology, {"dtfm": run, "agentcc": run}) for the 2026-11-15 scoring batches; run = config entry + measured."""
    summary = json.load(open(os.path.join(ROOT, "A100_results", "summary.json")))
    cfgs = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "adrs", "dtfm_placement", "output", "a100_N8_*.json"))):
        cfg = json.load(open(path))
        for r in cfg["runs"]:
            cfgs.setdefault(r["tag"], dict(r, args=cfg["common_args"] + r.get("args", [])))
    out = []
    for tag in sorted(cfgs):
        if not tag.endswith("_agentcc"):
            continue
        topo = tag[len("adrs_"):-len("_agentcc")]
        pair = {}
        for k, t in (("dtfm", f"adrs_{topo}_dtfm"), ("agentcc", tag)):
            if t in summary and t in cfgs:
                pair[k] = {"spec": SS.spec_from_summary(cfgs[t], {}), "measured": summary[t]["iter_s"],
                           "holdout": t not in calib_tags}
        if len(pair) == 2:
            out.append((topo, pair))
    return out


def holdout_metrics(pairs, theta):
    hold = [r for _, p in pairs for r in p.values() if r["holdout"]]
    mape = 100 * float(np.mean([abs(SS.predict(theta, r["spec"]) / r["measured"] - 1) for r in hold]))
    meas = [p["dtfm"]["measured"] / p["agentcc"]["measured"] for _, p in pairs]
    pred = [SS.predict(theta, p["dtfm"]["spec"]) / SS.predict(theta, p["agentcc"]["spec"]) for _, p in pairs]
    gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))  # noqa: E731
    return dict(n_runs=len(hold), mape=mape, ratio_abs_err=100 * float(np.mean([abs(p / m - 1) for p, m in zip(pred, meas)])),
                sign=f"{sum((p > 1) == (m > 1) for p, m in zip(pred, meas))}/{len(meas)}", geomean_pred=gm(pred),
                geomean_meas=gm(meas), ratios={t: [round(m, 3), round(p, 3)] for (t, _), m, p in zip(pairs, meas, pred)})


def main():
    runs_by_targets = {t: FIT.load(t) for t in ("rank0", "phase")}
    runs = runs_by_targets["rank0"]
    v1_theta = os.path.join(ROOT, "adrs", "dtfm_placement", "output", "sim_v1", "theta.json")
    theta0 = list(json.load(open(v1_theta)).values())[:9]
    topos = sorted({r["topology"] for r in runs} - {"notc"})
    pairs = holdout_runs({r["tag"] for r in runs})
    out = {}
    for name, (params, eff_free, extra, targets) in VARIANTS.items():
        runs = runs_by_targets[targets]
        SS.RunSpec.params = params
        th0 = theta0 + [0.9 if eff_free else 1.0] + extra
        th_all = fit(runs, th0, eff_free)
        for t in topos:
            th = fit([r for r in runs if r["topology"] != t], th_all, eff_free)
            for r in runs:
                if r["topology"] == t:
                    r["loo"] = SS.predict(th, r["spec"])
        ev = [r for r in runs if r["topology"] != "notc"]
        mape = lambda f: 100 * float(np.mean([abs(r["loo"] / r["measured"] - 1) for r in ev if f(r)]))  # noqa: E731
        groups = {}
        for r in ev:
            groups.setdefault(r.get("group", r["topology"]), []).append(r)
        agree = tot = 0
        regrets, rhos, misses = [], [], {}
        for g, rs in groups.items():
            if len(rs) < 3:
                continue
            p = np.array([r["loo"] for r in rs]); m = np.array([r["measured"] for r in rs])
            rhos.append(spearmanr(p, m).statistic)
            regrets.append(m[int(np.argmin(p))] / m.min() - 1)
            if regrets[-1] > 0.02:
                misses[g] = round(100 * regrets[-1], 1)
            for i, j in itertools.combinations(range(len(rs)), 2):
                if abs(m[i] - m[j]) / min(m[i], m[j]) < 0.01:
                    continue
                tot += 1
                agree += (p[i] < p[j]) == (m[i] < m[j])
        o = dict(mape_all=mape(lambda r: True), mape_1103=mape(lambda r: "group" not in r),
                 mape_1115=mape(lambda r: "group" in r), mape_pp8=mape(lambda r: r["spec"].pp == 8),
                 mape_pp4=mape(lambda r: r["spec"].pp == 4), mape_pp2=mape(lambda r: r["spec"].pp == 2),
                 pairs=f"{agree}/{tot}", spearman=float(np.mean(rhos)), top1_regret_mean=100 * float(np.mean(regrets)),
                 top1_regret_max=100 * float(np.max(regrets)), top1_misses_over_2pct=misses,
                 theta_fit_all=dict(zip(SS.PARAM_NAMES, th_all)), holdout=holdout_metrics(pairs, th_all))
        out[name] = o
        print(f"{name:10s} LOTO MAPE all {o['mape_all']:.1f}% (11-03 {o['mape_1103']:.1f}%, 11-15 {o['mape_1115']:.1f}%, "
              f"PP8 {o['mape_pp8']:.1f}%, PP4 {o['mape_pp4']:.1f}%, PP2 {o['mape_pp2']:.1f}%) | pairs {o['pairs']} | Spearman {o['spearman']:.3f} | top-1 regret mean "
              f"{o['top1_regret_mean']:.2f}% max {o['top1_regret_max']:.2f}% {misses}")
        h = o["holdout"]
        print(f"{'':10s} holdout ({h['n_runs']} runs): MAPE {h['mape']:.1f}% | DT-FM/agent_cc ratio |err| {h['ratio_abs_err']:.1f}% | "
              f"sign {h['sign']} | geomean ratio {h['geomean_pred']:.3f} (measured {h['geomean_meas']:.3f})")
    SS.RunSpec.params = V2_PARAMS
    SS.NET_IDX[:] = NET_V2
    json.dump(out, open(os.path.join(ROOT, "sim", "loto_versions.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
