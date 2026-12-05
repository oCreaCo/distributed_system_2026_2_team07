"""Fit the step-time simulator (sim/stepsim.py) to the measured A100 runs and report its fidelity vs the paper cost model.

  skydiscover/.venv/bin/python sim/fit.py [--init THETA.json] [--targets rank0|phase] [--out OUT.json] [--exclude REGEX]

--init gives the least-squares start point; its length selects the model (10 entries v2, 11 v3, 13 v3.1, 15 v3.2, see stepsim).
Without --init the start is a fixed 11-entry (v3) theta. The fit is start-point dependent, so the committed theta files
were fitted from the v1 theta + dp_bw_eff 0.9 (+ the model's extra entries): docs/reproduce.md section 1.
--out defaults to sim/theta.json (overwritten). The output prints the fit on all runs, then ranking metrics for that
fit, for a leave-one-topology-out refit (started from the same point) and for the paper cost model.

Data: A100_results/summary.json (from k8s/collect_results.py summarize) + k8s/calib/manifest.json (2026-11-03 runs) and
the batch configs in INLINE_CONFIGS (2026-11-15 runs). The first single-run measurements (case3_*, full_notc) are mapped
onto the T1 topology here (LEGACY).

Breakdown targets (--targets): besides the iteration time, the fit matches the model's per-GA-step forward / backward
phase and the optimizer step. "rank0" (every committed theta except *_phase.json) uses rank 0's logged fwd / bwd; rank
0's forward ends before the last stage's and its backward includes the wait for it, so that split is not the model's.
"phase" uses phase_targets() (phase times from absolute per-rank timing). The optimizer target is rank 0's in both.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "k8s"))
import stepsim as SS  # noqa: E402

LEGACY = {  # tag -> (topology, placement, rank_map); 10-iteration runs from the first reproduction
    "case3_identity_rep0": ("T1", "identity", list(range(8))),
    "case3_dplocal_rep0": ("T1", "dplocal", [0, 4, 1, 5, 2, 6, 3, 7]),
    "case3_worst_rep0": ("T1", "worst0", [4, 1, 5, 2, 0, 3, 7, 6]),
    "full_notc_rep0": ("notc", "identity", list(range(8))),
}


def load(targets="rank0"):
    """All usable measured runs (120): dicts with tag, topology, placement, spec (stepsim.RunSpec), measured (iteration
    time, s), paper_cost (None without tc or for inline configs), breakdown (fit targets, see breakdown()), and for the
    2026-11-15 runs group (topology / parallel config)."""
    summary = json.load(open(os.path.join(ROOT, "A100_results", "summary.json")))
    manifest = json.load(open(os.path.join(ROOT, "k8s", "calib", "manifest.json")))
    topologies = manifest["topologies"]
    runs = []
    for tag, r in summary.items():
        if tag in LEGACY:
            topo, placement, rm = LEGACY[tag]
            r = dict(r, topology=topo, placement=placement, rank_map=rm, args=[])
        if not r.get("ok") or r.get("iter_s") is None or r.get("kind") == "bench" or "topology" not in r:
            continue
        spec = SS.spec_from_summary(r, topologies)
        r0 = r.get("ranks", {}).get("0") or r.get("ranks", {}).get(0) or {}
        runs.append({"tag": tag, "topology": r["topology"], "placement": r.get("placement", ""),
                     "spec": spec, "measured": r["iter_s"], "paper_cost": paper_cost(r, topologies),
                     "breakdown": breakdown(tag, spec, r0, targets)})
    return runs + load_inline(summary, targets=targets)


# 2026-11-15 runs: configs with inline delay/bandwidth matrices (ADRS N=8 topologies and calib2), PP4xDP2 unless
# the run args say otherwise. topology = physical topology (held out together in leave-one-topology-out),
# group = topology + parallel config (ranking metrics compare placements within a group).
INLINE_CONFIGS = ["adrs/dtfm_placement/output/a100_N8_heldout_val.json", "adrs/dtfm_placement/output/a100_N8_rank_a.json",
                  "adrs/dtfm_placement/output/a100_N8_rank_b.json", "k8s/calib2/p8.json", "k8s/calib2/p4d2.json",
                  "k8s/calib2/p2d4.json"]


def load_inline(summary, configs=INLINE_CONFIGS, targets="rank0"):
    """Measured runs of the batch configs (first config listing a tag wins)."""
    runs, seen = [], set()
    for path in configs:
        cfg = json.load(open(os.path.join(ROOT, path)))
        for r in cfg["runs"]:
            m = summary.get(r["tag"])
            if r.get("type") == "bench" or r["tag"] in seen or not m or not m.get("ok") or m.get("iter_s") is None:
                continue
            seen.add(r["tag"])
            spec = SS.spec_from_summary(dict(r, args=cfg["common_args"] + r.get("args", [])), {})
            parts = r["tag"].split("_")
            topo = parts[1] if parts[0] in ("p8", "p4d2", "p2d4") else parts[2]          # c2s305 / s100
            r0 = m.get("ranks", {}).get("0") or {}
            runs.append({"tag": r["tag"], "topology": topo, "group": f"{topo}/pp{spec.pp}dp{spec.dp}",
                         "placement": parts[-1], "spec": spec, "measured": m["iter_s"], "paper_cost": None,
                         "breakdown": breakdown(r["tag"], spec, r0, targets)})
    return runs


def breakdown(tag, spec, r0, targets):
    """Fit targets besides the iteration time: rank 0's fwd / bwd / opt, with fwd / bwd replaced by phase_targets()
    when targets == "phase"."""
    bd = {k: r0.get(k) for k in ("fwd", "bwd", "opt")}
    if targets == "phase":
        bd.update(phase_targets(tag, spec.pp))
    elif targets != "rank0":
        raise ValueError(targets)
    return bd


LOG_LINE = re.compile(r"Rank \d+ node (forward pass|backward pass|whole iteration)(?: (\d+)/\d+)? takes ([\d.]+)s")


def phase_targets(tag, pp):
    """Mean forward / backward phase per GA step of pipeline replica 0 (ranks 0..pp-1), from the per-rank logs.
    All ranks leave the iteration-start barrier together, so cumulative logged times are absolute end times.
    fwd = last forward end over the replica's ranks - rank 0's forward start (stage 0 start -> last stage end, as the model);
    bwd = rank 0's backward end - that. Iteration 0 is skipped, as in the summary; G * (fwd + bwd) + rank 0's optimizer
    step then equals rank 0's iteration time."""
    times = {}                                    # rank -> array (iterations, GA steps, 2) of logged fwd, bwd times
    for path in glob.glob(os.path.join(ROOT, "A100_results", tag, "rank*_pod*.log")):
        rank = int(re.match(r"rank(\d+)_", os.path.basename(path))[1])
        iters, cur = [], {}
        for line in open(path, errors="ignore"):
            m = LOG_LINE.search(line)
            if not m:
                continue
            if m[1] == "whole iteration":
                iters.append([[cur[("forward pass", k)], cur[("backward pass", k)]] for k in range(len(cur) // 2)])
                cur = {}
            else:
                cur[(m[1], int(m[2]))] = float(m[3])
        times[rank] = np.array(iters[1:])
    n = min(len(times[r]) for r in range(pp))
    ends = {r: np.cumsum(times[r][:n].reshape(n, -1), axis=1).reshape(n, -1, 2) for r in range(pp)}
    fwd_end = np.max([ends[r][:, :, 0] for r in range(pp)], axis=0)
    bwd_end0 = ends[0][:, :, 1]
    start0 = np.concatenate([np.zeros((n, 1)), bwd_end0[:, :-1]], axis=1)
    return {"fwd": float(np.mean(fwd_end - start0)), "bwd": float(np.mean(bwd_end0 - fwd_end))}


def paper_cost(r, topologies):
    """Paper communication-only cost for the same placement (None when no tc)."""
    import run_scheduler as R
    if r.get("topology") in (None, "notc"):
        return None
    if r.get("delay_ms") is not None:
        d, b = r["delay_ms"], r["bandwidth_gbps"]
    elif r["topology"] == "homo":
        d = np.full((8, 8), float(r["delay"])).tolist(); b = np.full((8, 8), float(r["bw"])).tolist()
    else:
        t = topologies[r["topology"]]; d, b = t["delay_ms"], t["bandwidth_gbps"]
    R.configure(d, b, 4, 2, 0.6, 1.0)
    return R.cost_of_rank_map(r.get("rank_map") or list(range(8)))


def report(name, runs, pred_key):
    groups = defaultdict(list)
    for r in runs:
        groups[r.get("group", r["topology"])].append(r)
    print(f"\n[{name}]")
    for topo, rs in sorted(groups.items()):
        pred = [r[pred_key] for r in rs]
        if any(p is None for p in pred) or len(rs) < 2:
            continue
        m = SS.ranking_metrics(pred, [r["measured"] for r in rs])
        print(f"  {topo:14s} n={m['n']:2d}  MAPE={m['mape']:.3f}  spearman={m.get('spearman', float('nan')):.2f}  "
              f"pairwise={m['pairwise_acc'] if m['pairwise_acc'] is not None else float('nan'):.2f}  top1_regret={m['top1_regret_s']:.2f}s")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", help="regex on tags to leave out of the fit")
    ap.add_argument("--out", default=os.path.join(ROOT, "sim", "theta.json"))
    ap.add_argument("--init", help="theta json to start the least-squares fit from")
    ap.add_argument("--targets", choices=["rank0", "phase"], default="rank0", help="breakdown targets (module docstring)")
    a = ap.parse_args()
    runs = load(a.targets)
    if a.exclude:
        runs = [r for r in runs if not re.search(a.exclude, r["tag"])]
    print(f"{len(runs)} measured runs")
    specs = [r["spec"] for r in runs]; meas = [r["measured"] for r in runs]
    theta0 = list(json.load(open(a.init)).values()) if a.init else None
    is_notc = [r["topology"] == "notc" for r in runs]
    theta = SS.fit_two_stage(specs, meas, [r['breakdown'] for r in runs], is_notc, theta0=theta0)
    for r in runs:
        r["sim_all"] = SS.predict(theta, r["spec"])
    print("theta (fit on all):", {k: round(v, 4) for k, v in zip(SS.PARAM_NAMES, theta)})
    print(f"{'tag':28s} {'meas':>7s} {'sim':>7s} {'err%':>6s} {'paper':>7s}")
    for r in sorted(runs, key=lambda x: (x['topology'], x['measured'])):
        pc = r["paper_cost"]
        print(f"{r['tag']:28s} {r['measured']:7.2f} {r['sim_all']:7.2f} {100 * (r['sim_all'] - r['measured']) / r['measured']:6.1f} "
              f"{pc if pc is not None else float('nan'):7.2f}")

    # leave-one-topology-out: fit on the other topologies, predict the held-out one
    for r in runs:
        r["sim_loo"] = None
    for topo in sorted({r["topology"] for r in runs}):
        train = [r for r in runs if r["topology"] != topo]
        test = [r for r in runs if r["topology"] == topo]
        if len(train) < 8 or not test:
            continue
        th = SS.fit_two_stage([r["spec"] for r in train], [r["measured"] for r in train], [r["breakdown"] for r in train],
                              [r["topology"] == "notc" for r in train], theta0=theta0)
        for r in test:
            r["sim_loo"] = SS.predict(th, r["spec"])
    report("simulator, fit on all runs", runs, "sim_all")
    report("simulator, leave-one-topology-out", [r for r in runs if r["sim_loo"] is not None], "sim_loo")
    report("paper cost model", [r for r in runs if r["paper_cost"] is not None], "paper_cost")
    json.dump(dict(zip(SS.PARAM_NAMES, theta)), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
