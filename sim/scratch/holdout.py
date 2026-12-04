"""Scratch: final check on the untouched holdout (11-15 agent_cc vs DT-FM scoring runs; not in the calibration set).
Models fitted on all 120 calibration runs (same fit_two_stage start as compare_versions). Not used for tuning."""
import glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import cands2 as C2, harness as H
SS = H.SS
summary = json.load(open(os.path.join(H.ROOT, "A100_results", "summary.json")))
calib_tags = {r["tag"] for r in H.RUNS}
runs = {}
for path in sorted(glob.glob(os.path.join(H.ROOT, "adrs", "dtfm_placement", "output", "a100_N8_*.json"))):
    cfg = json.load(open(path))
    for r in cfg["runs"]:
        runs.setdefault(r["tag"], dict(r, args=cfg["common_args"] + r.get("args", [])))
models = [("v2", H.V2)] + [(c["name"], c) for c in [eval(a) for a in sys.argv[1:]]]
fits = {n: H.fit_two_stage(c, H.RUNS, H.V1 + [0.9] + [e[1] for e in c.get("extra", [])]) for n, c in models}
rows = []
for tag in sorted(runs):
    if not tag.endswith("_agentcc"): continue
    topo = tag[len("adrs_"):-len("_agentcc")]; dt = f"adrs_{topo}_dtfm"
    if tag not in summary or dt not in summary: continue
    row = {"topo": topo}
    for name, t in (("dtfm", dt), ("pol", tag)):
        spec = SS.spec_from_summary(runs[t], {})
        row[name] = {"meas": summary[t]["iter_s"], "holdout": t not in calib_tags,
                     **{n: c["pb"](fits[n], spec)["iter"] for n, c in models}}
    rows.append(row)
hold = [(r[k], r["topo"], k) for r in rows for k in ("dtfm", "pol") if r[k]["holdout"]]
print(f"{len(hold)} holdout runs, {len(rows)} topologies")
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))  # noqa
for n, _ in models:
    mape = 100 * np.mean([abs(d[n] / d["meas"] - 1) for d, _, _ in hold])
    rm = [r["dtfm"]["meas"] / r["pol"]["meas"] for r in rows]
    rp = [r["dtfm"][n] / r["pol"][n] for r in rows]
    rerr = 100 * np.mean([abs(p / m - 1) for p, m in zip(rp, rm)])
    sign = sum((p > 1) == (m > 1) for p, m in zip(rp, rm))
    print(f"{n:22s} holdout MAPE {mape:5.1f}%  ratio |err| {rerr:4.1f}%  sign {sign}/{len(rows)}  geomean ratio {gm(rp):.3f} (meas {gm(rm):.3f})")
    print("    per topo (meas ratio / pred ratio): " + " ".join(f"{r['topo'][3:]}:{m:.3f}/{p:.3f}" for r, m, p in zip(rows, rm, rp)))
