"""Round 2: v3 LOTO with per-fold theta (parameter stability across folds). Same procedure as compare_versions.py.
Writes sim/scratch/r2_folds.json: theta_all, per-fold theta, LOTO metrics."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness as H
SS = H.SS

V3 = dict(name="v3", pb=SS.predict_breakdown, extra=[("hop_lat", 0.5, 0, 3)])


def loto_folds(cand, start="all"):
    runs = [dict(r) for r in H.RUNS]
    th0 = H.V1 + [0.9] + [e[1] for e in cand.get("extra", [])]
    th_all = H.fit_two_stage(cand, runs, th0)
    folds = {}
    for t in sorted({r["topology"] for r in runs} - {"notc"}):
        th = H.fit_two_stage(cand, [r for r in runs if r["topology"] != t], th_all if start == "all" else th0)
        folds[t] = th
        for r in runs:
            if r["topology"] == t:
                r["loo"] = cand["pb"](th, r["spec"])["iter"]
    return H.metrics(runs), th_all, folds, runs


if __name__ == "__main__":
    m, th_all, folds, runs = loto_folds(V3)
    print(H.fmt("v3", m))
    names = SS.PARAM_NAMES
    arr = np.array(list(folds.values()))
    print(f"{'param':16s} {'all':>10s} {'min':>10s} {'max':>10s} {'spread%':>8s}  argmin/argmax fold")
    keys = list(folds)
    for i, n in enumerate(names):
        lo, hi = arr[:, i].min(), arr[:, i].max()
        sp = 100 * (hi - lo) / abs(th_all[i]) if abs(th_all[i]) > 1e-9 else float("nan")
        print(f"{n:16s} {th_all[i]:10.4g} {lo:10.4g} {hi:10.4g} {sp:8.1f}  {keys[int(arr[:, i].argmin())]}/{keys[int(arr[:, i].argmax())]}")
    json.dump({"metrics": {k: (v if isinstance(v, (dict, str)) else float(v)) for k, v in m.items()}, "theta_all": th_all, "folds": folds},
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r2_folds.json"), "w"), indent=1)
