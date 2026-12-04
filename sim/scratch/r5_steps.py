"""Round 5: phase times from the per-rank logs with absolute timing (all ranks leave the iteration-start barrier together).
Per rank r, step k (iterations >= 1 averaged): F_end_r(k), B_end_r(k) from cumulative logged times.
  Tf_k = max_{r in replica 0} F_end_r(k) - (rank 0's forward start in step k)    (forward phase, stage 0 start -> last stage end)
  Tb_k = B_end_0(k) - max_{r in replica 0} F_end_r(k)                            (backward phase incl. the barrier)
  stagger = B_end_0(G-1) - B_end_{S-1}(G-1)                                    (how much earlier the last stage finished bwd)
rank-0 iteration = sum_k (Tf_k + Tb_k) + opt_0 exactly. The summary's per-rank means instead average the last rank's
step-1 forward, which includes the wait for rank 0's backward (stagger)."""
import glob, os, re, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAT = re.compile(r"Rank (\d+) node (forward pass|backward pass|optimizer step|whole iteration)(?: (\d+)/(\d+))? takes ([\d.]+)s")


def parse(tag):
    per = {}
    for f in glob.glob(os.path.join(ROOT, "A100_results", tag, "rank*_pod*.log")):
        iters, cur = [], {}
        for line in open(f, errors="ignore"):
            m = PAT.search(line)
            if not m: continue
            r, kind, k, G, v = int(m[1]), m[2], m[3], m[4], float(m[5])
            if kind == "forward pass": cur[("f", int(k))] = v
            elif kind == "backward pass": cur[("b", int(k))] = v
            elif kind == "optimizer step": cur["opt"] = v
            else:
                cur["iter"] = v; iters.append(cur); cur = {}
        if len(iters) >= 2:
            per[r] = iters[1:]
    return per


def phases(tag, S):
    per = parse(tag)
    if not per or any(r not in per for r in range(S)): return None
    G = max(key[1] for key in per[0][0] if isinstance(key, tuple)) + 1
    n = min(len(per[r]) for r in range(S))
    out = {"Tf": np.zeros(G), "Tb": np.zeros(G), "opt0": 0.0, "stagger": 0.0, "iter0": 0.0}
    for i in range(n):
        Fe, Be = {}, {}
        for r in range(S):
            t = 0.0
            for k in range(G):
                t += per[r][i][("f", k)]; Fe[(r, k)] = t
                t += per[r][i][("b", k)]; Be[(r, k)] = t
        start0 = 0.0
        for k in range(G):
            fmax = max(Fe[(r, k)] for r in range(S))
            out["Tf"][k] += (fmax - start0) / n
            out["Tb"][k] += (Be[(0, k)] - fmax) / n
            start0 = Be[(0, k)]
        out["opt0"] += per[0][i]["opt"] / n
        out["stagger"] += (Be[(0, G - 1)] - Be[(S - 1, G - 1)]) / n
        out["iter0"] += per[0][i]["iter"] / n
    out["Tf"], out["Tb"] = out["Tf"].tolist(), out["Tb"].tolist()
    return out


if __name__ == "__main__":
    import sys, io, contextlib
    sys.path.insert(0, os.path.join(ROOT, "sim"))
    with contextlib.redirect_stdout(io.StringIO()):
        import fit as FIT
    res = {}
    for r in FIT.load():
        p = phases(r["tag"], r["spec"].pp)
        if p: res[r["tag"]] = p
    json.dump(res, open(os.path.join(ROOT, "sim", "scratch", "r5_phases.json"), "w"), indent=0)
    for t in ("p8d1_T1_identity", "p8d1_T1_rev", "p8_c2s323_worst", "T1_identity", "T2_dplocal", "notc_rep1", "p8d1_notc_identity"):
        print(t, {k: np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3) for k, v in res[t].items()})
    print(len(res), "runs")
