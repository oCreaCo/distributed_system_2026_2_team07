"""Scratch: same LOTO, but phase residuals use pipeline-wide phase times (max over ranks of fwd / bwd) instead of rank 0."""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import cands2 as C2, harness as H
summ = json.load(open(os.path.join(H.ROOT, "A100_results", "summary.json")))
mode = sys.argv[1]
for r in H.RUNS:
    rk = summ.get(r["tag"], {}).get("ranks", {})
    if not rk: continue
    if mode == "max":
        r["breakdown"] = dict(r["breakdown"], fwd=max(v["fwd"] for v in rk.values()), bwd=max(v["bwd"] for v in rk.values()))
    elif mode == "none":
        r["breakdown"] = {}
    elif mode == "opt":
        r["breakdown"] = {"opt": r["breakdown"].get("opt")}
H.loto(H.V2)
C2.run(C2.make("x_rest"))
