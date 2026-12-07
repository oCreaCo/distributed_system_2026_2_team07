"""Scratch: fitted vs true constants in a compare.py result file.

  python analyze_fits.py <tag>

Per parameter: median |log(fitted / true)| of the first and the last fit over all fit-program runs, and the fraction
within 10 %; per run the fit RMS (log time) after each fit.
"""
import json
import math
import os
import statistics
import sys

import common as C


def main(tag):
    res = json.load(open(os.path.join(C.DT, "output", "opt_v31_fit", f"{tag}.json")))
    runs = [(k, v) for k, v in res.items() if k.startswith("('fit'") and v.get("fits")]
    names = list(runs[0][1]["true"])
    for which, label in ((0, "first fit"), (-1, "last fit")):
        print(f"--- {label}")
        for p in names:
            errs = []
            for _, r in runs:
                t, f = r["true"][p], r["fits"][which]["theta"][p]
                if t > 0 and f > 0:
                    errs.append(abs(math.log(f / t)))
                else:
                    errs.append(float("inf") if (t > 0) != (f > 0) else 0.0)
            within = sum(e < math.log(1.1) for e in errs) / len(errs)
            print(f"  {p:11s} median |log ratio| {statistics.median(errs):.3f}  within 10 %: {within:.2f}")
    print("--- fit rms per run (after each fit), calls at each fit")
    for k, r in runs:
        print(f"  {k:28s} " + "  ".join(f"{f['rms']:.4f}@{f['calls']}" for f in r["fits"]))


if __name__ == "__main__":
    main(*sys.argv[1:])
