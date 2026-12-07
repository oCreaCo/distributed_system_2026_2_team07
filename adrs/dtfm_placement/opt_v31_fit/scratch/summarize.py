"""Scratch: summarize a compare.py result by perturbation group (unperturbed / mild draws 0-99 / harsh draws >= 100).

  python summarize.py <tag> [programs comma]
"""
import json
import math
import os
import sys
from collections import defaultdict

import common as C


def main(tag, progs="fit,orig,oracle"):
    progs = progs.split(",")
    res = {eval(k): v for k, v in json.load(open(os.path.join(C.DT, "output", "opt_v31_fit", f"{tag}.json"))).items()}
    cases = sorted({k[1:] for k in res})
    groups = defaultdict(lambda: defaultdict(list))
    for n, s, d in cases:
        vals = {p: res[(p, n, s, d)]["sim_s"] for p in progs if (p, n, s, d) in res}
        best = min(v for v in vals.values() if v)
        g = "unperturbed" if d < 0 else "mild" if d < 100 else "harsh"
        for p, v in vals.items():
            groups[(g, n)][p].append(math.log(v / best) if v else math.log(10))
    for (g, n), d in sorted(groups.items()):
        print(f"{g:11s} N{n:<3d} ({len(d[progs[0]])} cases): " + "  ".join(
            f"{p} {math.exp(sum(l) / len(l)):.5f} (max {math.exp(max(l)):.4f})" for p, l in d.items()))
    times = defaultdict(list)
    for (p, n, s, d), r in res.items():
        times[(p, n)].append(r["time_s"])
    print("time mean / max: " + "  ".join(f"{p} N{n} {sum(t) / len(t):.1f}/{max(t):.1f}" for (p, n), t in sorted(times.items())))


if __name__ == "__main__":
    main(*sys.argv[1:])
