"""Scratch: run programs against a (perturbed) simulator on dev seeds and compare.

  python compare.py <tag> <ns comma> <seed_lo> <seed_hi> <draws comma> [programs comma] [workers] [version]

draw -1 = the unperturbed simulator; draw k >= 0 = C.perturbed_sim(k) (every constant x U[0.6, 1.6]).
programs: fit (opt_v31_fit), orig (opt_v31 as is), oracle (opt_v31 with the true perturbed constants), or a path.
version: v31 (default) or v32 (perturbations applied to the v3.2 constants; oracle then still has v3.1 structure).
Results (incl. the fit program's fit log) in ../../output/opt_v31_fit/<tag>.json; prints per case and the geomean of
sim / best-of-programs per program.
"""
import json
import math
import os
import sys
from multiprocessing import Pool

import common as C

OUT = os.path.join(C.DT, "output", "opt_v31_fit")


def make_sim(draw, version):
    if draw < 0:
        return C.Sim(C.load_theta(version))
    return C.perturbed_sim(draw, version)


def job(args):
    prog, n, seed, draw, version = args
    topo = C.T.make_topology(n, seed)
    sim = make_sim(draw, version)
    if prog == "fit":
        mod = C.load_program(C.FIT_PROG)
    elif prog == "orig":
        mod = C.load_program(C.V31_PROG, hook=False)
    elif prog == "oracle":
        mod = C.oracle_v31(sim)
    else:
        mod = C.load_program(prog)
    r = C.run(mod, topo, sim)
    r.pop("rank_map")
    diag = getattr(mod, "_DIAG", [])
    if diag:
        true = sim.true_params(topo["pp"])
        r["fits"] = [{"calls": c, "n": m, "rms": rms, "t": t, "theta": th} for c, m, th, rms, t in diag]
        r["true"] = true
    return (prog, n, seed, draw), r


def main(tag, ns, lo, hi, draws, progs="fit,orig,oracle", workers=9, version="v31"):
    ns = [int(x) for x in ns.split(",")]
    draws = [int(x) for x in draws.split(",")]
    progs = progs.split(",")
    cases = [(n, s, d) for n in ns for s in range(int(lo), int(hi) + 1) for d in draws]
    jobs = [(p, n, s, d, version) for (n, s, d) in cases for p in progs]
    with Pool(int(workers)) as pool:
        res = dict(pool.map(job, jobs, chunksize=1))
    os.makedirs(OUT, exist_ok=True)
    json.dump({repr(k): v for k, v in res.items()}, open(os.path.join(OUT, f"{tag}.json"), "w"))
    logs = {p: [] for p in progs}
    for n, s, d in cases:
        vals = {p: res[(p, n, s, d)]["sim_s"] for p in progs}
        best = min(v for v in vals.values() if v)
        line = f"N{n:<3d} s{s} d{d:<2d}"
        for p in progs:
            r = res[(p, n, s, d)]
            ratio = vals[p] / best if vals[p] else 10.0
            logs[p].append(math.log(ratio))
            line += f" | {p[:6]} {ratio:.4f} {r['time_s']:4.1f}s {r['calls']:4d}c{' ERR ' + r['error'] if r['error'] else ''}"
        print(line)
    for n in ns:
        idx = [i for i, (m, _, _) in enumerate(cases) if m == n]
        print(f"N{n}: " + "  ".join(
            f"{p}: geomean {math.exp(sum(logs[p][i] for i in idx) / len(idx)):.5f} "
            f"max {math.exp(max(logs[p][i] for i in idx)):.4f}" for p in progs))
    print("all: " + "  ".join(f"{p}: {math.exp(sum(logs[p]) / len(logs[p])):.5f}" for p in progs))
    times = [r["time_s"] for r in res.values()]
    print(f"time max {max(times):.1f}s")


if __name__ == "__main__":
    main(*sys.argv[1:])
