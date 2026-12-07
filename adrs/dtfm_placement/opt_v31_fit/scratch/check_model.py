"""Scratch: (1) the program's surrogate with the simulator's true constants reproduces the simulator (v3.1 and
perturbed draws); (2) the first fit's quality and time.

  python check_model.py <n> <seed> [draw (-1 = unperturbed v3.1)]
"""
import random
import sys
import time

import common as C


class Stop(Exception):
    pass


def main(n, seed, draw=-1):
    n, seed, draw = int(n), int(seed), int(draw)
    topo = C.T.make_topology(n, seed)
    sim = C.Sim(C.load_theta()) if draw < 0 else C.perturbed_sim(draw)
    mod = C.load_program(C.FIT_PROG)
    out = {}

    def hook(L):
        rng = random.Random(0)
        true = sim.true_params(topo["pp"])
        fitted = dict(L["model"])
        L["set_model"](true)
        worst = 0.0
        pp, dp = topo["pp"], topo["dp"]
        for _ in range(100):
            perm = list(range(n))
            rng.shuffle(perm)
            grid = [perm[d * pp:(d + 1) * pp] for d in range(dp)]
            a = L["predicted"](grid)
            b = sim.predict(topo, L["to_rank_map"](grid))
            worst = max(worst, abs(a - b) / b)
        out["exact_err"] = worst
        # fit error of the true constants on the design data, and ranking quality of the fit on random swaps
        meas = L["measurements"]
        import math
        rms_true = math.sqrt(sum((math.log(L["predicted"](g)) - math.log(c)) ** 2 for g, c in meas) / len(meas))
        out["rms_true"] = rms_true
        out["fitted"] = fitted
        out["true"] = true
        raise Stop

    mod._HOOK = hook
    t0 = time.time()
    r = C.run(mod, topo, sim)
    out["time"] = time.time() - t0
    out["diag"] = mod._DIAG
    print(f"N{n} s{seed} draw {draw}: model err vs sim (true constants) {out.get('exact_err'):.2e}, "
          f"fit rms {mod._DIAG[0][3]:.4f} (true-constant rms {out['rms_true']:.4f}), first fit at "
          f"{mod._DIAG[0][4]:.1f} s, calls {mod._DIAG[0][0]}  [{r['error']}]")
    for k in out["true"]:
        print(f"   {k:11s} true {out['true'][k]:12.5g}  fitted {out['fitted'][k]:12.5g}")


if __name__ == "__main__":
    main(*sys.argv[1:])
