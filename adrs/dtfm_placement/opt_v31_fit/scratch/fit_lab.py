"""Scratch: run the program's own fit() on its design data with other budgets / starts.

  python fit_lab.py <n> <seed> <draw> <cpu_s> <random_starts> <lm_starts>
"""
import sys
import time

import common as C


class Stop(Exception):
    pass


def main(n, seed, draw, cpu, rs, lms):
    n, seed, draw = int(n), int(seed), int(draw)
    topo = C.T.make_topology(n, seed)
    sim = C.Sim(C.load_theta()) if draw < 0 else C.perturbed_sim(draw)
    mod = C.load_program(C.FIT_PROG)
    mod.WALL_CAP = 1e9

    def hook(L):
        true = sim.true_params(topo["pp"])
        space = L["parameter_space"]()
        init = {p: space[p][0] for p in mod.PARAMS}
        for label, starts, r, k in (("program", [init], int(rs), int(lms)), ("from true", [true], 0, 1)):
            t0 = time.process_time()
            th, rms = L["fit"](starts, float(cpu), r, k)
            print(f"{label:10s} rms {rms:.5f}  cpu {time.process_time() - t0:.2f}s")
            print("   " + "  ".join(f"{p}={th[p] / true[p] if true[p] else th[p]:.3g}" for p in mod.PARAMS))
        raise Stop

    mod._HOOK = hook
    C.run(mod, topo, sim, limit=600)


if __name__ == "__main__":
    main(*sys.argv[1:])
