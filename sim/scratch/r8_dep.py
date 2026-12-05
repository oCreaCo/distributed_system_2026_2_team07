"""Round 8 helpers: v3.1 vs the 'deployment' variant (optimizer term at the uncontended rate, everything else equal).
T_iter = T_pipe + overlap(rate * Pmax_G * offload_factor, T_dp, beta): T_pipe and T_dp do not depend on the optimizer
rate, so one stepsim call per placement gives the iteration time for every rate (checked against stepsim below)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "sim"))
sys.path.insert(0, os.path.join(ROOT, "adrs", "dtfm_placement"))
import numpy as np
import stepsim as SS  # noqa
import topologies as T  # noqa
T.PARALLELISM.setdefault(128, (8, 16))     # as generalization.py (24 layers / PP8)
TH = list(json.load(open(os.path.join(ROOT, "sim", "theta.json"))).values())
BETA, OPT = TH[5], TH[6]


def spec_of(topo, rm):
    return SS.RunSpec(topo["delay_ms"], topo["bandwidth_gbps"], list(rm), pp=topo["pp"], dp=topo["dp"],
                      micro_batches=64, ga_steps=2, layers=topo["layers"])


def parts(spec, th=TH):
    """(T_pipe, T_dp, opt0 per unit rate) of a placement under v3.1."""
    bd = SS.predict_breakdown(th, spec)
    t_dp = max(SS._dp_v3(spec, s, th[7], th[8], th[9]) for s in range(spec.pp))
    g = max(spec.params(s) for s in range(spec.pp)) / 1e9 * (1.0 if spec.offload else 0.3)
    return bd["iter"] - bd["opt"], t_dp, g


def it(p, rate, beta=BETA):
    pipe, dp, g = p
    return pipe + SS.overlap(rate * g, dp, beta)


def theta_with(rate):
    th = list(TH); th[6] = rate
    return th


if __name__ == "__main__":     # self-check against stepsim
    rng = np.random.default_rng(0)
    err = 0.0
    for n in (8, 16, 32, 64, 128):
        t = T.make_topology(n, 7)
        for _ in range(20):
            rm = rng.permutation(n)
            p = parts(spec_of(t, rm))
            for r in (OPT, 2.1, 3.8):
                err = max(err, abs(it(p, r) - SS.predict(theta_with(r), spec_of(t, rm))))
    print("max |decomposed - stepsim| = %.2e s" % err)
