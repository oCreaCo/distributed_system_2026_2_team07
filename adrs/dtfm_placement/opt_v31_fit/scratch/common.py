"""Scratch helpers for opt_v31_fit (not part of the deliverable).

- Sim: the step-time simulator (sim/stepsim.py) with an arbitrary theta and patched model sizes (embedding / head
  parameters, NCCL read-ahead), i.e. a "perturbed simulator".
- load_program(path, hook=True): loads a program; for opt_v31_fit the source is patched so that every fit is logged
  into module._DIAG and module._HOOK(locals()) is called after the first fit (exposes set_model / predicted).
- oracle_v31(sim): opt_v31 module with its constants replaced by the simulator's true (perturbed) ones.
"""
import importlib.util
import json
import math
import os
import random
import re
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROG_DIR = os.path.dirname(HERE)
DT = os.path.dirname(PROG_DIR)
ROOT = os.path.dirname(os.path.dirname(DT))
sys.path.insert(0, DT)
sys.path.insert(0, os.path.join(ROOT, "sim"))

import stepsim as SS  # noqa: E402
import topologies as T  # noqa: E402

T.PARALLELISM.setdefault(128, (8, 16))
FIT_PROG = os.path.join(PROG_DIR, "best_program.py")
V31_PROG = os.path.join(DT, "opt_v31", "best_program.py")
BASE = dict(emb=SS.EMB_PARAMS, head=SS.HEAD_PARAMS, nf=SS.NF_BYTES)
NAMES = ["f_layer", "b_layer", "f_emb", "b_emb", "alpha", "beta", "opt_per_gparam", "lat_fixed_ms", "tcp_window_mb",
         "dp_bw_eff", "hop_lat", "sock_buf_mb", "fill_k", "inflight_mb", "wire_eff"]


def load_theta(version="v31"):
    path = os.path.join(ROOT, "sim", "theta_v32.json" if version == "v32" else "theta.json")
    return dict(json.load(open(path)))


class Sim:
    def __init__(self, theta, emb=BASE["emb"], head=BASE["head"], nf=BASE["nf"]):
        self.theta = dict(theta)
        self.emb, self.head, self.nf = emb, head, nf

    def apply(self):
        SS.EMB_PARAMS, SS.HEAD_PARAMS, SS.NF_BYTES = self.emb, self.head, self.nf

    def predict(self, topo, rank_map):
        self.apply()
        spec = SS.RunSpec(topo["delay_ms"], topo["bandwidth_gbps"], list(rank_map), pp=topo["pp"], dp=topo["dp"],
                          micro_batches=64, ga_steps=2, layers=topo["layers"])
        return SS.predict(list(self.theta.values()), spec)

    def true_params(self, pp):
        """The simulator's constants in opt_v31_fit's parameterization (v3.1 structure)."""
        th = self.theta
        L = 24 / pp
        params0 = L * SS.LAYER_PARAMS + self.emb
        params_max = max(params0, L * SS.LAYER_PARAMS + self.head)
        return {"c_fwd": th["f_layer"] * L, "c_fwd_end": th["f_emb"], "c_bwd": th["b_layer"] * L,
                "c_bwd_end": th["b_emb"], "buf": th["sock_buf_mb"] * 2 ** 20, "read_ahead": float(self.nf),
                "fill_k": th["fill_k"], "pipe_eff": 1.0, "opt": th["opt_per_gparam"] * params_max / 1e9,
                "beta": th["beta"], "window": th["tcp_window_mb"] * 1e6, "dp_eff": th["dp_bw_eff"],
                "emb": float(self.emb), "head": float(self.head)}


PERTURBED = ["f_layer", "b_layer", "f_emb", "b_emb", "beta", "opt_per_gparam", "tcp_window_mb", "dp_bw_eff",
             "sock_buf_mb", "fill_k"]


def perturbed_sim(draw, version="v31"):
    """Every calibrated constant (and the embedding / head / read-ahead sizes) scaled by a random factor: draw < 100:
    U[0.6, 1.6] (the requested test); draw >= 100: log-uniform in [1/3, 3] (harsh; can flip the buffer regime).
    beta and dp_bw_eff are clipped to <= 1 (fractions)."""
    rng = random.Random(1000 + draw)

    def factor():
        return rng.uniform(0.6, 1.6) if draw < 100 else math.exp(rng.uniform(-math.log(3), math.log(3)))
    th = load_theta(version)
    for k in PERTURBED:
        th[k] *= factor()
    th["beta"] = min(th["beta"], 1.0)
    th["dp_bw_eff"] = min(th["dp_bw_eff"], 1.0)
    return Sim(th, emb=int(BASE["emb"] * factor()), head=int(BASE["head"] * factor()), nf=int(BASE["nf"] * factor()))


def load_program(path, hook=True):
    src = open(path).read()
    if hook and "def fit(" in src:
        # log every fit's RMS (the last fit before each set_model; a refit may keep the earlier of two)
        ret = "return from_z(z, space), math.sqrt(loss / len(data))"
        assert ret in src
        src = src.replace(ret, "_RMS.append(math.sqrt(loss / len(data))); " + ret)
        src = re.sub(r"(\n(\s*)set_model\(theta\)\n)",
                     r"\n\2set_model(theta)\n\2_DIAG.append((calls, len(measurements), dict(theta), _RMS[-1], "
                     r"time.time() - t_start))\n\2_HOOK(locals()) if _HOOK and len(_DIAG) == 1 else None\n", src)
    spec = importlib.util.spec_from_loader("prog", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__dict__["_DIAG"] = []
    mod.__dict__["_RMS"] = []
    mod.__dict__["_HOOK"] = None
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def oracle_v31(sim):
    mod = load_program(V31_PROG, hook=False)
    th = sim.theta
    mod.F_LAYER, mod.B_LAYER, mod.F_EMB, mod.B_EMB = th["f_layer"], th["b_layer"], th["f_emb"], th["b_emb"]
    mod.OPT_PER_GPARAM, mod.BETA = th["opt_per_gparam"], th["beta"]
    mod.TCP_WINDOW, mod.DP_BW_EFF = th["tcp_window_mb"] * 1e6, th["dp_bw_eff"]
    mod.SOCK_BUF, mod.FILL_K = th["sock_buf_mb"] * 2 ** 20, th["fill_k"]
    mod.EMB_PARAMS, mod.HEAD_PARAMS, mod.NCCL_READ_AHEAD = sim.emb, sim.head, sim.nf
    return mod


class Timeout(Exception):
    pass


def run(mod, topo, sim, budget=2000, limit=30):
    """schedule() with a budgeted cost_fn of `sim` and a 30 s alarm; returns dict(sim_s, calls, time_s, error)."""
    calls = 0

    def cost_fn(rank_map):
        nonlocal calls
        calls += 1
        if calls > budget:
            raise RuntimeError("budget exceeded")
        assert sorted(rank_map) == list(range(topo["n"]))
        return sim.predict(topo, rank_map)

    def on_alarm(signum, frame):
        raise Timeout("30 s")

    signal.signal(signal.SIGALRM, on_alarm)
    t0 = time.perf_counter()
    signal.alarm(limit)
    try:
        rm = mod.schedule([r[:] for r in topo["delay_ms"]], [r[:] for r in topo["bandwidth_gbps"]], topo["pp"],
                          topo["dp"], cost_fn, budget)
        err = None
    except Exception as e:  # noqa: BLE001
        rm, err = None, f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)
    dt = time.perf_counter() - t0
    return {"sim_s": sim.predict(topo, rm) if rm else None, "calls": calls, "time_s": dt, "error": err,
            "rank_map": rm}
