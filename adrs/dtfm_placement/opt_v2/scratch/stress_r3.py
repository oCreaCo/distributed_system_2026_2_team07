"""Round-3 stress test: unusual but valid inputs (contract: any delay / bandwidth matrices, pp * dp GPUs).

  skydiscover/.venv/bin/python adrs/dtfm_placement/opt_v2/scratch/stress_r3.py PROG [--workers 2] [--only NAME ...]

Checks per case: returns a permutation, <= 2000 cost_fn calls (cost_fn raises beyond), wall time (alarm at 60 s
so overruns are measured, not just killed). Prints one line per case and a summary.
"""
import argparse
import importlib.util
import os
import random
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, DT)


def regions_topo(n, pp, dp, nreg, seed, asym=0.0, inter=None):
    """region-structured topology with nreg regions (cities reused with random scaling beyond 10)"""
    import topologies as T
    rng = random.Random(seed)
    region = list(range(nreg)) + [rng.randrange(nreg) for _ in range(n - nreg)]
    rng.shuffle(region)
    intra = [(rng.uniform(1, 5), rng.uniform(2, 5)) for _ in range(nreg)]
    pair = {}
    for a in range(nreg):
        for b in range(nreg):
            if a < b:
                if inter is not None:
                    pair[a, b] = inter(rng)
                else:
                    ca, cb = rng.sample(T.CITIES, 2)
                    d, bw = T.city_link(ca, cb)
                    pair[a, b] = (d * rng.uniform(0.2, 0.5), bw)
    # asymmetric variant: direction b -> a scaled independently
    pair2 = {k: (v[0] * (1 + asym * rng.uniform(-1, 1)), v[1] * (1 + asym * rng.uniform(-1, 1))) for k, v in pair.items()}
    delay = [[0.0] * n for _ in range(n)]
    bw = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            ri, rj = region[i], region[j]
            if ri == rj:
                delay[i][j], bw[i][j] = intra[ri]
            elif ri < rj:
                delay[i][j], bw[i][j] = pair[ri, rj]
            else:
                delay[i][j], bw[i][j] = pair2[rj, ri]
            delay[i][j] = round(delay[i][j], 2)
            bw[i][j] = round(bw[i][j], 3)
    return delay, bw


def distinct_topo(n, seed, sym=False):
    rng = random.Random(seed)
    delay = [[0.0] * n for _ in range(n)]
    bw = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                delay[i][j] = round(rng.uniform(1, 120), 3)
                bw[i][j] = round(rng.uniform(0.3, 10), 4)
    if sym:
        for i in range(n):
            for j in range(i):
                delay[i][j], bw[i][j] = delay[j][i], bw[j][i]
    return delay, bw


def const_topo(n, d=10.0, b=5.0):
    return [[d] * n for _ in range(n)], [[b] * n for _ in range(n)]


def two_value_topo(n, seed):
    """ties everywhere: every link is one of two (delay, bw) values, symmetric"""
    rng = random.Random(seed)
    v = [(5.0, 5.0), (40.0, 1.0)]
    delay = [[0.0] * n for _ in range(n)]
    bw = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d, b = v[rng.random() < 0.5]
            delay[i][j] = delay[j][i] = d
            bw[i][j] = bw[j][i] = b
    return delay, bw


PAR = {2: (2, 1), 4: (2, 2), 8: (4, 2), 16: (4, 4), 32: (8, 4), 64: (8, 8), 128: (8, 16)}


def cases():
    import topologies as T
    out = []
    for n in (2, 4):
        for s in range(3):
            t = T.make_topology(n, 9100 + s)
            out.append((f"gen_N{n}_s{s}", t["delay_ms"], t["bandwidth_gbps"], *PAR[n]))
    for n in (8, 16, 32, 64, 128):
        pp, dp = PAR[n]
        out.append((f"single_region_N{n}", *regions_topo(n, pp, dp, 1, n), pp, dp))
        out.append((f"const_N{n}", *const_topo(n), pp, dp))
        out.append((f"twoval_N{n}", *two_value_topo(n, n), pp, dp))
        out.append((f"distinct_N{n}", *distinct_topo(n, n), pp, dp))
        out.append((f"distinct_sym_N{n}", *distinct_topo(n, n + 1, True), pp, dp))
        out.append((f"asym_regions_N{n}", *regions_topo(n, pp, dp, min(6, n // 2), n + 2, asym=0.3), pp, dp))
        for nreg in (10, 16, 32, 64):
            if nreg <= n and nreg != n:
                out.append((f"regions{nreg}_N{n}", *regions_topo(n, pp, dp, nreg, n + nreg), pp, dp))
        out.append((f"regions_all_N{n}", *regions_topo(n, pp, dp, n, n + 3), pp, dp))
        # two regions with equal inter/intra links except one (near ties)
        out.append((f"neartie_N{n}", *regions_topo(n, pp, dp, 4, n + 4, inter=lambda r: (20.0 + r.random() * 1e-3, 2.0)), pp, dp))
    # PP=1 / DP=1 (outside the scored PARALLELISM table, but schedule() takes any pp, dp)
    for n, pp, dp in ((8, 1, 8), (8, 8, 1), (16, 1, 16), (16, 8, 2), (64, 2, 32), (64, 4, 16), (32, 2, 16), (24, 3, 8), (12, 6, 2)):
        d, b = regions_topo(n, pp, dp, 4, 100 + n + pp)
        out.append((f"par_pp{pp}_dp{dp}", d, b, pp, dp))
    return out


def run_case(args):
    path, case = args
    name, delay, bw, pp, dp = case
    os.environ["OMP_NUM_THREADS"] = "1"
    import reference as REF
    theta = REF.load_theta()
    layers = 24 // pp
    topo = {"n": pp * dp, "pp": pp, "dp": dp, "layers": layers, "delay_ms": delay, "bandwidth_gbps": bw}
    spec = importlib.util.spec_from_file_location("prog", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    calls = 0

    class Budget(Exception):
        pass

    def cost_fn(rm):
        nonlocal calls
        calls += 1
        if calls > REF.BUDGET:
            raise Budget()
        return REF.predict(theta, topo, list(rm))

    def alarm(*_):
        raise TimeoutError()
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(60)
    t0 = time.perf_counter()
    try:
        rm = [int(x) for x in mod.schedule(delay, bw, pp, dp, cost_fn, REF.BUDGET)]
        err = None if sorted(rm) == list(range(pp * dp)) else "not a permutation"
    except Exception as e:  # noqa: BLE001
        import traceback
        rm, err = None, type(e).__name__ + ": " + traceback.format_exc().strip().splitlines()[-3][:200]
    finally:
        signal.alarm(0)
    dt = time.perf_counter() - t0
    sim = None
    if rm and not err:
        try:
            sim = REF.predict(theta, topo, rm)
        except Exception as e:  # noqa: BLE001
            err = "predict failed: " + repr(e)[:100]
    return name, dict(time_s=round(dt, 2), calls=min(calls, REF.BUDGET), error=err, sim_s=sim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prog")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    cs = [c for c in cases() if not a.only or any(o in c[0] for o in a.only)]
    path = os.path.abspath(a.prog)
    bad = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for name, r in ex.map(run_case, [(path, c) for c in cs]):
            flag = "" if (r["error"] is None and r["time_s"] <= 26) else "  <-- PROBLEM"
            bad += bool(flag)
            print(f"{name:24s} t={r['time_s']:6.2f}s calls={r['calls']:4d} sim={r['sim_s'] if r['sim_s'] is None else round(r['sim_s'], 3)} err={r['error']}{flag}", flush=True)
    print(f"cases {len(cs)}, problems {bad}")


if __name__ == "__main__":
    main()
