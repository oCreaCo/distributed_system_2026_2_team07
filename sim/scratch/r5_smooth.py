"""Round 5 goal 2: smoothness of the step-time models under a small change of one link.
Topologies make_topology(n, seed), seeds 1000-4999, n = (8, 16, 32, 64)[seed % 4] (1000 per N). Per topology two
placements: one random permutation and one region-sorted (replica-major: pipelines inside regions, r4_data style).
Per placement 3 perturbations of one symmetric pod pair: a pipeline hop of a random replica (2 of 3) or a DP-chain pair
(1 of 3), kind uniform in {delay +-5%, bw +-5%}. Relative prediction change |T'/T - 1| for v2 / v3 / v3.1 (+ candidates).
A pure bandwidth-bound time changes by at most 1/0.95 - 1 = 5.26% for a 5% link change, so > 6% is excess sensitivity.
Attribution for v3.1: the perturbed pair left (or joined) a netem class (exact (delay, bw) equality with another entry
of row a or b, the k8s/test.py rule).  -> r5_smooth.json (summary)"""
import os, sys, json, io, contextlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sim")); sys.path.insert(0, os.path.join(ROOT, "adrs", "dtfm_placement"))
import stepsim as SS, topologies as T
TH = {"v2": list(json.load(open(os.path.join(ROOT, "adrs", "dtfm_placement", "output", "sim_v2", "theta.json"))).values()),
      "v3": list(json.load(open(os.path.join(ROOT, "sim", "theta_v3.json"))).values()),
      "v3.1": list(json.load(open(os.path.join(ROOT, "sim", "theta.json"))).values())}
MODELS = {k: (lambda sp, th=th: SS.predict(th, sp)) for k, th in TH.items()}
if os.environ.get("R5_KC"):
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        import r5_forms as F
    kc = F.kc(); th = list(TH["v3.1"][:10]) + [4.5, 14.0, float(os.environ["R5_KC"])]
    MODELS["v3.1 kc"] = lambda sp, th=th: kc["pb"](th, sp)["iter"]
import r5_soft as SO


def _so(mode, eps=0.1):
    def f(sp):
        SO.MODE["mode"], SO.MODE["eps"] = mode, eps
        try:
            return SO.predict(TH["v3.1"], sp)
        finally:
            SO.MODE["mode"] = "exact"
    return f


MODELS["v3.1 frozen"] = _so("frozen")          # sharing decided on the unperturbed matrices (attribution)
MODELS["v3.1 none"] = _so("none")
for e in (0.1, 0.3):
    MODELS[f"v3.1 soft{e}"] = _so("soft", e)


def placements(t, rng):
    n, pp, dp = t["n"], t["pp"], t["dp"]
    rnd = [int(x) for x in rng.permutation(n)]
    order = sorted(range(n), key=lambda p: (t["regions"][p], rng.random()))
    reg = [0] * n
    for j, p in enumerate(order):
        reg[p] = j
    return {"rand": rnd, "reg": reg}


def in_class(D, B, a, b):
    n = len(D)
    return any((D[a][k], B[a][k]) == (D[a][b], B[a][b]) for k in range(n) if k not in (a, b)) or \
        any((D[b][k], B[b][k]) == (D[b][a], B[b][a]) for k in range(n) if k not in (a, b))


def main(seeds=range(1000, 5000)):
    rng = np.random.default_rng(5)
    rec = {m: [] for m in MODELS}; cls = []; meta = []
    t0 = time.time()
    for seed in seeds:
        n = (8, 16, 32, 64)[seed % 4]
        t = T.make_topology(n, seed)
        D0 = np.array(t["delay_ms"]); B0 = np.array(t["bandwidth_gbps"]); SO.MODE["cls"] = (D0, B0)
        for pname, rm in placements(t, rng).items():
            sp = SS.RunSpec(D0, B0, rm, pp=t["pp"], dp=t["dp"], layers=t["layers"])
            base = {m: f(sp) for m, f in MODELS.items()}
            for _ in range(3):
                if rng.random() < 2 / 3 or t["dp"] == 1:
                    d = int(rng.integers(t["dp"])); h = int(rng.integers(t["pp"] - 1))
                    a, b = sp.pod[(h, d)], sp.pod[(h + 1, d)]; where = "pipe"
                else:
                    s = int(rng.integers(t["pp"])); d = int(rng.integers(t["dp"] - 1))
                    a, b = sp.pod[(s, d)], sp.pod[(s, d + 1)]; where = "dp"
                kind = ["d+", "d-", "b+", "b-"][int(rng.integers(4))]
                D = D0.copy(); B = B0.copy()
                fac = 1.05 if kind[1] == "+" else 0.95
                if kind[0] == "d": D[a, b] *= fac; D[b, a] *= fac
                else: B[a, b] *= fac; B[b, a] *= fac
                sp2 = SS.RunSpec(D, B, rm, pp=t["pp"], dp=t["dp"], layers=t["layers"])
                for m, f in MODELS.items():
                    rec[m].append(f(sp2) / base[m] - 1)
                cls.append(in_class(D0, B0, a, b)); meta.append((n, pname, where, kind))
    print(f"{len(cls)} perturbations, {time.time() - t0:.0f} s")
    cls = np.array(cls); out = {}
    for m, v in rec.items():
        v = np.abs(np.array(v)); o = {}
        for lab, mask in (("all", np.ones(len(v), bool)), ("left/joined netem class", cls), ("no class change", ~cls)):
            vv = v[mask]
            o[lab] = dict(n=int(mask.sum()), gt5=float(np.mean(vv > 0.05)), gt6=float(np.mean(vv > 0.06)),
                          gt10=float(np.mean(vv > 0.10)), p99=float(np.quantile(vv, 0.99)), max=float(vv.max()))
        byN = {}
        for N in (8, 16, 32, 64):
            mk = np.array([x[0] == N for x in meta]); byN[N] = float(np.mean(v[mk] > 0.06))
        o["gt6_by_N"] = byN
        mk = np.array([x[1] == "reg" for x in meta]); o["gt6_regionsorted"] = float(np.mean(v[mk] > 0.06))
        out[m] = o
        a = o["all"]; c = o["left/joined netem class"]; nc = o["no class change"]
        print(f"{m:9s} all: >5% {100*a['gt5']:5.2f}  >6% {100*a['gt6']:5.2f}  >10% {100*a['gt10']:5.2f}  p99 {100*a['p99']:5.2f}  max {100*a['max']:6.1f} | "
              f"class change (n={c['n']}): >6% {100*c['gt6']:5.2f} max {100*c['max']:5.1f} | no class change: >6% {100*nc['gt6']:5.2f} max {100*nc['max']:5.1f} | "
              f">6% by N {', '.join(f'{k}:{100*x:.2f}' for k, x in byN.items())}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "r5_smooth.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
