"""Round 2: plausible model variants for the big-N sensitivity audit. Each variant is fitted on all 120 runs with the same
procedure / start point as v3 (harness.fit_two_stage from v1 theta + dp_bw_eff 0.9 + extras) and cached in
r2_variant_thetas.json. variants() -> {name: (predict(theta, spec) -> iter seconds, theta)}."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cands3 as C
H = C.H
SS = H.SS
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "r2_variant_thetas.json")

SPECS = {
    "v3": None,                                              # sim/theta.json + stepsim (reference)
    "S1 (lam~(S-1)/3)": dict(sfun="S1"),
    "S2 (lam~(S/4)^2)": dict(sfun="S2"),
    "const lam (#23)": dict(sfun="const"),
    "star DP (#28)": dict(dpring="star"),
    "load-weighted w2": dict(wsat="w2"),
    "DP chunk fill 4MB": dict(dpchunk=4.0),
    "DP head start": dict(dphead=1.0),
    "S1 + DP head start": dict(sfun="S1", dphead=1.0),
    "v2": "v2",
}


def variants():
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    out = {}
    for name, kw in SPECS.items():
        if kw is None:
            out[name] = (SS.predict, list(json.load(open(os.path.join(H.ROOT, "sim", "theta_v3.json"))).values()))
            continue
        if kw == "v2":
            th = list(json.load(open(os.path.join(H.ROOT, "adrs", "dtfm_placement", "output", "sim_v2", "theta.json"))).values())
            out[name] = (SS.predict, th)
            continue
        cand = C.make(name, **kw)
        if name not in cache:
            th0 = H.V1 + [0.9] + [e[1] for e in cand["extra"]]
            cache[name] = H.fit_two_stage(cand, [dict(r) for r in H.RUNS], th0)
            json.dump(cache, open(CACHE, "w"), indent=1)
        out[name] = ((lambda pb: (lambda th, spec: pb(th, spec)["iter"]))(cand["pb"]), cache[name])
    return out


if __name__ == "__main__":
    for k, (f, th) in variants().items():
        print(f"{k:22s}", [round(v, 4) for v in th])
