"""Round 10 copy of r4_data.py: same jobs, event config from env R10_CFG (default h16 = W 4, SB 5, RB 4.5 MiB per
connection, netem header efficiency 1448/1514), output r4_rep_<name>_<cfg>.json.
Round 4: per-replica event-model data (config b4.5) for the big-N placement set (r2_rank placements) and for
fresh generated topologies (seeds given). Stores per replica and phase: hop (d_ms, bw_gbps) list, per-stage finish times,
last-stage compute end times. -> r4_rep_<name>.json
  python r4_data.py bigN            # 218 placements of r3_bigN
  python r4_data.py fresh 1000 1011 # random + greedy-ish placements on fresh N32/N64 topologies
"""
import os, sys, json, io, contextlib, time, zlib
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import r2_rank as RR
    import r3_iter as RI
T = RR.T
MB = RI.MB
CFGS = {"h16": dict(W=4.0, SB=5.0, RB=4.5, eff=1448 / 1514), "b4.5": dict(W=4.5, SB=4.5, RB=4.5, eff=1.0),
        "h1": dict(W=4.0, SB=5.0, RB=4.5, eff=1.0), "h6": dict(W=4.5, SB=4.5, RB=4.5, eff=1448 / 1514)}
CFGNAME = os.environ.get("R10_CFG", "h16")
CFG = CFGS[CFGNAME]
chan = lambda S: 2 if S <= 4 else 1


def ev_rep(args):
    key, d, spec_kw, pods = args
    Dm = np.asarray(spec_kw["delay"]) / 1e3; Bm = np.asarray(spec_kw["bw"]) * 1e9 / 8
    S = len(pods); c = chan(S)
    kw = dict(W=int(c * CFG["W"] * MB), SB=int(c * CFG["SB"] * MB), RB=int(c * CFG["RB"] * MB), iw=c * 10 * 1448,
              ss=True, shared=True, serial=True, u=MB // 8, eff=CFG["eff"])
    L = spec_kw["layers"]; TH = RI.TH
    cf = [TH["f_layer"] * L] * S; cf[0] += TH["f_emb"]; cf[-1] += TH["f_emb"]
    cb = [TH["b_layer"] * L] * S; cb[0] += TH["b_emb"]; cb[-1] += TH["b_emb"]
    f, lf = RI.N.phase(pods, Dm, Bm, cf, M=spec_kw["M"], **kw)
    b, lb = RI.N.phase(pods[::-1], Dm, Bm, cb[::-1], M=spec_kw["M"], **kw)
    return key, d, dict(pods=pods, finF=f, finB=b, lastF=lf, lastB=lb)


def jobs_for(topo, P):
    out = []
    sk = dict(delay=topo["delay_ms"], bw=topo["bandwidth_gbps"], layers=topo["layers"], M=64)
    for k, rm in P.items():
        spec = RR.spec_of(topo, rm)
        for d in range(spec.dp):
            out.append(((topo["name"], k), d, sk, [spec.pod[(s, d)] for s in range(spec.pp)]))
    return out


def fresh_placements(topo, n_rand=12, seed=0):
    rng = np.random.default_rng(seed)
    n = topo["n"]; P = {}
    for i in range(n_rand):
        P[f"rand{i}"] = [int(x) for x in rng.permutation(n)]
    # region-sorted placements (stages of one replica in few regions): sort pods by region, several tie orders
    reg = topo["regions"]
    for i in range(n_rand):
        order = sorted(range(n), key=lambda p: (reg[p], rng.random()))
        # rank r = stage r % pp, replica r // pp ; pod order[j] gets rank j (replica-major) or stage-major
        rm = [0] * n
        pp, dp = topo["pp"], topo["dp"]
        if i % 2 == 0:
            for j, p in enumerate(order):
                rm[p] = j                      # replica d gets consecutive pods: region-local pipelines
        else:
            for j, p in enumerate(order):
                s, d = j // dp, j % dp         # stage-major: one stage's replicas co-located
                rm[p] = d * pp + s
        P[f"reg{i}"] = rm
    return P


if __name__ == "__main__":
    t0 = time.time()
    mode = sys.argv[1]
    jobs = []
    if mode == "bigN":
        ev = json.load(open(os.path.join(RI.HERE, "r3_bigN.json")))
        topos = [t for s in ("train", "heldout") for t in T.topology_set(s)[0] if t["n"] >= 32]
        for t in topos:
            P = {k: rm for k, rm in RR.placements(t["name"]).items() if k in ev[t["name"]]}
            jobs += jobs_for(t, P)
        name = "bigN"
    elif mode == "meas":
        topos = []
        for r in RI.H.RUNS:
            sp = r["spec"]; n = len(sp.pod)
            dl = np.zeros((n, n)) if sp.delay is None else sp.delay
            bw = np.full((n, n), 10.0) if sp.bw is None else sp.bw
            t = dict(name=r["tag"], n=n, pp=sp.pp, dp=sp.dp, layers=sp.layers, delay_ms=dl.tolist(), bandwidth_gbps=bw.tolist(),
                     M=sp.M, topology=r["topology"])
            topos.append(t)
            sk = dict(delay=t["delay_ms"], bw=t["bandwidth_gbps"], layers=sp.layers, M=sp.M)
            for d in range(sp.dp):
                if sp.pp > 1:
                    jobs.append(((t["name"], "run"), d, sk, [sp.pod[(s, d)] for s in range(sp.pp)]))
        name = "meas"
    else:
        s0, s1 = int(sys.argv[2]), int(sys.argv[3])
        ns = tuple(int(x) for x in sys.argv[4].split(",")) if len(sys.argv) > 4 else (32, 64)
        topos = [T.make_topology(n, s) for s in range(s0, s1 + 1) for n in ns]
        for t in topos:
            jobs += jobs_for(t, fresh_placements(t, seed=zlib.crc32(t["name"].encode())))
        name = f"fresh{s0}_{s1}" + ("" if ns == (32, 64) else "_n" + "_".join(map(str, ns)))
    with Pool(3) as p:
        out = p.map(ev_rep, jobs, chunksize=2)
    res = {}
    for (tn, k), d, v in out:
        res.setdefault(tn, {}).setdefault(k, {})[d] = v
    json.dump(dict(topos={t["name"]: t for t in topos}, res=res), open(os.path.join(RI.HERE, f"r4_rep_{name}_{CFGNAME}.json"), "w"))
    print(f"{len(jobs)} replica jobs in {time.time() - t0:.0f} s")
