"""Round 10: iteration-level event-model candidate (r3_iter procedure) with the round-10 config: in-flight W, sender SB,
receiver RB per connection and netem wire efficiency.  python r10_iter.py <name> W SB RB eff"""
import sys, os, io, contextlib, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import r3_iter as RI
import numpy as np
MB = RI.MB


def sim_run(args):
    tag, W, SB, RB, eff = args
    r = [q for q in RI.H.RUNS if q["tag"] == tag][0]
    sp = r["spec"]; S = sp.pp; n = len(sp.pod)
    if sp.delay is None:
        Dm = np.zeros((n, n)); Bm = np.full((n, n), 10e9 / 8); e = 1.0
    else:
        Dm = sp.delay / 1e3; Bm = sp.bw * 1e9 / 8; e = eff
    c = 2 if S <= 4 else 1
    kw = dict(W=int(c * W * MB), SB=int(c * SB * MB), RB=int(c * RB * MB), iw=c * 10 * 1448, ss=True, shared=True,
              serial=True, u=MB // 8, eff=e)
    finF, finB = [], []
    cf, cb = RI.comp(sp, "f"), RI.comp(sp, "b")
    for d in range(sp.dp):
        pods = [sp.pod[(s, d)] for s in range(S)]
        if S == 1:
            finF.append([cf[0] * sp.M]); finB.append([cb[0] * sp.M]); continue
        f, _ = RI.N.phase(pods, Dm, Bm, cf, M=sp.M, **kw)
        b, _ = RI.N.phase(pods[::-1], Dm, Bm, cb[::-1], M=sp.M, **kw)
        finF.append(f); finB.append(b[::-1])
    Tf = max(max(x) for x in finF); Tb = max(max(x) for x in finB)
    fwd0 = finF[0][0]
    return tag, dict(Tf=Tf, Tb=Tb, fwd0=fwd0, bwd0=(Tf - fwd0) + finB[0][0], finF=finF, finB=finB)


if __name__ == "__main__":
    name = sys.argv[1]; W, SB, RB, eff = map(float, sys.argv[2:6])
    t0 = time.time()
    with Pool(3) as p:
        out = dict(p.map(sim_run, [(r["tag"], W, SB, RB, eff) for r in RI.H.RUNS], chunksize=1))
    json.dump(out, open(os.path.join(RI.HERE, f"r3_iter_{name}.json"), "w"))
    print(f"cached in {time.time() - t0:.0f} s")
    with contextlib.redirect_stderr(io.StringIO()):
        RI.loto(RI.make(name))
