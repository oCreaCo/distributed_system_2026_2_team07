"""Channels-per-peer hypothesis in the event model: a hop = c parallel TCP connections (one per NCCL p2p channel), modelled as
one connection with c x (sndbuf, rcvbuf window, initial window). c depends on the pipeline communicator size S."""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r3_eval2 as E
MB = 1 << 20
def kw_for(S, cmap, sb, rb, u=MB // 8, **extra):
    c = cmap(S)
    return dict(W=int(c * sb * MB), SB=int(c * sb * MB), RB=int(c * rb * MB), iw=c * 10 * 1448, ss=True, shared=True,
                serial=True, u=u, eff=1.0, **extra)
def score(cmap, sb, rb, sel=None, verbose=False, **extra):
    e = []; S = []
    for t in E.T:
        if sel and not sel(t): continue
        p = E.pred(t, **kw_for(t['S'], cmap, sb, rb, **extra)); e.append(p / t['m'] - 1); S.append(t['S'])
        if verbose: print(f"  {t['tag']:26s} r{t['rep']} S{t['S']} m {t['m']*1e3:5.0f} p {p*1e3:5.0f} {100*(p/t['m']-1):+5.1f}%", flush=True)
    e = np.array(e); S = np.array(S)
    out = {"all": 100 * np.abs(e).mean(), "bias": 100 * e.mean()}
    for k in (2, 4, 8):
        if (S == k).any(): out[k] = 100 * np.abs(e[S == k]).mean(); out[f"b{k}"] = 100 * e[S == k].mean()
    return out
CM = {"c2_c1": lambda S: 2 if S <= 4 else 1, "c1": lambda S: 1, "c2": lambda S: 2, "c4_c2_c1": lambda S: {2: 4, 4: 2, 8: 1}[S]}
if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(CM)
    for cm, sb, rb in itertools.product(names, (2, 4), (3, 4, 6)):
        r = score(CM[cm], sb, rb)
        print(f"{cm:9s} sb{sb} rb{rb}: {E.fmt(r)}", flush=True)
