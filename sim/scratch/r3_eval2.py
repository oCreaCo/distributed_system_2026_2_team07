"""Evaluate the netem/TCP event model (r3_net) on measured forward periods."""
import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r3_data as R, r3_net as N
TH = R.TH
def comp(d, kind="f"):
    S, L = d['S'], d['L']
    a, e = (TH['f_layer'], TH['f_emb']) if kind == "f" else (TH['b_layer'], TH['b_emb'])
    c = [a * L] * S; c[0] += e; c[-1] += e
    return c
T = []
for d in R.DATA:
    sp = d['spec']
    if not d['ranks'] or sp.delay is None or d['S'] < 2: continue
    Dm = sp.delay / 1e3; Bm = sp.bw * 1e9 / 8
    for rep in range(d['D']):
        last = rep * d['S'] + d['S'] - 1
        if last not in d['ranks']: continue
        pods = [sp.pod[(s, rep)] for s in range(d['S'])]
        T.append(dict(tag=d['tag'], S=d['S'], rep=rep, pods=pods, Dm=Dm, Bm=Bm, c=comp(d), M=d['M'],
                      m=d['ranks'][last]['fwd'] / (d['M'] + d['S'] - 1)))
def pred(t, **kw):
    fin, last = N.phase(t['pods'], t['Dm'], t['Bm'], t['c'], M=t['M'], **kw)
    return fin[-1] / (t['M'] + t['S'] - 1)
def score(verbose=False, sel=None, **kw):
    e = []; S = []
    for t in T:
        if sel and not sel(t): continue
        p = pred(t, **kw); e.append(p / t['m'] - 1); S.append(t['S'])
        if verbose: print(f"  {t['tag']:26s} r{t['rep']} S{t['S']} m {t['m']*1e3:5.0f} p {p*1e3:5.0f} {100*(p/t['m']-1):+5.1f}%")
    e = np.array(e); S = np.array(S)
    out = {"all": 100 * np.abs(e).mean(), "bias": 100 * e.mean()}
    for k in (2, 4, 8):
        if (S == k).any(): out[k] = 100 * np.abs(e[S == k]).mean(); out[f"b{k}"] = 100 * e[S == k].mean()
    return out
def fmt(r):
    return " ".join(f"{k}:{v:5.1f}" for k, v in r.items())
if __name__ == "__main__":
    print(len(T), "targets")
    MB = 1 << 20
    for serial, shared in ((True, True), (True, False), (False, True)):
        for W, SB in itertools.product((2, 4, 8, 16, 64), (1, 2, 4, 8, 16)):
            r = score(serial=serial, shared=shared, W=W * MB, SB=SB * MB, eff=0.9)
            print(f"serial={serial:d} shared={shared:d} W{W} SB{SB}: {fmt(r)}", flush=True)

def lags(t, **kw):
    fin, _ = N.phase(t['pods'], t['Dm'], t['Bm'], t['c'], M=t['M'], **kw)
    return np.diff(fin)
def meas_lags(t):
    d = [x for x in R.DATA if x['tag'] == t['tag']][0]
    S = t['S']; base = t['rep'] * S
    return np.diff([d['ranks'][base + r]['fwd'] for r in range(S)])
