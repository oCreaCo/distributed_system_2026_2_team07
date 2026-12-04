"""Evaluate DES variants on measured forward periods (last stage of each replica, fwd phase / (M+S-1))."""
import sys, os, itertools, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import r3_data as R, r3_des as D
TH = R.TH
def comp_f(d):
    S, L = d['S'], d['L']
    c = [TH['f_layer'] * L] * S; c[0] += TH['f_emb']; c[-1] += TH['f_emb']
    return c
def targets(minS=2):
    out = []
    for d in R.DATA:
        if not d['ranks'] or d['S'] < minS: continue
        for rep, h in enumerate(d['reps']):
            last = rep * d['S'] + d['S'] - 1
            if last not in d['ranks']: continue
            out.append(dict(tag=d['tag'], S=d['S'], rep=rep, hops=h, c=comp_f(d), M=d['M'],
                            m=d['ranks'][last]['fwd'] / (d['M'] + d['S'] - 1)))
    return out
T = targets()
def pred(t, eff=1.0, **kw):
    lat = [a for a, b in t['hops']]; bw = [b * eff for a, b in t['hops']]
    fin, last = D.phase(lat, bw, t['c'], M=t['M'], **kw)
    return fin[-1] / (t['M'] + t['S'] - 1)
def score(eff=1.0, verbose=False, sel=None, **kw):
    e = []; S = []
    for t in T:
        if sel and not sel(t): continue
        p = pred(t, eff, **kw); e.append(p / t['m'] - 1); S.append(t['S'])
        if verbose: print(f"  {t['tag']:26s} r{t['rep']} S{t['S']} m {t['m']*1e3:5.0f} p {p*1e3:5.0f} {100*(p/t['m']-1):+5.1f}%")
    e = np.array(e); S = np.array(S)
    return {k: 100 * np.abs(e[S == k]).mean() for k in (2, 4, 8)} | {"all": 100 * np.abs(e).mean(), "bias": 100 * e.mean(),
            "b4": 100 * e[S == 4].mean(), "b8": 100 * e[S == 8].mean()}
if __name__ == "__main__":
    print(len(T), "targets")
    for serial in (True, False):
        for Ns, Nw, Nr in itertools.product((1, 2, 4, 8), (2, 4, 8, 16), (1, 2, 4, 8)):
            r = score(serial=serial, Ns=Ns, Nw=Nw, Nr=Nr, eff=0.9)
            print(f"serial={serial:d} Ns{Ns} Nw{Nw} Nr{Nr}: all {r['all']:5.1f} PP2 {r[2]:5.1f} PP4 {r[4]:5.1f} (b {r['b4']:+5.1f}) PP8 {r[8]:5.1f} (b {r['b8']:+5.1f})", flush=True)
