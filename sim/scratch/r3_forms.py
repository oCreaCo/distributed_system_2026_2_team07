"""Diagnostic (in-sample) fits of closed forms for the forward period per replica, nominal-bandwidth x."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import least_squares
import r3_data as R
ACT = R.SS.ACT_BYTES; TH = R.TH
rows = []
for d in R.DATA:
    if not d['ranks']: continue
    S = d['S']
    for rep, h in enumerate(d['reps']):
        last = rep * S + S - 1
        if last not in d['ranks']: continue
        l = np.array([a for a, b in h]); bw = np.array([b for a, b in h])
        c = TH['f_layer'] * d['L'] + TH['f_emb']
        rows.append(dict(tag=d['tag'], S=S, l=l, bw=bw, c=c, m=d['ranks'][last]['fwd'] / (d['M'] + S - 1), notc=d['spec'].delay is None))
def P(form, th, r):
    l, bw, c = r['l'], r['bw'], r['c']
    e = th[0]; x = ACT / (bw * e)
    if form == "v3":      # window-limited x, lam*S/4
        W = th[1]; x = ACT / np.minimum(bw, W * 1e6 / (2 * l + 1e-9)); lam = th[2] * r['S'] / 4
        b = np.argmax(x - lam * l); return max(c, x.max()) + lam * (l.sum() - l[b])
    if form == "v3nom":   # nominal x, lam*S/4
        lam = th[1] * r['S'] / 4; b = np.argmax(x - lam * l); return max(c, x.max()) + lam * (l.sum() - l[b])
    if form == "sum":     # nominal x, lam constant
        lam = th[1]; b = np.argmax(x - lam * l); return max(c, x.max()) + lam * (l.sum() - l[b])
    if form == "slack":   # others' latency hidden by their slack
        k = th[1]; b = np.argmax(x); hid = np.minimum(l, k * (x[b] - x)); hid[b] = l[b]
        return max(c, x[b]) + (l - hid).sum()
    if form == "slack_lam":
        k, lam = th[1], th[2]; b = np.argmax(x); hid = np.minimum(l, k * (x[b] - x)); hid[b] = l[b]
        return max(c, x[b]) + lam * (l - hid).sum()
    if form == "loadw":
        lam = th[1]; b = np.argmax(x); w = x / x[b]; w[b] = 0
        return max(c, x[b]) + lam * (w * l).sum()
    if form == "maxsum":  # max over choice of bottleneck: x_h + lam * sum others
        lam = th[1]; return max(c, max(x[h] + lam * (l.sum() - l[h]) for h in range(len(l))))
FORMS = {"v3": [0.9, 8, 0.4], "v3nom": [0.9, 0.5], "sum": [0.9, 0.8], "slack": [0.9, 0.2], "slack_lam": [0.9, 0.2, 1.0],
         "loadw": [0.9, 1.0], "maxsum": [0.9, 0.8]}
def run(form, train=lambda r: True):
    th0 = FORMS[form]
    tr = [r for r in rows if train(r)]
    res = lambda th: [P(form, th, r) / r['m'] - 1 for r in tr]
    sol = least_squares(res, th0, bounds=([0.3] + [0] * (len(th0) - 1), [1.5] + [50] * (len(th0) - 1)))
    e = np.array([P(form, sol.x, r) / r['m'] - 1 for r in rows]); S = np.array([r['S'] for r in rows])
    out = f"{form:10s} th={np.round(sol.x, 3)} MAPE {100*np.abs(e).mean():5.1f} "
    for k in (2, 4, 8): out += f"PP{k} {100*np.abs(e[S==k]).mean():5.1f} (b {100*e[S==k].mean():+5.1f}) "
    return out, sol.x
if __name__ == "__main__":
    for f in FORMS:
        print("all   ", run(f)[0])
        print("noPP8 ", run(f, lambda r: r['S'] != 8)[0])
