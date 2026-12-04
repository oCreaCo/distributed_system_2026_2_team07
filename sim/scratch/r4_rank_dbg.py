import sys; sys.path.insert(0, '.')
from r4_rank import *
for t in topos:
    b = ev[t["name"]]; P = RR.placements(t["name"]); keys = sorted(set(P) & set(b), key=b.get)
    p = {k: cand_iter(RR.spec_of(t, P[k])) for k in keys}
    tau = kendalltau([p[k] for k in keys], [b[k] for k in keys]).statistic
    print(t["name"], "tau %.3f" % tau, " ".join("%.2f/%+.1f" % (b[k], 100*(p[k]/b[k]-1)) for k in keys))
