"""Round 4 analysis helpers: per replica-phase rows from r4_rep_*.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE)))
TH = json.load(open(os.path.join(os.path.dirname(HERE), "theta_v3.json")))   # v3 compute parameters (round 3/4 analysis)
MiB = 1 << 20
A = 2048 * 2048 * 2


def rows(name):
    D = json.load(open(os.path.join(HERE, f"r4_rep_{name}.json")))
    out = []
    for tn, P in D["res"].items():
        t = D["topos"][tn]
        Dm = np.asarray(t["delay_ms"]) / 1e3; Bm = np.asarray(t["bandwidth_gbps"]) * 1e9 / 8
        L = t["layers"]
        for k, reps in P.items():
            for d, v in reps.items():
                pods = v["pods"]; S = len(pods)
                for ph in ("F", "B"):
                    pp = pods if ph == "F" else pods[::-1]
                    a, e = (TH["f_layer"], TH["f_emb"]) if ph == "F" else (TH["b_layer"], TH["b_emb"])
                    c = np.full(S, a * L); c[0] += e; c[-1] += e
                    dd = np.array([Dm[pp[h], pp[h + 1]] for h in range(S - 1)])
                    bb = np.array([Bm[pp[h], pp[h + 1]] for h in range(S - 1)])
                    # shared netem class between ack of incoming hop (pod s -> s-1) and data of outgoing (s -> s+1)
                    sh = np.array([False] + [Dm[pp[s], pp[s - 1]] == Dm[pp[s], pp[s + 1]] and Bm[pp[s], pp[s - 1]] == Bm[pp[s], pp[s + 1]]
                                             for s in range(1, S - 1)] + [False])
                    last = np.array(v["last" + ph]); fin = np.array(v["fin" + ph])
                    M = len(last)
                    i0 = M // 4; per = (last[-1] - last[i0]) / (M - 1 - i0)
                    out.append(dict(topo=tn, key=k, d=int(d), ph=ph, S=S, M=M, c=c, dl=dd, bw=bb, sh=sh, T=fin.max(),
                                    per=per, fill=fin.max() - (M - 1) * per, last=last, fin=fin))
    return out
