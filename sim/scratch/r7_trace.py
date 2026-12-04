import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, ast
import r7_net as N
import r7_ev_sens as E
tag, ph = sys.argv[1], sys.argv[2]
kw = dict(E.KW)
for a in sys.argv[3:]:
    k, v = a.split("="); kw[k] = ast.literal_eval(v)
for r in E.FIT.load("phase"):
    if r["tag"] != tag: continue
    sp = r["spec"]; S, L = 8, sp.layers; TH = E.TH
    fs = [TH["f_layer"] * L + (TH["f_emb"] if s in (0, S - 1) else 0) for s in range(S)]
    bs = [TH["b_layer"] * L + (TH["b_emb"] if s in (0, S - 1) else 0) for s in range(S)]
    pods = [sp.pod[(s, 0)] for s in range(S)]
    Dm = sp.delay / 1e3; Bm = sp.bw * 1e9 / 8
    pp, c = (pods, fs) if ph == "F" else (pods[::-1], bs[::-1])
    print("hops ms", [round(Dm[pp[h], pp[h+1]]*1e3, 1) for h in range(S-1)], "Gbit", [round(Bm[pp[h], pp[h+1]]*8e-9, 2) for h in range(S-1)])
    print("c ms", [round(x*1e3, 1) for x in c], "A/B ms", [round(8*2**20/Bm[pp[h], pp[h+1]]*1e3, 1) for h in range(S-1)])
    fin, last, D = N.phase(pp, Dm, Bm, c, M=sp.M, detail=True, **kw)
    ce, re, se = D["comp_end"], D["recv_end"], D["send_end"]
    for i in (30, 31):
        print("mb", i)
        for s in range(S):
            rs = se[s][i-1] if s < S-1 else ce[s][i-1]  # recv(i) starts after send(i-1) (serialized)
            rS = None if s == 0 else max(rs if s < S-1 else D["kstart_log"].get((s, "R", i), 0), 0)
            cs = ce[s][i] - c[s]
            print(f"  s{s} recv {'' if s==0 else f'{1e3*(re[s][i]-rS):6.1f}'} compute start {1e3*cs:9.1f} end {1e3*ce[s][i]:9.1f} "
                  f"send {'' if s==S-1 else f'{1e3*(se[s][i]-ce[s][i]):6.1f}'}  idle-before-comp {1e3*(cs-ce[s][i-1]):6.1f}")
    print("period", 1e3*(last[-1]-last[-17])/16)
