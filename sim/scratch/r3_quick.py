import sys; sys.path.insert(0,'sim/scratch')
import r3_data as R, numpy as np
ACT=R.SS.ACT_BYTES
rows=[]
for d in R.DATA:
    if not d['ranks'] or d['spec'].delay is None: continue
    S,M=d['S'],d['M']
    if S<3: continue
    best=None
    for rep,h in enumerate(d['reps']):
        last=rep*S+S-1
        if last not in d['ranks']: continue
        Pf=d['ranks'][last]['fwd']/(M+S-1)
        l=np.array([a for a,b in h]); bw=np.array([b for a,b in h]); x=ACT/bw
        b=np.argmax(x)
        rest=l.sum()-l[b]
        rows.append((d['tag'],rep,S,Pf,x[b],l[b],rest,(Pf-x[b])/max(rest,1e-3)))
for r in sorted(rows,key=lambda r:(r[2],r[-1])):
    print(f"{r[0]:26s} rep{r[1]} S{r[2]} Pf {r[3]*1e3:5.0f} xb {r[4]*1e3:5.0f} lb {r[5]*1e3:4.0f} rest {r[6]*1e3:4.0f}  lam_nom {r[7]:5.2f}")
