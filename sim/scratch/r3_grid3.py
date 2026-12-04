import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r3_eval2 as E
MB = 1 << 20
for RB, SB, NF, W in itertools.product((4, 6, 8, 12, 16), (2, 4, 8), (1, 2, 4), (8, 16)):
    r = E.score(W=W * MB, SB=SB * MB, RB=RB * MB, NF=NF * MB, shared=True, serial=True, u=MB // 2, eff=0.9)
    print(f"RB{RB} SB{SB} NF{NF} W{W}: {E.fmt(r)}", flush=True)
