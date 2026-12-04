import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import r7_grid as G
MiB = 1 << 20
cfgs = [dict(SB=int(sb * MiB), RB=int(rb * MiB), W=int(16 * MiB), NF=int(nf * MiB))
        for sb, rb, nf in itertools.product((5.5, 6, 6.5, 7, 7.5, 8, 9), (2.5, 3, 3.5, 4), (1,))]
if __name__ == "__main__":
    with Pool(3) as p:
        for o in p.imap(G.run, cfgs):
            print(o, end="", flush=True)
