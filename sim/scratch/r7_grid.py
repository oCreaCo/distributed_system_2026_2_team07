import sys, os, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import r7_ev_sens as E
MiB = 1 << 20
def run(cfg):
    kw = dict(E.KW); kw.update(cfg)
    import io, contextlib
    rs = E.rows(kw)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        E.report(rs, " ".join(f"{k}={v/MiB if isinstance(v,int) and v>1000 else v}" for k, v in cfg.items()))
    return buf.getvalue()
cfgs = []
for sb, rb, w, nf in itertools.product((3.5, 4.5, 5.5, 6.5), (3.5, 4.5, 6, 8), (4.5, 6, 8, 16), (1, 2)):
    cfgs.append(dict(SB=int(sb * MiB), RB=int(rb * MiB), W=int(w * MiB), NF=int(nf * MiB)))
if __name__ == "__main__":
    with Pool(3) as p:
        for o in p.imap(run, cfgs):
            print(o, end="", flush=True)
