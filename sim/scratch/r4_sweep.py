import sys, numpy as np
sys.path.insert(0, '.')
import r3_net as N
MiB = 1 << 20; A = 8 * MiB
def per(dl, bwg, c, shared=True, S=4, b=4.5):
    ch = 2 if S <= 4 else 1
    n = S
    D = np.full((n, n), dl); B = np.full((n, n), bwg * 1e9 / 8)
    kw = dict(W=int(ch*b*MiB), SB=int(ch*b*MiB), RB=int(ch*b*MiB), iw=ch*10*1448, ss=True, shared=shared, serial=True, u=MiB//8)
    fin, last = N.phase(list(range(n)), D, B, c, M=64, **kw)
    return (last[-1] - last[16]) / 47
bw = float(sys.argv[1]); cc = [float(x) / 1e3 for x in sys.argv[2].split(",")]
for d in (0.002, 0.01, 0.02, 0.03, 0.044, 0.06, 0.08, 0.1):
    B = bw * 1e9 / 8; w = 9 * MiB
    xw = A * max(1 / B, 2 * d / w)
    print(f"d {1e3*d:5.1f} shared {1e3*per(d, bw, cc):6.1f} unshared {1e3*per(d, bw, cc, False):6.1f}  x {1e3*A/B:5.1f} xw {1e3*xw:5.1f} 2dB/w {2*d*B/w:4.2f}")
