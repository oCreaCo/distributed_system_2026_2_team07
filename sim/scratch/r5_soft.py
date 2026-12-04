"""Round 5 goal 2: v3.1 with a configurable netem-class sharing test (copy of stepsim._pipe_v31, same numbers for
mode "exact").
  exact  : stage shares the class iff (delay, bw) of its in- and out-hop are exactly equal (v3.1, k8s/test.py rule)
  none   : never shared
  frozen : sharing decided on the matrices CLS = (delay, bw) given separately (attribution of perturbation jumps)
  soft   : weight s = max(0, 1 - r / EPS), r = max relative difference of delay and bw between in- and out-hop;
           the shared cycle and q enter multiplied by s (continuous; EPS = 0 -> exact)."""
import numpy as np
import stepsim as SS
MODE = {"mode": "exact", "eps": 0.1, "cls": None}
A = float(SS.ACT_BYTES); NF = SS.NF_BYTES


def share_weight(spec, order):
    mid, prv, nxt = order[:, 1:-1], order[:, :-2], order[:, 2:]
    D, B = (spec.delay, spec.bw) if MODE["cls"] is None or MODE["mode"] != "frozen" else MODE["cls"]
    if MODE["mode"] in ("exact", "frozen"):
        return ((D[mid, prv] == D[mid, nxt]) & (B[mid, prv] == B[mid, nxt])).astype(float)
    if MODE["mode"] == "none":
        return np.zeros(mid.shape)
    rd = np.abs(D[mid, prv] - D[mid, nxt]) / np.maximum(np.maximum(D[mid, prv], D[mid, nxt]), 1e-9)
    rb = np.abs(B[mid, prv] - B[mid, nxt]) / np.maximum(np.maximum(B[mid, prv], B[mid, nxt]), 1e-9)
    return np.maximum(0.0, 1 - np.maximum(rd, rb) / MODE["eps"])


def pipe(spec, fs, bs, lat_fixed_ms, sock_buf_mb, fill_k):
    S, M = spec.pp, spec.M
    if S == 1:
        return M * fs[0], M * bs[0]
    w = (spec.p2p_channels or (2 if S <= 4 else 1)) * sock_buf_mb * (1 << 20)
    pods = np.array([[spec.pod[(s, d)] for s in range(S)] for d in range(spec.dp)])
    out = []
    for comp, order in ((fs, pods), (bs, pods[:, ::-1])):
        c = np.asarray(comp if order is pods else comp[::-1], float)
        a, b = order[:, :-1], order[:, 1:]
        if spec.delay is None:
            dl = np.full(a.shape, lat_fixed_ms / 1e3); bw = np.full(a.shape, 10e9 / 8); sw = np.ones((len(order), S - 2))
        else:
            dl = spec.delay[a, b] / 1e3 + lat_fixed_ms / 1e3
            bw = spec.bw[a, b] * 1e9 / 8
            sw = share_weight(spec, order)
        P = np.maximum(c.max(), (A * np.maximum(1 / bw, 2 * dl / w)).max(axis=1))
        if S > 2:
            din, dout, bin_, bout, cm = dl[:, :-1], dl[:, 1:], bw[:, :-1], bw[:, 1:], c[1:-1]
        if A > w:
            P = np.maximum(P, np.maximum(2 * dl[:, 0] + (A - w) / bw[:, 0], 2 * dl[:, -1] + max(0.0, A - w - NF) / bw[:, -1]))
            if S > 2:
                q = sw * np.maximum(0.0, w - 2 * dout * bout) / bout
                mids = cm + 2 * din + max(0.0, A - w - NF) / bin_ + 2 * dout + (A - w) / bout + q
                P = np.maximum(P, mids.max(axis=1))
        elif S > 2:
            mids = np.maximum((2 * dout + cm + max(0.0, 2 * A - w) / bout) / 2,
                              (2 * din + 2 * dout + cm + max(0.0, 4 * A - 2 * w - NF) / bout) / 3)
            shc = (2 * dout + cm + max(0.0, 3 * A - w - NF) / bout) / 2
            mids = np.maximum(mids, mids + sw * np.maximum(0.0, shc - mids))
            P = np.maximum(P, mids.max(axis=1))
        out.append(float(((M - 1) * P + c.sum() + fill_k * dl.sum(axis=1)).max()))
    return out[0], out[1]


def predict(theta, spec):
    orig = SS._pipe_v31
    SS._pipe_v31 = pipe
    try:
        return SS.predict(theta, spec)
    finally:
        SS._pipe_v31 = orig


def candidate(mode, eps=0.1):
    """harness candidate (theta = 13-entry v3.1 layout; extra slots sock_buf_mb, fill_k frozen as make31)."""
    def pb(theta, spec):
        MODE["mode"], MODE["eps"] = mode, eps
        th = list(theta[:10]) + [0.0] + list(theta[10:12])
        orig = SS._pipe_v31
        SS._pipe_v31 = pipe
        try:
            return SS.predict_breakdown(th, spec)
        finally:
            SS._pipe_v31 = orig
            MODE["mode"] = "exact"
    return dict(name=f"share {mode}" + (f" eps {eps}" if mode == "soft" else ""), pb=pb,
                extra=[("sock_buf_mb", 4.5, 2.0, 8.0), ("fill_k", 14.0, 0.0, 40.0)], frozen=[10, 11], net_idx=[5, 7, 8, 9])
