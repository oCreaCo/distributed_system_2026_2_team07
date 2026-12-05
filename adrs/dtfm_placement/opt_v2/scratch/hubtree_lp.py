"""Hub-prefix DFS pruned by the LP relaxation of the walk-usage formulation (scipy, offline measurement)."""
import sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import linprog
import walkdp
B = 8

def run(k, cnt, pp, dp, Pm, Am, tl):
    R = dp - 1
    GUARD = sum(1 << (B * a + B - 1) for a in range(k)); unit = [1 << (B * a) for a in range(k)]
    fits = lambda v, c: ((c | GUARD) - v) & GUARD == GUARD
    dec = lambda v: [(v >> (B * a)) & 0xFF for a in range(k)]
    cntp = sum(cnt[a] << (B * a) for a in range(k))
    solve_exact, _ = walkdp.make(k, pp, dp, Pm, Am)
    def walk_vecs(masks, capp, start=None):
        if start is None:
            cur = {a: {unit[a]} for a in range(k) if masks[0] >> a & 1 and fits(unit[a], capp)}; it = range(1, len(masks))
        else:
            cur = {start: {0}}; it = range(len(masks))
        for s in it:
            nxt = {}
            for a, us in cur.items():
                for b in range(k):
                    if Pm[a] >> b & 1 and masks[s] >> b & 1:
                        for u in us:
                            v = u + unit[b]
                            if fits(v, capp): nxt.setdefault(b, set()).add(v)
            cur = nxt
        out = set()
        for us in cur.values(): out |= us
        return list(out)
    st = dict(nodes=0, lp_fail=0, leaf=0, t=time.time())
    H = []
    def lp_ok(U, HU, remp):
        if not U or not HU: return False
        A = np.array([dec(u) + [1, 0] for u in U] + [dec(v) + [0, 1] for v in HU], float).T
        b = np.array(dec(remp) + [R, 1], float)
        r = linprog(np.zeros(A.shape[1]), A_eq=A, b_eq=b, bounds=(0, None), method="highs")
        return r.status == 0
    def node(t, usedp):
        if time.time() - st["t"] > tl: raise TimeoutError
        st["nodes"] += 1
        remp = cntp - usedp
        masks = [Am[s][H[s]] for s in range(t + 1)]; reach = 1 << H[t]
        for s in range(t + 1, pp):
            reach = sum(1 << b for b in range(k) if any(reach >> a & 1 and Pm[a] >> b & 1 for a in range(k)))
            m = 0
            for h in range(k):
                if reach >> h & 1: m |= Am[s][h]
            masks.append(m)
        U = walk_vecs(masks, remp)
        HU = walk_vecs([(1 << k) - 1] * (pp - 1 - t), remp, H[t]) if t < pp - 1 else [0]
        if not lp_ok(U, HU, remp):
            st["lp_fail"] += 1; return None
        if t == pp - 1:
            st["leaf"] += 1
            rem = dec(remp)
            r = solve_exact(list(H), rem, 2.0)
            return r if isinstance(r, list) else None
        for b in range(k):
            if Pm[H[t]] >> b & 1 and fits(unit[b], remp):
                H.append(b); r = node(t + 1, usedp + unit[b])
                if r is not None: return r
                H.pop()
        return None
    try:
        for h in range(k):
            H[:] = [h]
            r = node(0, unit[h])
            if r is not None: return "found " + str(H), st
        return "infeasible", st
    except TimeoutError:
        return "TO", st

if __name__ == "__main__":
    import exact_milp as E, topologies as T, optima
    from cd_analysis import cd
    opt = optima.load()
    TL = float(os.environ.get("TL", "60"))
    for nm in sys.argv[1:]:
        n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
        k, cnt, members, pipe, tdp = E.tables(topo); pp, dp = topo["pp"], topo["dp"]
        C, D, _, g = cd(topo, opt[nm]["rank_map"])
        Ds = sorted({float(tdp[e][r][h]) for e in range(3) for r in range(k) for h in range(k) if tdp[e][r][h] < 1e300})
        Dlow = max([d for d in Ds if d < D * (1 - 1e-9)] or [0])
        for lab, DD in (("D*", D), ("D-1", Dlow)):
            Cx, Dx = C * (1 + 1e-12), DD * (1 + 1e-12)
            Pm = [sum(1 << b for b in range(k) if pipe[a][b] <= Cx) for a in range(k)]
            Am = [[sum(1 << r for r in range(k) if tdp[E.stage_class(s, pp)][r][h] <= Dx) for h in range(k)] for s in range(pp)]
            t = time.time(); r, st = run(k, cnt, pp, dp, Pm, Am, TL)
            st.pop("t"); print(nm, lab, r, f"{time.time()-t:.1f}s", st, flush=True)
