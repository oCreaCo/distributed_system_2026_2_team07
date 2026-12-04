# how often does the program's link model order gradient/pipeline links differently from the simulator?
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import exact_milp as E, topologies as T
import numpy as np
def prog_link(topo, i, j, size, W=10e6):
    lat = topo["delay_ms"][i][j] / 1e3; bw = topo["bandwidth_gbps"][i][j] * 1e9 / 8
    if lat > 0: bw = min(bw, W / (2 * lat))
    return lat + size / bw
flips_d = flips_c = tot_d = tot_c = 0
for n in (32, 64):
    for sd in range(7000, 7040):
        topo = T.make_topology(n, sd); k, cnt, members, pipe, tdp = E.tables(topo)
        pp = topo["pp"]
        # program tables
        pr = np.full((k, k), np.inf); pc = np.full((k, k), np.inf)
        for a in range(k):
            for b in range(k):
                i = members[a][0]
                if a == b:
                    if cnt[a] < 2: continue
                    j = members[a][1]
                else: j = members[b][0]
                pr[a, b] = prog_link(topo, i, j, 300e6)
                pc[a, b] = max(prog_link(topo, i, j, 8e6), prog_link(topo, j, i, 8e6))
        t = tdp[0][np.isfinite(tdp[0])]; p = pr[np.isfinite(pr)]
        for x in range(len(t)):
            for y in range(len(t)):
                if t[x] < t[y] * (1 - 1e-9):
                    tot_d += 1; flips_d += p[x] > p[y] * (1 + 1e-9)
        t = pipe[np.isfinite(pipe)]; p = pc[np.isfinite(pc)]
        for x in range(len(t)):
            for y in range(len(t)):
                if t[x] < t[y] * (1 - 1e-9):
                    tot_c += 1; flips_c += p[x] > p[y] * (1 + 1e-9)
print("grad-link order flips", flips_d, "/", tot_d, " pipe-link flips", flips_c, "/", tot_c)
