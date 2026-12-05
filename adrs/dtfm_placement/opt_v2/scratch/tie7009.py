import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import exact_milp as E, topologies as T
nm = sys.argv[1]; n = int(nm[1:].split("_")[0]); sd = int(nm.split("_s")[1]); topo = T.make_topology(n, sd)
k, cnt, members, pipe, tdp = E.tables(topo); pp = topo["pp"]
GRAD = 2 * 12 * 2048 ** 2 * 24 / pp
def lt(i, j, size):
    lat = topo["delay_ms"][i][j] / 1e3; bw = topo["bandwidth_gbps"][i][j] * 1e9 / 8
    bw = min(bw, 10e6 / (2 * lat)); return lat + size / bw
for e in range(3):
    for r in range(k):
        for h in range(k):
            v = tdp[e][r][h]
            if 19.0 < v < 20.5:
                i = members[r][0]; j = members[h][0] if r != h else members[r][1]
                w = {0: 1.0, 1: 1.2, 2: 1.0}[e]
                print(e, r, h, "true %.3f" % v, "model(ef=.2) %.4f" % lt(i, j, GRAD * w), "lat", topo["delay_ms"][i][j], "bw", topo["bandwidth_gbps"][i][j])
