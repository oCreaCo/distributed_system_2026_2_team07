"""Scratch: does an exact replica-order optimisation (brute force over row permutations) close the gap of a run?"""
import itertools, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F, topologies as T
run = json.load(open(sys.argv[1])); n = int(sys.argv[2])
for seed in map(int, sys.argv[3].split(",")):
    topo = T.make_topology(n, seed); m = F.Model(topo)
    g = m.grid_from_rank_map(run[topo["name"]]["rank_map"])
    base = m.full(g)
    best = min(m.full([g[i] for i in p]) for p in itertools.permutations(range(m.D)))
    print(topo["name"], round(base, 4), "best row order", round(best, 4))
