"""Scratch: run a program on one generated topology with the official run_one (cost_fn, budget, 30 s alarm).
python one_topo.py <prog> <n> <seed>  -> prints 'ok <sim> <time> <calls> <error>'"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F
ORIG = os.getcwd(); os.chdir(F.DT)
import _run_candidate as RC, reference as REF, topologies as T
prog, n, seed = os.path.abspath(os.path.join(ORIG, sys.argv[1])), int(sys.argv[2]), int(sys.argv[3])
topo = T.make_topology(n, seed)
name, r = RC.run_one(prog, topo)
sim = REF.predict(REF.load_theta(), topo, r["rank_map"]) if r["rank_map"] else None
print("ok", sim, round(r["time_s"], 2), r["calls"], r["error"])
