"""Scratch: profile the first fit (N, seed)."""
import cProfile, pstats, sys
import common as C

class Stop(Exception):
    pass

n, seed = int(sys.argv[1]), int(sys.argv[2])
topo = C.T.make_topology(n, seed)
sim = C.Sim(C.load_theta())
mod = C.load_program(C.FIT_PROG)
def hook(L):
    print("rows", len(L["row_feature_memo"]), "meas", len(L["measurements"]))
    raise Stop
mod._HOOK = hook
cProfile.run("C.run(mod, topo, sim)", "/tmp/claude-1000/s/381567955826/scratchpad/prof.out")
pstats.Stats("/tmp/claude-1000/s/381567955826/scratchpad/prof.out").sort_stats("tottime").print_stats(8)
