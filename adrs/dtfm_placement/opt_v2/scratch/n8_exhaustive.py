"""Exhaustive N8 optimum (all 8! placements under the simulator) for the round-3 test seeds 9000-9019."""
import itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "output", "opt_v2", "test_r3", "n8_exhaustive.json")

def one(seed):
    os.environ["OMP_NUM_THREADS"] = "1"
    import reference as REF, topologies as T
    topo = T.make_topology(8, seed); theta = REF.load_theta()
    best = min((REF.predict(theta, topo, list(p)), p) for p in itertools.permutations(range(8)))
    return f"N8_s{seed}", best[0]

if __name__ == "__main__":
    res = {}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as ex:
        for nm, v in ex.map(one, range(9000, 9020)):
            res[nm] = v; print(nm, v, flush=True)
    json.dump(res, open(OUT, "w"), indent=0)
