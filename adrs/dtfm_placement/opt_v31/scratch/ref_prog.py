"""Scratch: offline reference by running the program's own search with unlimited cost and more time.
Loads <prog> with SA_CPU / SA_WALL_END / WALL_CAP raised (x scale) and the RNG seed replaced, cost_fn = direct
stepsim predict with no budget limit. Merges min into output/opt_v31/ref/ref_N<n>.json (source 'ref_prog').
python ref_prog.py <prog> <n> <seed_lo> <seed_hi> <time_scale> <rng_seeds comma> [workers]"""
import json, os, sys, types
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F
import reference as REF, topologies as T

def job(a):
    prog, n, seed, scale, rs = a
    src = open(prog).read().replace("random.Random(12345)", f"random.Random({rs})")
    mod = types.ModuleType("p"); exec(compile(src, prog, "exec"), mod.__dict__)
    mod.SA_CPU *= scale; mod.SA_WALL_END *= scale; mod.WALL_CAP = mod.SA_WALL_END + 30
    topo = T.make_topology(n, seed); th = REF.load_theta()
    rm = mod.schedule(topo["delay_ms"], topo["bandwidth_gbps"], topo["pp"], topo["dp"],
                      lambda r: REF.predict(th, topo, r), 10 ** 7)
    return topo["name"], rs, REF.predict(th, topo, rm), rm

if __name__ == "__main__":
    prog = os.path.abspath(sys.argv[1]); n, lo, hi = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    scale = float(sys.argv[5]); rss = [int(x) for x in sys.argv[6].split(",")]
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 9
    with Pool(workers) as p:
        res = p.map(job, [(prog, n, s, scale, rs) for s in range(lo, hi + 1) for rs in rss])
    path = os.path.join(F.DT, "output/opt_v31/ref", f"ref_N{n}.json")
    ref = json.load(open(path)) if os.path.exists(path) else {}
    for name, rs, v, rm in res:
        old = ref.get(name, {}).get("sim_s")
        print(name, rs, round(v, 4), "old", old and round(old, 4), "IMPROVED" if old is None or v < old - 1e-9 else "")
        if old is None or v < old - 1e-9:
            ref[name] = {"sim_s": v, "rank_map": rm, "source": f"ref_prog x{scale} seed {rs}",
                         "history": ref.get(name, {}).get("history", [])}
    json.dump(ref, open(path, "w"), indent=0)
