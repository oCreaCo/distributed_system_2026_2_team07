"""Scratch: CPU-contention test. For each topology, COPIES copies of the program run at once pinned to ONE core
(COPIES-fold load); prints sim/ref and wall time per copy.
python load_test.py <prog> <core> <copies> <n:seed,...>"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim as F
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(F.ROOT, "skydiscover", ".venv", "bin", "python")
prog, core, copies = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3])
for item in sys.argv[4].split(","):
    n, seed = item.split(":")
    ref = json.load(open(os.path.join(F.DT, "output/opt_v31/ref", f"ref_N{n}.json")))[f"N{n}_s{seed}"]["sim_s"]
    ps = [subprocess.Popen(["taskset", "-c", core, PY, os.path.join(HERE, "one_topo.py"), prog, n, seed],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(copies)]
    outs = [p.communicate()[0].strip().splitlines()[-1].split() for p in ps]
    print(f"N{n}_s{seed}", [(round(float(o[1]) / ref, 4), float(o[2]), o[4] if len(o) > 4 else "") if o[0] == "ok" and o[1] != "None" else o for o in outs], flush=True)
