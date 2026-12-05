"""Run a program on topologies with 3 copies sharing one core (heavy load); print sim / optimum per copy."""
import sys, os, subprocess, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE))); sys.path.insert(0, os.path.dirname(HERE))
import optima
opt = optima.load()
prog, core = sys.argv[1], sys.argv[2]
PY = os.path.join(HERE, "../../../../skydiscover/.venv/bin/python")
for nm in sys.argv[3:]:
    ps = [subprocess.Popen(["taskset", "-c", core, PY, os.path.join(HERE, "hang.py"), prog, nm, "40"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(int(os.environ.get("COPIES", "3")))]
    outs = [p.communicate()[0] for p in ps]
    vals = []
    for o in outs:
        line = [l for l in o.splitlines() if l.startswith("ok ")]
        vals.append(round(float(line[0].split()[1]) / opt[nm]["opt"], 4) if line else o[-300:])
    print(nm, vals, flush=True)
