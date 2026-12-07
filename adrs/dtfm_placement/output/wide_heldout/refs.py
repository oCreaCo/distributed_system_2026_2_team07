"""Scratch: DT-FM GA and random references for the wide held-out set -> refs.json (resumable)."""
import json, os, sys
from multiprocessing import Pool
import topos as W
import reference as REF

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refs.json")

def one(t):
    try:
        return REF.reference_for(t)
    except Exception as e:
        return t["name"], {"error": f"{type(e).__name__}: {e}"}

if __name__ == "__main__":
    done = json.load(open(OUT)) if os.path.exists(OUT) else {}
    jobs = sorted([t for t in W.topologies() if t["name"] not in done], key=lambda t: -t["n"])
    print(len(jobs), "missing", flush=True)
    with Pool(int(sys.argv[1])) as pool:
        for name, entry in pool.imap_unordered(one, jobs, chunksize=1):
            done[name] = entry
            json.dump(done, open(OUT, "w"), indent=1)
            if "error" in entry: print(name, entry, flush=True)
