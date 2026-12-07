"""Add the topologies of the diverse set that are missing from reference.json and baselines.json.

  DTFM_TOPOLOGY_SET=diverse skydiscover/.venv/bin/python adrs/dtfm_placement/repro/add_diverse_refs.py [workers]

Existing entries are kept as they are. The original DT-FM GA takes about 20 minutes on one N = 128 topology.
"""
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import baselines as BL  # noqa: E402
import reference as REF  # noqa: E402
import topologies as T  # noqa: E402

BUILDERS = {REF.CACHE: REF.reference_for, BL.CACHE: BL.baselines_for}


def build_one(job):
    cache, topo = job
    return cache, BUILDERS[cache](topo)


if __name__ == "__main__":
    topos = [t for split in ("train", "heldout") for t in T.topology_set(split)[0]]
    cached = {cache: json.load(open(cache)) for cache in BUILDERS}
    jobs = [(cache, t) for cache in BUILDERS for t in topos if t["name"] not in cached[cache]]
    jobs.sort(key=lambda job: -job[1]["n"])            # largest first
    print(f"{len(jobs)} missing entries", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        # write after every result, so an interrupted run keeps what it finished
        for cache, (name, entry) in pool.imap_unordered(build_one, jobs, chunksize=1):
            cached[cache] = dict(json.load(open(cache)), **{name: entry})
            json.dump(cached[cache], open(cache, "w"), indent=1)
