"""Wide held-out set (88 networks; run refs.py, then score.py, from this folder). Seeds start at 200 (train 0-4, held-out 100-104, gap test 5000-5004 are not reused)."""
import os
import sys
P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # adrs/dtfm_placement
sys.path.insert(0, P)
import topologies as T

# group A: (N, PP x DP) shapes that the diverse train set contains, new seeds
SEEN = [(8, (4, 2), 3), (16, (4, 4), 3), (16, (8, 2), 3), (16, (2, 8), 3),
        (24, (6, 4), 3), (24, (3, 8), 3), (24, (12, 2), 3), (32, (8, 4), 3), (32, (4, 8), 3),
        (48, (6, 8), 3), (48, (12, 4), 3), (48, (8, 6), 3), (64, (8, 8), 3), (64, (4, 16), 3),
        (96, (12, 8), 2), (96, (8, 12), 2), (96, (6, 16), 2), (128, (8, 16), 2), (128, (4, 32), 2)]
# group B: shapes (and mostly sizes) that no train set contains
UNSEEN = [(8, (2, 4), 2), (8, (8, 1), 2), (12, (3, 4), 2), (12, (6, 2), 2), (20, (4, 5), 2),
          (32, (2, 16), 2), (36, (6, 6), 2), (36, (12, 3), 2), (40, (8, 5), 2), (40, (4, 10), 2),
          (56, (8, 7), 2), (64, (2, 32), 2), (72, (12, 6), 2), (72, (6, 12), 2), (80, (8, 10), 2),
          (112, (8, 14), 2), (120, (12, 10), 2), (120, (6, 20), 2)]


def topologies():
    out, seed = [], 200
    for group, entries in (("seen", SEEN), ("unseen", UNSEEN)):
        for n, shape, count in entries:
            for _ in range(count):
                t = T.make_topology(n, seed, shape)
                t["name"] = f"N{n}_{shape[0]}x{shape[1]}_s{seed}"
                t["group"] = group
                out.append(t)
                seed += 1
    return out
