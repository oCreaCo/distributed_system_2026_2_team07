# opt_v31: placement program for simulator v3.1

Worktree `team07_wt/optv3`, branch `policy-simv3`, 2026-12-05 from 15:10. Contract unchanged (`../config.yaml`,
`../initial_program.py`, `../evaluator.py`). No LLM / OpenRouter use.

**Summary.** Final `best_program.py`: annealing on a re-implementation of the v3.1 model structure (documented
constants) with screening (12 short runs from row / column "class-order chunk" starts) + refinement (best 3 again),
then cost_fn picks and a cost_fn swap local search spends the rest of the budget. Same run conditions, final vs
AdaEvolve (`output/main_adaevolve_100/best/best_program.py`):

| | final | AdaEvolve |
|---|---|---|
| official train combined / vs_ga_sim | **1.2568 / 1.0292** | 1.2296 / 1.0069 |
| official held-out combined / vs_ga_sim | **1.3257 / 1.0479** | 1.3037 / 1.0305 |
| v3.2 train / held-out combined (`score_ver.py ... v32`) | **1.2660 / 1.3348** (vs_ga_sim 1.0336 / 1.0348) | 1.2439 / 1.3076 (1.0155 / 1.0137) |
| fresh test 10000-10019, sim / offline reference, N16 / N32 / N64 / N128 | **1.0000 / 1.0029 / 1.0049 / 1.0182** | 1.0131 / 1.0237 / 1.0480 / 1.0511 |
| same vs union (offline reference + both programs' test runs) | 1.0000 / 1.0040 / 1.0050 / 1.0182 | 1.0131 / 1.0248 / 1.0481 / 1.0511 |
| fresh test head to head (final / AdaEvolve) | 0.9871 / 0.9797 / 0.9589 / 0.9687; never worse by > 0.05 % on any of the 80 | |
| time per topology | official mean 13.4 s, max 16.9 s; max 21.4 s (N128, stress, 3-4x load) | official max 3.0 s; 27 s on 3 N128 stress cases |

The offline reference (`scratch/final_ref.sh`: `ref_sa.py` 8 restarts x 60-300 s + the program's own search with 3x
time and 2 other RNG seeds) is not tight: the final program beat it on 4 of 80 test topologies (N32 10001 by 2.1 %).
Exact optima exist for N8 (reference.json) and 8 of the 20 N16 test topologies (`scratch/exact_small.py`); the final
program matches all 8, AdaEvolve 5. Audit: 65 stress cases 0 problems; 3x CPU load no measurable quality loss
(N32/N64 tuning topologies) and the time stays <= 21.2 s. Known weakness: random two-valued link matrices
(`twoval_N64`) are bimodal (20.1 / 22.8 / 49.1 in repeated runs; AdaEvolve 23.1). No LLM spend.

## Setup

- Exact re-implementation of v3.1 `predict` in `scratch/fastsim.py` (max rel. error vs `stepsim.predict` 2e-16 on
  random placements, N8-N64). Swapping two GPUs changes only 2 replicas and 2 stages, so moves are O(pp + dp).
- Offline reference `scratch/ref_sa.py`: multi-start SA on fastsim (unlimited cost); stored in
  `output/opt_v31/ref/ref_N<n>.json` (min over all runs, history kept).
- Exact optimum for small cases `scratch/exact_small.py`: class-level exhaustive DFS (pods of one region are
  interchangeable), row-only lower-bound pruning.
- Program runner `scratch/run_prog.py` (official `_run_candidate.run_one`: cost_fn, budget, 30 s alarm).

## Registry

Numbers: sim(program) / sim(reference), geomean; "off" = topologies > 0.05 % above the reference.
SA experiments in `scratch/sa_var.py` / `scratch/sa_prog.py` run the exact model directly (no cost_fn), program
runs use `scratch/run_prog.py` (official cost_fn, budget, alarm), 9 workers pinned to cores 3-11.

| # | idea | data | result | verdict |
|---|---|---|---|---|
| 0 | AdaEvolve (`output/main_adaevolve_100/best/best_program.py`), black-box GA + swaps with cost_fn, ~1 s | dev N32/N64 6000-6017 | N32 1.0182 (12/18 off), N64 1.0405 (15/18 off) | starting point |
| 1 | exact surrogate (v3.1 structure re-implemented in the program, constants from docs/simulator.md) + SA from random grids, GPU swaps (different classes) + replica swaps, 8 restarts x 1.5 s | dev N32 6000-6008 | 1.0091 | surrogate makes 1e5 moves/s possible; SA restarts heavy-tailed |
| 2 | SA move "swap the tails (stages s..pp-1) of two replicas" | 9 hard dev topos, 4 restarts x 2 s, mean per restart | 1.109 -> 1.035 (p 0.1) / 1.023 (p 0.3) | kept (p 0.3) |
| 3 | smoothing weight eps (1e-2, 5e-2, 0.2), power-mean soft max (p = 8, 16), hot / cold T0 | same | all within noise or worse; catastrophic traps (+20-60 %) remain | rejected |
| 4 | start from a "class-order chunk" grid: classes listed in an order (random + pairwise-swap descent on the surrogate), cut into rows of pp; SA with T0 = 0.01 x value | N64 dev 6000-6008, 13 s, 4 restarts | 1.0113 -> 1.0042-1.0051 (T0 0.005-0.01); catastrophic traps gone | kept |
| 5 | program v3 = 4 + cost_fn picks among the 4 restart results + cost_fn swap local search (ranked by surrogate) | dev N32/N64 6000-6017 | N32 1.0004 (2/18), N64 1.0034 (8/18), max 1.022 | vs AdaEvolve 1.018 / 1.041 |
| 6 | longer SA (26 s) or 8 restarts | N64 6006-6008 | 1.018 -> 1.011-1.013: time is not the limit | rejected |
| 7 | exact best replica order (8! permutations) of the program's grid | N64 6002/6006/6008/6015 | <= 0.06 % gain | the gap is not the replica order |
| 8 | DP smoothing: + ed x mean over chain links of grad/bw | N64 6006-6008 | no gain (1.017-1.019) | rejected |
| 9 | cost_fn local search with the whole budget (LS_TRIES 100 -> 2000) | official train under v3.2 | 1.2529 -> 1.2596 (v3.1 unaffected: surrogate exact) | kept: robustness to model mismatch |
| 10 | tuning set: offline reference for N32 / N64 seeds 7000-7035 (`ref_sa.py`, 6 restarts x 20 s, random + row-chunk starts) | | the program's own runs beat it on many topologies; reference afterwards = union (min) of everything run (`merge_runs.py`) | best-known reference = union |
| 11 | search-constant variants on the tuning set (36 + 36 topologies, all compared against the same union reference, `compare_runs.py`): 4 restarts (base, two RNG seeds), 6 / 3 restarts, T0 0.005 / 0.02 | tuning N32 / N64 | base 1.0032 / 1.0047 and 1.0028 / 1.0067 (seed 2); r6 1.0038 / 1.0039; r3 1.0070 / 1.0037; t02 1.0027 / 1.0066 | RNG-seed noise (~0.2 %) as large as every difference; heavy tails (max 1.03-1.11) in all |
| 12 | column-chunk starts (classes filled column by column: stage groups inside a region, the DT-FM idea) for every other restart; found by inspecting N32 7004 where the best grid has the 4 Oregon GPUs as the whole stage-0 column | tuning | col 1.0082 / 1.0072 (max 1.305: on N32 7006 a row-start run drifted into the column basin and the 2 remaining row runs also failed), col seed 2 1.0038 / 1.0056, col + 6 restarts 1.0020 / 1.0067 | alone: tails worse (fewer runs per start type) -> motivates 13 |
| 13 | screening + refinement: 12 short runs (40 % of the time; row / column starts alternate) -> best 3 distinct annealed again from T0 = 0.002 | tuning, 3 RNG seeds | 1.0030 / 1.0037, 1.0041 / 1.0046, 1.0031 / 1.0048 | same mean as base, fewer misses on N64 (13 vs 17 off) |
| 14 | + segment rotation move (rotate stages i..j of one replica by one; p = 0.1) | tuning, 2 seeds | 1.0021 / 1.0026, 1.0041 / 1.0047 | noise level |
| 15 | + half of the screening runs start 3x hotter (T0 = 0.03) | tuning, 2 seeds | 1.0032 / 1.0023, 1.0028 / 1.0044, max 1.044 (vs 1.0695 without) | kept as final (smallest tail, same mean) |
| 16 | final program (= 15, cleaned) on dev 6000-6017 | dev | N16 1.0000 (0/9), N32 1.0025 (4/18), N64 1.0034 (7/18) | AdaEvolve on the same: N32 1.0182, N64 1.0416 |

Conclusion of the tuning: the remaining gap (~0.3 % to the union of all runs, ~0.1-0.2 % to a single strong
reference) is the run-to-run variance of the annealing; no constant change moved the mean beyond the RNG-seed noise.

Exact optima: `exact_small.py` (class-level DFS with a row lower bound) solves N16 topologies with <= ~2e6 class
labelings in seconds to minutes (dev 6006-6008, test 10004/06/08/10/12/14/16/19); the SA reference equals the exact
optimum on all of them. Topologies with 4+ regions of similar size (>= 6e7 labelings) did not finish in 20 min.

### Robustness round (stress suite, `scratch/stress.py` = opt_v2's stress_r3 cases)

| # | idea | data | result | verdict |
|---|---|---|---|---|
| 17 | final candidate (15) on the 65 stress cases | stress | 0 problems (max 21.2 s), but vs the first program (1, random starts): much worse on inputs with many classes, e.g. twoval_N64 22.8 -> 49.1, distinct_sym_N128 64.7 -> 82.0, regions32_N128 58.4 -> 68.4 | cause: with 64-128 classes the class-order descent is O(k^2) full evaluations and the 12 screening runs get 0.4 s each, without memo hits |
| 18 | more than MAX_CHUNK_CLASSES = 12 classes: screening from random grids at T0 = 0.05, 4 / 6 / 8 longer runs (no hot runs) | 6 many-class stress cases, 3 workers on shared cores 0-2 | 6 runs: twoval_N64 22.9, distinct_sym_N128 65.7, regions32_N128 63.6 (4 runs: 49.1 / 67.9 / 68.4; 8 runs + 60 % share: 22.8 / 70.4 / 70.0) | kept 6 runs; region-structured inputs (<= 12 classes, all scored topologies) unchanged. twoval is bimodal (22.8 or 49.1) and very sensitive to timing |
| 19 | MAX_CHUNK_CLASSES 12 -> 16 (full stress, version 18): chunk starts were better on regions16 (N32 54.3 vs 57.0, N64 49.3 vs 56.7) | stress | | kept |
| 20 | AdaEvolve on the same stress suite | stress | final (18) is 3.7 % better in geomean over 65 cases, but AdaEvolve is 2x better on twoval_N64 / N128 (23.1 / 23.4 vs 46.4 / 51.3); AdaEvolve exceeds 26 s on 3 N128 cases | twoval: random two-valued links; random-start SA never finds rows made only of fast links |
| 21 | many-class mode starts from greedy nearest-neighbour chains (pipeline hop cost, random first GPU, row / column fill alternating) instead of random grids | 9 stress cases | twoval_N32 / N64 / N128 19.10 / 22.84 / 23.06 (AdaEvolve 22.77 / 23.09 / 23.38); other many-class cases unchanged within noise | kept |

## Final test (seeds 10000-10019, used once)

`scratch/final_ref.sh` built the reference before any program ran on these seeds (snapshot kept in
`output/opt_v31/ref_snapshot_before_test/`). Then `run_prog.py` ran the final program and AdaEvolve once each
(9 workers, cores 3-11): `output/opt_v31/test_final.txt`, `test_ada.txt`, runs in `output/opt_v31/runs/test_*.json`.
Numbers in the summary table. N128 uses PP8 x DP16 (not in `topologies.PARALLELISM`; added by `scratch/fastsim.py`
as in opt_v2's N128 tests); the program was not tuned on N128 and its gap there (1.8 %) is the largest.

## What remains untried / open

- N128-specific budget (more CPU: N128 uses ~21 s of 30 s; moves are slower with dp = 16).
- A provable lower bound beyond N8 / small-N16 exhaustive search (e.g. LP relaxation of the bottleneck structure);
  the exact DFS did not finish in 20 min for N16 with 4+ similar-size regions.
- Online calibration of the surrogate constants from cost_fn (would make the model-based search robust to other
  simulator versions; today the cost_fn local search is the only correction, worth +0.5 % under v3.2).
- Path relinking / crossover between the refinement finalists; parallel tempering.
- twoval-like inputs (no region structure, cliff-shaped costs): more greedy-chain variants or cost_fn-driven search.
