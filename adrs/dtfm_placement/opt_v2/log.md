# opt_v2: closing the gap to the simulator-v2 exact optimum

**Round 3 summary (2026-12-05, 10:15-).** Final `opt_v2/best_program.py` = round-2 algorithm, rewritten for
readability (behaviour-identical under a deterministic clock on 25 topologies) plus robustness fixes: the round-2
program hung (> 60 s) on every input with >= 32 link classes and crashed at pp = 1; now 0 problems on 65 stress cases.
Feasibility checks are budgeted in CPU time and, under CPU contention, the surrogate SA hands time to the exact
staircase. 2x load tuning runs: without this change 1-2 misses per run (N64 7008 +0.08 to +1.9%, once N128 7000
+22%), with it 0 and 1 (7008 +0.08%); no change at 1x load (0 of 220 off). Fresh test (seeds 9000-9019 x N8-N128, 100 topologies, touched
once): final 1.0000 on every N (0 of 100 off; r1 N64 / N128 1.0097 / 1.0093, agent_cc 1.0002-1.0140). Official
evaluator unchanged: 1.27476 / 1.32109. No LLM spend. Details: "Round 3" at the end.

**Round 2 summary (2026-12-05, 07:50-).** Final candidate `opt_v2/best_program.py` (round-1 program kept as
`best_program_r1.py`). New test set (seeds 8000-8009, touched once), sim / best known optimum, geomean:
final **1.0000 / 1.0000 / 1.0000 / 1.0000** (N16/32/64/128, 0 of 40 off) vs r1 1.0000 / 1.0000 / 1.0031 / 1.0038 and
agent_cc 1.0040 / 1.0004 / 1.0078 / 1.0198 (same run). Tuning (220 topologies incl. N8, wall clock, 8 workers): 0 off
(r1: 24 of the 200 without N8). Dev (N64 6000-6019) vs agent_cc: 1.0143 (r1 1.0082 in the same session). Official evaluator: train
1.27476 / held-out 1.32109 (r1 1.27026 / 1.31441). Key change: an exact pure-Python (C, D) feasibility solver (DFS over
hub rows + LP relaxation by column generation + Farkas nogoods + exact walk-usage multiset sum), and a link model
fitted to cost_fn (near-tie link ordering was the other half of the gap). No LLM spend this round ($0.00).
Details: "Round 2" section at the end.

## Round 1 (2026-12-05, until 07:50)

Worktree `team07_wt/policy`, branch `policy-improve-v2`. Contract unchanged (see `../config.yaml`, `../initial_program.py`).

**Summary (round 1).** Final candidate `opt_v2/best_program.py` (now `best_program_r1.py`). Final test (seeds 5000-5004), sim / exact optimum:
N16 1.0000, N32 1.0000, N64 1.0143, N128 1.0020 (agent_cc in the same run: 1.0015 / 1.0107 / 1.0228 / 1.0011).
Official evaluator: train 1.27026 / held-out 1.31441 (agent_cc rerun 1.26943 / 1.30795). Dev (N64, 6000-6019):
1.0085 vs agent_cc, 7 better / 0 worse. Changes vs agent_cc: separate first/last-stage gradient hypotheses fitted from
cost_fn, and a pure-Python exact-style (C, D) staircase (column-count DFS + LNS repair) in an extra 6 s window.
Remaining gap: k = 8 N64 topologies, where the right hub row is the bottleneck. OpenRouter spend this round: $1.86.

## Files

- `best_program_r1.py` (was `best_program.py` in round 1): round-1 candidate (= `output/opt_v2/final_r1/opt_v2_r1.py`).
- `prog_a.py` ... `prog_h.py`: the intermediate versions in the registry; `agent_cc_ref.py`: copy of the baseline.
- `optima.py` (MILP optima cache), `tune_eval.py` (tuning-set scoring vs optima), `evo_evaluator.py`,
  `config_evo.yaml`, `config_evo_evox.yaml`, `run_evo.sh` (SkyDiscover runs), `scratch/` (prototypes, see below).
- Outputs (gitignored): `output/opt_v2/` (optima.json, tune_runs.json, tune_*.txt, evo_* runs, dev_eval_*.txt,
  final_r1/).

## Setup (data splits)

- **Tuning set**: seeds 7000-7059. Exact optima from `exact_milp.py` cached in `output/opt_v2/optima.json` by
  `opt_v2/optima.py`: N16 and N128 seeds 7000-7019, N32 and N64 seeds 7000-7059 (160 topologies, used for all numbers
  below). Added after the final test for the next round: N16 and N128 seeds 7020-7039 (cache now 200 entries; N128
  7021, 7032, 7033, 7035, 7037 have MILP timeouts).
  MILP timeouts make the "optimum" an upper bound: N64 7013 (2), 7043 (1), 7059 (1); N128 7000 (7), 7003, 7005 (2),
  7006 (3), 7010, 7015 (3), 7017, 7019. On these a program can beat the "optimum" (ratio < 1).
- `opt_v2/tune_eval.py`: runs programs (2000 calls, 30 s, 8 workers) and prints per-N geomean sim/opt.
  Runs are cached per program hash in `output/opt_v2/tune_runs.json`. The agent_cc copy is `opt_v2/agent_cc_ref.py`.
- **Dev set** (6000-6019, `dev_eval.py`) and **final test** (5000-5004): see the end of this log.

## Registry of attempts

Numbers: geomean sim(program)/sim(optimum) on the tuning set (1.0 = optimal), "off" = topologies > 0.05% above the
optimum. All runs with 8 workers on the 12-core machine (another agent used <= 3 cores). agent_cc is wall-clock
limited, so single topologies move by a few % between runs; compare geomeans, not single seeds.

| # | approach | data | N16 | N32 | N64 | N128 | verdict |
|---|---|---|---|---|---|---|---|
| 0 | agent_cc (baseline, `agent_cc_ref.py`) | tuning 160 | 1.0010 (2/20) | 1.0018 (6/60) | 1.0081 (18/60) | 1.0087 (3/20) | reference |
| A | `prog_a.py`: agent_cc + first/last stage gradient factors as separate hypotheses ((0,0), (0.5,0), (0,0.5) in the threshold search) and a 7x7 grid (ef, el) in the surrogate fit | tuning 160 | 1.0003 (2/20) | 1.0019 (6/60) | 1.0058 (15/60) | 1.0071 (2/20) | small gain. Fit picks ef = 0.4 (PP8), 0.2 (PP4), el = 0 (true v2: ef 0.42 / 0.21, el 0.028 / 0.014) |
| B | `prog_b.py`: A + exact-style DFS feasibility (column counts + Hall) staircase inserted *before* the surrogate SA, up to 0.5 x time cap | tuning 160 | 1.0003 | 1.0006 (4/60) | 1.0081 (17/60) | 1.0274 (9/20) | DFS finds some optima (N32 7008, N64 7005/7008/7032) but steals time from the SA: N128 much worse |
| C | `prog_c.py`: A + the DFS staircase as an extra 6 s phase *after* the surrogate SA (agent_cc phases unchanged), rows generated by moving along allowed pairs, count-aware future Hall check, bisection for the smallest feasible C below the SA's | tuning 160 | 1.0003 (2/20) | 1.0006 (4/60) | 1.0035 (12/60) | 1.0071 (2/20) | best so far; max time 23.3 s with 8 workers (agent_cc 18.8 s). 12 s DFS instead of 6 s: no better, up to 28.7 s (rejected) |
| D | `prog_d.py`: C + LNS repair (`lns_repair`) as fallback inside the staircase (at each C: DFS, else repair the best grid meeting C; same in the D bisection) | tuning 160, 6 workers, evolution running | 1.0003 (2/20) | 1.0003 (4/60) | 1.0033 (11/60) | 1.0031 (2/20) | small gain over C (the N128 difference is mostly seed 7000 noise) |
| E | `prog_e.py`: D with "descend one D step at a time" instead of bisection | 8 N64 seeds | | | no change on the 8 | | rejected (ends the DFS window early) |
| F | `prog_f.py`: D with surrogate SA ending at 0.55 instead of 0.75 of the cap and a 10 s DFS window | N32+N64, 6 workers | | 1.0003 | 1.0048 | | worse: the surrogate SA phase matters more than extra DFS time |
| G | `prog_g.py`: D + DFS value ordering by smallest gradient link to the hub (idea taken from the opt_v2 AdaEvolve run, iteration 8) | N32+N64, 6 workers | | 1.0006 | 1.0032 | | same as D within noise |
| H | `prog_h.py`: G + "focus": the rest of the DFS window tries a smaller D at the best grid's C (DFS, then repair) | tuning 160, 6 workers, evolution running | 1.0003 (2/20) | 1.0006 (4/60) | 1.0039 (13/60) | 1.0001 (1/20) | N64 7000 solved in a single run but not in this one (noise); N128 max time 25.6 s because the refine phase ran to time_cap + DFS time -> hard cap added |
| best | `best_program.py` = H + hard cap 24 s on the DFS window and the refine phase, docstring | tuning 160, 6 workers, evolution running | 1.0003 (2/20) | 1.0003 (4/60) | 1.0026 (12/60) | 1.0001 (1/20) | final candidate of round 1; max time 24.0 s (N128) |

## Offline studies (scratch/)

- `scratch/cd_analysis.py`: (C, D) of a program's grid vs the optimum's. agent_cc misses on the tuning set are mostly
  "same C, larger D" (search failure at the DP threshold), a few are "optimum has smaller C, larger D"
  (N64 7005, N128 7000: the SA never found the smaller pipeline threshold).
- `scratch/feas_dfs*.py`, `test_feas.py`, `test_restart.py`: pure-Python feasibility for (C, D) on the column-count
  representation (row 0 = hub; non-hub rows interchangeable, so a column = (hub class, count vector)).
  - v1 (count enumeration + Hall between consecutive columns + per-class future check): finds the MILP optimum's
    (C*, D*) in < 5 s on 10/15 non-trivial N64 seeds; proving infeasibility one D step lower mostly times out.
  - v3 randomized restarts (0.2 s each): finds 5/8 hard N64 cases within 4 s; the k = 8 ones (7008, 7014, 7016)
    not within 10 s.
  - v4 count-aware future Hall check (zeta transform over class subsets), v5 column generation by moving rows
    along allowed pairs (Hall-feasible by construction): same coverage; k = 8 still out of reach because column 0
    alone has ~27k (hub, counts) options with an expensive check each.
- `scratch/lns.py`, `test_lns.py`: large-neighbourhood repair (free <= 4-6 rows incl. all violating ones, sometimes
  the hub row; refill them exactly with the same classes by the column-count DFS; kept rows restrict the hub).
  Started from prog_c's own grid, target = optimum's D at the same C: solves N64 7040 (k = 7) in 0.02 s, but none
  of the six k = 8 cases (7008, 7016, 7043, 7048, 7058, 7059) in 10 s, with 4 or 6 freed rows.
  Their optima use "bridge" hub classes that are within D of both clusters (e.g. 7058: hubs 3/6/7), which needs
  the hub row and most rows to change together.
- `scratch/order_check.py`: the program's link model (10 MB window, no DP efficiency) orders gradient links
  differently from the simulator for 0.3% of link pairs, pipeline links 0.1%. Not pursued.
- `scratch/test_dir.py`: DFS restarts on the mirrored problem (columns filled from the last stage): worse
  (N64 7000 no longer found in 20 s; k = 8 still none).
- `scratch/hubrank.py`: rank of the optimum's hub row under a coverage score (sum over columns of
  log(1 + classes' GPUs within D of the hub)), beam 2000: never in the beam for the 7 hard N64 seeds. A "fix the hub
  row first, then a cheap DFS" decomposition would need a better hub-row prior.

## LLM evolution (SkyDiscover)

| run | setup | iterations | result | spend |
|---|---|---|---|---|
| `output/opt_v2/evo_adaevolve40_c` | AdaEvolve, deepseek/deepseek-v4.1-flash, seed = prog_c, `opt_v2/evo_evaluator.py` (geomean opt/sim on 28 tuning topologies: N16 7004-7007, N32 7040-7047, N64 7040-7051, N128 7000-7003; 5 workers), `opt_v2/config_evo.yaml`, `opt_v2/run_evo.sh` | 21 of 40 (stopped at 06:01 to free the CPU for the final checks; best unchanged since iteration 8) | seed 0.9958, best 0.9985 (iteration 8). The difference is within run-to-run noise (seed's N128 0.985 came from one seed swinging). Iteration 8's idea (DFS value ordering by the smallest gradient link to the hub) was ported by hand into prog_g; no measurable effect | $1.03 (usage 9.387 -> 10.420) |
| `output/opt_v2/evo_evox60_hard` | EvoX (share_llm), deepseek/deepseek-v4.1-flash, seed = `best_program.py`, `EVO_SUBSET=hard` (all 43 tuning topologies with >= 7 regions; 8 workers), `opt_v2/config_evo_evox.yaml` (system message adds the hub-row finding) | 17 of 60 (stopped at 07:50: no program beat the seed) | seed 0.9968 on the hard subset; best child 0.9966; one child failed every topology (0.01) | $0.82 (usage 10.420 -> 11.244) |

**OpenRouter spend this round: $1.86** (usage 9.387 -> 11.244; cap $45).

Iteration 8's program on the full tuning set (8 workers, after the run): N16 1.0003, N32 1.0006, N64 1.0038, N128 1.0001,
i.e. the same as its seed's family (prog_c/d) within noise.

Selection noise is the main problem for evolution here: a candidate's score moves by ~0.3% between runs (wall-clock
limited search), which is larger than the improvements left. A next run should evaluate each candidate on more
topologies, or twice, or use a fixed-work (non-wall-clock) evaluation mode.

## Dev set (seeds 6000-6019, N64, `dev_eval.py`, 8 workers, baseline agent_cc recomputed in the same call)

best_program.py: dev_score_vs_baseline **1.00851**, better 7 / worse 0 of 20, max time 23.1 s
(6001 +4.2%, 6006 +6.4%, 6016 +2.8%, 6002 +1.5%, 6015 +1.4%). Output: `output/opt_v2/dev_eval_best_program.txt`.

## Final test (touched once, 06:04-06:45; seeds 5000-5004, N16-N128)

`generalization.py --programs opt_v2=output/opt_v2/final_r1/opt_v2_r1.py agent_cc=output/agent_cc/best_program.py
--workers 9` then `exact_gap.py` (outputs in `output/opt_v2/final_r1/`: `gen.json/.txt`, `gap.json/.txt`).
`opt_v2_r1.py` is a byte copy of `opt_v2/best_program.py`. agent_cc was re-run in the same call (same load).

| sim / exact optimum (geomean) | N16 | N32 | N64 | N128 |
|---|---|---|---|---|
| opt_v2 round 1 | **1.0000** | **1.0000** | **1.0143** | 1.0020 |
| agent_cc, same run | 1.0015 | 1.0107 | 1.0228 | 1.0011 |
| agent_cc, earlier v2 run (`output/exact_gap_v2.txt`) | 1.0015 | 1.0107 | 1.0257 | 1.0011 |
| ga_sim | 1.0157 | 1.0600 | 1.0655 | 1.0972 |

- Per topology: opt_v2 is optimal on 16/20 (agent_cc 12/20). Remaining misses: N64 5002 (k = 8, +4.4%; MILP had a
  timeout there, so the true gap may be larger), N64 5004 (k = 8, +2.8%, same as agent_cc), N128 5000 (+0.5%, same as
  agent_cc), N128 5003 (+0.48%, agent_cc +0.03%: the only topology where opt_v2 is worse).
- Max time per topology: opt_v2 14.8 / 18.1 / 23.2 / 24.0 s (N16/32/64/128); agent_cc 8.6 / 10.2 / 17.1 / 19.0 s.
- vs ga_sim: opt_v2 1.016 / 1.060 / 1.050 / 1.095; agent_cc 1.014 / 1.049 / 1.042 / 1.096.

Official evaluator (same session, run alone one after another, 06:41-06:45; outputs `output/opt_v2/final_r1/eval_*.txt`):

| program | train | held-out | vs_ga_sim train / held-out | max time per topology |
|---|---|---|---|---|
| opt_v2 round 1 | **1.27026** | **1.31441** | 1.0308 / 1.0538 | 23.2 s |
| agent_cc (rerun) | 1.26943 | 1.30795 | 1.0301 / 1.0487 | 15.8 s |

Train differs only at N32 (1.2916 vs 1.2883); held-out only at N64 (1.3019 vs 1.2766).

## Post-test studies (after the final test; for the next round)

- `scratch/test_fixhub.py`: with the optimum's hub row *given*, the repair sub-solver (all non-hub rows freed,
  randomized, 1 s tries) finds a grid at (C*, D*) in 0-5 s for 6/7 hard N64 seeds (7059 not in 10 s). So for the
  k = 8 cases the hard part is choosing the hub row.
- `scratch/hubcount.py`: hub rows = walks in the C-graph within the class counts: 135k-509k per hard seed; a
  transportation (Hall) check of the remaining cells against the columns' allowed sets keeps 18k-167k (the optimum's
  always passes). `scratch/hubsample.py`: of 60 random passing hub rows, the inner solver (0.5 s) found a grid for
  1 (7016) and 0 (7059). Random hub sampling is not viable; a stronger per-hub-row test or prior is needed.
- `scratch/hubcount_ac.py`: adding arc consistency along rows (class r stays allowed in column s only if an allowed
  pipeline neighbour exists in both adjacent columns) before the transportation check prunes only ~10-40% more
  (7016 15.7k, 7059 22.1k, 7008 38.9k hub rows left).
- `scratch/hubdist.py`: the optimum's hub row differs from prog_c's in 3-8 of 8 cells on the hard seeds, so local
  hub-row moves from the program's grid are unlikely to reach it (other optimal hub rows may exist).
- `scratch/hubsearch.py`: local search over hub rows from prog_c's hub row (change 1-2 cells), score = deepest column
  the hub-fixed inner DFS reaches (2 x 0.03 s tries), at the optimum's (C*, D*): solves 7016 in 0.1 s (one cell
  changed), not 7008 / 7043 / 7058 (30 s) nor 7048 / 7059 / 7040 (10 s). The depth score is too flat.
- `scratch/lp_hub.py` (offline, scipy): LP relaxation of the feasibility MILP at (C*, D*) with 10 random objectives,
  hub row = best walk under sum log x[0, s, h], then the hub-fixed inner DFS (1 s): 0/6 hard seeds. The plain LP
  relaxation carries no useful hub-row signal (HiGHS's strength here is branching/cuts, not the root LP), so an
  LP-guided pure-Python approach is unlikely to pay off.
- Ideas left: an outer search over hub rows scored by a graded inner result (e.g. the DFS depth reached, or the
  violation count of a quick inner repair with the hub fixed); symmetry-aware CP/SAT-style search with nogood
  learning on hub prefixes.

## Blocked / open / untried (for the next round)

- **k = 8 N64 instances** (and some k = 7): the optimum's (C*, D*) is feasible but neither the column-count DFS
  (with restarts), nor LNS repair, nor the old violation SA finds a grid there in ~10 s. They carry most of the
  remaining N64 gap (tuning 7008 +4-6%, 7048 +1.8%, 7043 +1%, 7058 +0.6-1.5%; final test N64 5002/5004 were of this
  type for agent_cc). Ideas not tried: (a) a stronger propagation in the DFS (e.g. a max-flow check of the whole
  remaining layered problem instead of the per-class Hall relaxation); (b) DFS over "row types" (walks) with
  usage-vector DP for a fixed hub row, with a better hub-row prior than `hubrank.py`'s; (c) a hand-written small
  LP/flow relaxation to order branches; (d) caching across thresholds (a grid found at (C, D) seeds the next D).
- **Run-to-run noise** (wall-clock-limited phases): single topologies swing by up to 5% between runs (e.g. N64 7000,
  7048; N128 7000). Comparing candidates needs repeated runs or larger sets; the LLM evolution's selection was
  dominated by this noise.
- **Time**: the candidate uses up to ~24 s (agent_cc ~19 s) of the 30 s limit. Not observed to exceed 24.0 s in the
  tuning runs (6-9 parallel processes); the official evaluator runs 14 processes at once.
- **Link-model mismatch** (program's 10 MB window, no DP efficiency): 0.3% of gradient-link pairs ordered
  differently from the simulator; could be learned from cost_fn probes (not tried).
- **Simulator v3** (other worktree) will add a hop-latency-sum term, which breaks the (C, D) structure that both the
  MILP and this program rely on; the DFS/LNS machinery is still usable for feasibility, but the objective model and
  the exact baseline must be redone.

## Assumptions added in round 1

- The program keeps agent_cc's task-statement constants (8 MB activation, 300 MB gradient scale, ~10 MB TCP window)
  and assumes, as agent_cc did, that only the first and/or last stage may carry extra gradient (embedding / output
  layer). The amounts are not hard-coded: they are chosen from {0, 0.1, ..., 0.6} x 2 by least-squares fit to cost_fn
  values (it picks 0.4 / 0.2 for the first stage at PP8 / PP4 and 0 for the last; the true v2 values are 0.42 / 0.21
  for the first stage and 0.028 / 0.014 for the last). No value from sim/theta.json is embedded.
- Time: a hard stop at 24 s (phases are wall-clock limited); the contract limit is 30 s.
- MILP "optima" with timeouts are upper bounds (listed in Setup); tuning-set ratios on those can be optimistic.

---

# Round 2 (2026-12-05, 07:50-15:30)

New test set for this round: seeds 8000-8009, N16/32/64/128 (touched once at the end). Seeds 5000-5004 are spent.

## R2 registry

| # | approach | data | result | verdict |
|---|---|---|---|---|
| R2-1 | `scratch/walkdp.py`: hub row fixed -> non-hub rows are *independent* walks (column s class allowed by hub s, consecutive pairs <= C), coupled only by the class counts. Usage vectors of allowed walks (packed 8 bits/class), DFS for R of them summing to the counts left, memo of dead residuals | hard N64 (7008/16/43/48/58/59/40/14) at the optimum's (C*, D*) and hub row | finds a grid in 0.001-0.58 s on all 8 (old hub-fixed DFS: 0-5 s, 7059 never) | exact and fast per hub row; random hub rows: 0/300 feasible on 7008/7059, 1/300 on 7043 -> hub choice still needed |
| R2-2 | `scratch/hubtree.py`: DFS over hub-row prefixes, prefix pruned by the *integer* walk-usage relaxation | same, 20-30 s | 1/7 solved | inner integer check far too slow at shallow prefixes |
| R2-3 | `scratch/hubtree_lp.py` (scipy, offline measurement): same tree pruned by the LP relaxation of the walk formulation | 7008/7016/7043 | LP prune is very strong: the first leaf that passes the LP is feasible (found in 80-2064 nodes); infeasibility one D step lower proved in 1358-3242 nodes | promising -> pure-Python LP |
| R2-4 | `scratch/hubsolver.py`: pure-Python version: LP by column generation (phase-1 revised simplex, m = k+2 rows, pricing = max-weight walk DP), Farkas certificates kept as nogoods and re-checked first at later nodes, leaves solved by R2-1 (+ LP pruning inside, cache of usage vectors / dead residuals per mask sequence), special case when D does not depend on the hub | 7 hard N64 at (C*, D*) and one step below | all 7 found in 0.05-3.4 s; all 7 "one step lower" proved infeasible in 0.05-2.2 s | breakthrough: exact (C, D) feasibility in pure Python |
| R2-5 | `scratch/stair_exact.py`: full MILP-style staircase with R2-4 (true tables, 10 s per check) as an exact solver | tuning N64 7000-7059 | 58/60 at the MILP optimum on the first version; a soundness bug was found on 7025 (certificate re-check ignored the hub column when no future columns are left) and fixed | see audit |
| R2-5b | audit (`scratch/audit_solver.py`): R2-4 (5 s) vs `exact_milp.feasible` (20 s) on 1200 random (C, D) pairs, N16/32/64/128 x seeds 7000-7011 x 25 | | 0 mismatches (no "infeasible" where the MILP found a grid, every returned grid valid); 13 R2-4 timeouts (MILP: infeasible), 1 pair R2-4 proved infeasible where the MILP timed out | sound on this sample (`output/opt_v2/audit_solver.txt`) |
| R2-5c | R2-5 rerun after the fix (`output/opt_v2/stair_exact3.txt`) | tuning N64 7000-7059, N128 7000-7019, N32 7000-7019 | 99/100 at the MILP optimum (miss: N128 7013 +0.25%, one 10 s timeout). On the MILP-timeout N128 seeds 7003/7005/7010/7015/7017/7019 the pure-Python staircase had no timeout and matched, i.e. those MILP upper bounds are optimal (up to floating-point soundness of the LP certificates) | the solver is good enough to be the core of the program |
| R2-6 | `tune_eval.py --cpu`: optional harness mode where the program's `time.time()` is process CPU time (cached under `<hash>_cpu`), to cut load-dependent noise when comparing candidates | | used for all R2 tuning comparisons; final checks use wall clock | tool |
| R2-7 | `prog_i.py`: round-1 program with the DFS/LNS feasibility replaced by R2-4 (`feasible_exact` -> grid / proved infeasible / timeout; LNS repair only after a timeout); staircase keeps the D bound of the previous C step | tuning 160, `--cpu` | N16 1.0003 (2/20), N32 1.0003 (4/60), N64 1.0007 (9/60), N128 1.0001 (1/20); r1 in the same mode: 1.0003 / 1.0005 (5/60) / 1.0021 (12/60) / 1.0001 | better at N64. `prog_j.py` (SA to 0.5 of the cap, 10 s window) exposed a hang: LP-pruned leaf nodes were not counted for the time check -> fixed in the solver (`scratch/sync_solver.py` copies the solver into programs) |
| R2-8 | miss analysis (`scratch/cdcmp.py`, `tie7009.py`): the remaining misses are *model* errors, not search: the program's link model (8e6-byte activation, 10e6 window, no gradient bandwidth efficiency, 300 MB gradient for every PP, el fitted on a 0.1 grid) orders near-equal links differently from the simulator, e.g. N16 7009 (last-stage head 1.4% larger: el = 0 picks the wrong pair), N64 7032 (C order swapped between two pairs 0.3% apart) | | | |
| R2-9 | `prog_k.py`: gradient per middle stage from the task statement's model (24-layer GPT-3 XL, hidden 2048: 2 bytes x 12 h^2 x 24/pp) instead of 300 MB for every PP; `prog_l.py`: + "near-tie ensemble" (re-solve the best grid's C under 6 nearby (ef, el) hypotheses, cost_fn decides) | N16 7009/7016 | k fixes 7016, l fixes both | folded into m |
| R2-10 | `prog_m.py`: l + joint fit of the link model to the cost_fn samples by coordinate descent: (ef, el) for the nominal model, then activation size {8e6, 8 MiB} x window {9.75, 10, 10.25, 10.5} MB x gradient bandwidth efficiency {1, 0.95, 0.9}, then (ef, el) again (el grid now 0, .02, .05, .1, ...). The cost is affine in (C, D), so the residual identifies the model; pipe/tabs/pipe_vals are rebuilt from the fit before the surrogate SA and the staircase | N64 7032/7000, N16 7009, N32 7001 single runs | all at the optimum (N128 7013 still +0.25%) | tuning run below |
| R2-11 | tuning comparison, `--cpu` mode, same session (`output/opt_v2/tune_r2_cpu2.txt`) | tuning 160 | r1: 1.0003 (2/20) / 1.0005 (5/60) / 1.0021 (12/60) / 1.0001 (1/20). prog_i: 1.0003 / 1.0003 (4/60) / 1.0005 (9/60) / 1.0001. **prog_m: 1.0000 (0/20) / 1.0000 (0/60) / 1.0000 (0/60)** / N128 2 off: 7013 (solver leaf stall, fixed below) and 7006 = harness timeout (cpu-clock mode: the program used 24 s of CPU but > 30 s wall under load; unloaded run 24.6 s wall, optimal) | prog_m closes the tuning gap at N16-N64 |
| R2-12 | solver: per-leaf time cap (max(0.1, tl/20)) so one hard leaf cannot take the whole check; LP-support ordering inside the leaf multiset sum | N128 7013 staircase | 7013 now exact offline (D at 10.73 was stuck on 5 leaves; now the bisection reaches D* in 0.2 s) | `prog_n.py` = prog_m + this solver + docstring |
| R2-13 | wall-clock run r1 vs prog_n, same session, `--rerun` (`output/opt_v2/tune_r2_wall1.txt`) | N16/N128 seeds 7000-7039 | r1: N16 1.0001 (2/40), N128 1.0036 (4/40). prog_n: N16 1.0000 (0/40), N128 1.0026 (2/40): 7022 +0.22%, **7025 +10.8%** | N128 failure mode under load, see R2-14 |
| R2-14 | load study (2-3 copies on one core): prog_n on N128 7025 -> +26% (fit from 10 samples picks a wrong model; the C bisection broke on its first timeout so the staircase never tried C below the SA's; bisection steps with 1.5 s timeouts ate the window). `prog_o.py` fixes: (a) staircase in 3 passes with growing time per check (0.25 / 1 / 4 s, clipped to the window), proved-infeasible / found (C, D) kept across passes, no separate C bisection; (b) `add_samples`: at least 60 (first fit) / 100 (refit) cost_fn samples by random swaps in good grids; (c) refit before the staircase and redo the staircase if the fitted model changes (up to 3 rounds); (d) the staircase also tries pairs the surrogate rates up to 0.5% worse (`SLACK`; N128 7022 was a near-tie in the surrogate: 0.97 vs 1.03 cost units); (e) near-tie ensemble also tries el = 0 and el / 2 | 7025 / 7022 under 3x load: 7025 optimal; 7022 optimal unloaded (with SLACK) | |
| R2-15 | wall-clock, same session as R2-13 (`tune_r2_wall1.txt`) | N32/N64 seeds 7000-7059 | r1: N32 1.0003 (4/60), N64 1.0033 (14/60). prog_n: **N32 1.0000 (0/60), N64 1.0000 (0/60)** | |
| R2-16 | `prog_p.py` = prog_o with the surrogate SA ending at 0.5 (was 0.75) of time_cap and a 10 s staircase window (`SA_END`, `DFS_TIME`) | 3 copies on one core (`scratch/loadtest.py`) | prog_o under 3x load: N64 7008 +6.2%, N32 7001 +1.7%, N128 7013 +0.25%; prog_p: 7008 +1.8%, 7001 0, 7013 0; prog_p also 0 on N64 7000/7048, N128 7022/7025, 7016 one of three +1.8%, N128 7006 +0.08% | the exact staircase is worth more than SA time under load |
| R2-17 | N8 (pp 4, dp 2; scored by the official evaluator, absent from the tuning set so far): MILP optima for seeds 7000-7019 added to `optima.json` | prog_p | N8 1.0000 (0/20) | |
| R2-18 | wall-clock, 8 workers (`tune_r2_wall2.txt`) | tuning 200 (N16/N128 7000-7039, N32/N64 7000-7059) | prog_o: 1.0000 (0/40) / 1.0000 (0/60) / 1.0003 (1/60: N64 7008 +1.8%) / 1.0000 (0/40). prog_p: identical numbers (same 7008 miss) | 7008 miss = the loosest D at the optimum's C times out (a loose D has more walks: leaves harder), so the C was skipped |
| R2-19 | `prog_q.py` = prog_p + bisection also after an undecided loosest check (an undecided check moves the bisection down: tighter D is often decided faster) | 7008 unloaded: optimum found in the staircase | 3x load: 7008 +1.8%, 7016 +2.7%, 7058 0, N128 7006 0, N32 7001 +1.3% (prog_p under 3x: 1.8% / 0-1.8% / 0-0.15% / 0.08% / 0) | wall run below |
| R2-20 | integer prefix check (exact multiset sum for the relaxation at depth pp-2 / pp-3, before the leaves) | N64 7008 loose-D check (27 integer-infeasible leaves under one LP-feasible prefix, confirmed infeasible by MILP with the hub row fixed) | never pruned (the union masks of the free columns make it too weak); removed | rejected |
| R2-21 | `prog_r.py` = prog_p + after an undecided loosest check, gallop *up* from the tightest candidate D (proofs at tight D are fast) and bisect from the first grid; `prog_s.py` = r + passes 1-2 visit C in descending order (near the incumbent first) | 7008 / 7039 unloaded: optimum found in pass 0 | 2 copies per core: r and p both miss 7008 (+1.8%), 7016/7001 at optimum | wall run below |
| R2-19b | prog_q wall-clock, 8 workers (`tune_r2_wall3.txt`) | tuning 220 (incl. N8 7000-7019) | N8/16/32/128 1.0000 (0 off); N64 1.0008 (3/60: 7039 +4.4%, 7046 +0.5%, 7008 +0.2%): "undecided -> move down" wastes the window on hard small-C checks | rejected |
| R2-22 | process hygiene: my "until ! pgrep -f tune_eval.py" waiters matched themselves and never ended; killed. prog_r was edited for ~1 min while its wall run was in progress -> that run was killed and restarted (`tune_r2_wall4.txt`) | | | |
| R2-23 | wall-clock, 8 workers, r and s back to back (`tune_r2_wall4.txt`) | tuning 220 | prog_r: all 1.0000, 1 off (N64 7008 +0.22%). **prog_s: 0 off of 220** (N8 0/20, N16 0/40, N32 0/60, N64 0/60, N128 0/40; max 24.0 s) | **selected: `best_program.py` = prog_s (docstring updated)**; r1 kept as `best_program_r1.py` |

Reference in the same session (wall clock, 8 workers): r1 N16 1.0001 (2/40), N32 1.0003 (4/60), N64 1.0033 (14/60),
N128 1.0036 (4/40) (`tune_r2_wall1.txt`). N128 7000-7039 includes MILP upper bounds (timeouts); ratios there can be < 1.

## R2 dev set (seeds 6000-6019, N64, `dev_eval.py`, 8 workers, r1 then final back to back)

| program | dev_score_vs agent_cc | better / worse | max time |
|---|---|---|---|
| r1 (`best_program_r1.py`) | 1.00817 | 7 / 0 | 23.1 s |
| final (`best_program.py`) | **1.01430** | 7 / 0 | 23.4 s |

Final vs r1 per topology: better on 6001 (-4.7%), 6014 (-5.9%), 6002, 6015, 6016 (0.2-0.6%), equal elsewhere, never worse.
Outputs `output/opt_v2/dev_eval_r2_r1.txt`, `dev_eval_r2_final.txt`.

## R2 official evaluator (final candidate alone, 09:55-10:00; outputs `output/opt_v2/final_r2/eval_*.txt`)

| program | train | held-out | max time per topology |
|---|---|---|---|
| final r2 (`best_program.py` = `output/opt_v2/final_r2/opt_v2_r2.py`) | **1.27476** | **1.32109** | 23.3 s |
| r1 (round-1 run, 06:41) | 1.27026 | 1.31441 | 23.2 s |
| agent_cc (round-1 rerun) | 1.26943 | 1.30795 | 15.8 s |

Per N vs r1: train N8/N16/N32 identical (1.3096 / 1.1049 / 1.2916), N64 1.4128 vs 1.3930; held-out N8/N16/N32 identical
(1.1680 / 1.3046 / 1.5046), N64 1.3286 vs 1.3019. All gains at N64.

## R2 final test (touched once, 10:00-10:08; seeds 8000-8009 x N16/32/64/128)

`opt_v2/test_r2.py optima` (exact_milp, 8 workers), then `test_r2.py run final=... r1=... agent_cc=...` (one call,
programs back to back, 8 workers, wall clock, 30 s), `test_r2.py report`. Outputs `output/opt_v2/test_r2/`
(`optima.json`, `run_*.json`, `report.txt`). MILP timeouts (upper bounds): N64 8000 (3), 8002 (1); N128 8002, 8003,
8006 (4), 8008, 8009.

| sim / exact optimum (geomean, off = > 0.05% above) | N16 | N32 | N64 | N128 | mean / max time |
|---|---|---|---|---|---|
| **final r2** | **1.0000 (0/10)** | **1.0000 (0/10)** | **0.9989 (0/10)** | **1.0000 (0/10)** | 13.9 / 24.0 s |
| r1 | 1.0000 (0/10) | 1.0000 (0/10) | 1.0020 (1/10) | 1.0038 (2/10) | 18.8 / 24.0 s |
| agent_cc | 1.0040 (2/10) | 1.0004 (1/10) | 1.0067 (1/10) | 1.0198 (3/10) | 11.5 / 18.8 s |

N64 8002: the MILP value is not optimal (timeout); final is 1.1% below it (r1 +2.0%, agent_cc +6.9% above it).
r1's misses: N64 8002, N128 8000 (+0.35%), 8006 (+3.5%). Final is never worse than r1 or agent_cc on any topology.

Cross-check of the 7 MILP-timeout test topologies with the offline pure-Python exact staircase (`scratch/stair_exact.py`,
true tables, 20 s per check; `output/opt_v2/test_r2/stair_exact_TO.txt`): 6/7 with no timeout (proved optimal up to the
LP-certificate soundness), N128 8006 with 3 timeouts. They match the MILP values except **N64 8002: 47.416 vs the
MILP's 47.939**. With the best known value as optimum: final 1.0000 / 1.0000 / 1.0000 / 1.0000 (0 off of 40), r1
1.0000 / 1.0000 / 1.0031 / 1.0038, agent_cc 1.0040 / 1.0004 / 1.0078 / 1.0198.

## R2 files

- `best_program.py`: final round-2 candidate (= prog_s; = `output/opt_v2/final_r2/opt_v2_r2.py`). `best_program_r1.py`:
  round-1 candidate. `prog_i.py` ... `prog_s.py`: intermediate versions in the R2 registry (prog_i/j/k/l carry the
  solver before the hang fix; do not use).
- `test_r2.py`: final-test driver (optima / run / report) for seeds 8000-8009.
- `tune_eval.py`: new `--cpu` mode (program clock = process CPU time).
- `scratch/hubsolver.py` (exact solver, with debug hooks), `scratch/sync_solver.py` (copies it into a program),
  `scratch/stair_exact.py` (pure-Python exact staircase with the *true* tables: an offline second opinion to the
  MILP), `scratch/audit_solver.py` (solver vs MILP audit), `scratch/loadtest.py` (copies per core), `scratch/cdcmp.py`
  ((C, D) of a program's grid vs the optimum's), `scratch/walkdp.py`, `hubtree*.py`, `leafcheck.py` (studies).
- Outputs: `output/opt_v2/tune_r2_*.txt`, `audit_solver.txt`, `stair_exact*.txt`, `dev_eval_r2_*.txt`, `final_r2/`,
  `test_r2/`.

## R2 assumptions added (all within the contract: stdlib, no file reads, no theta values, nothing per topology)

- Gradient size of a middle stage = fp16 gradients of 24 / pp GPT-3 XL layers, 12 h^2 parameters per layer with
  h = 2048 (the task statement names the model; GPT-3 XL's width is public). Round 1 used 300 MB for every pp, which
  is right for PP8 only (PP4: 604 MB).
- The link model is fitted to cost_fn: activation size in {8e6, 8 MiB} ("8 MB"), TCP window in {9.75, 10, 10.25,
  10.5} MB ("~10 MB"), gradient bandwidth efficiency in {1, 0.95, 0.9}, extra first-stage gradient in {0, .1, ..., .6},
  extra last-stage gradient in {0, .02, .05, .1, .2, .3, .4}; selection by least-squares residual of T ~ aC + bD + c.
  The program still assumes the (C, D) bottleneck structure of simulator v2.
- Time: hard stop 24 s (as round 1); mean 13.9 s on the test set (r1 18.8 s).
- Exactness of the solver rests on floating-point LP certificates (tolerance 1e-9); audited against the MILP on 1200
  random pairs and on the tuning / test staircases (no wrong "infeasible" after the 7025 fix).

## R2 load study (informational, after the final test; `output/opt_v2/tune_r2_load2x.txt`)

16 processes on 8 cores (2x load), copies of the final and r1 programs, tuning seeds:

| 2x load | N32 7000-7039 | N64 7000-7059 | N128 7000-7039 |
|---|---|---|---|
| final | 1.0000 (0/40) | 1.0003 (1/60: 7008 +1.8%) | 1.0000 (0/40) |
| r1 | 1.0010 (4/40) | 1.0050 (17/60) | 1.0214 (6/40, up to +44%) |

The final program degrades much less under load than r1 (the exact staircase needs little CPU once the model is fitted).

## R2 tried and rejected / blocked

- Integer (multiset-sum) check of the prefix relaxation before the leaves: never prunes (R2-20).
- Hub-tree pruned by the integer relaxation at every prefix (R2-2): too slow.
- prog_q's "undecided -> move the bisection down" (R2-19): wastes the window, N64 7039 +4.4%.
- LLM evolution: not run. After R2-18 the tuning set had at most 1 miss of 220 under the official contract, so an
  LLM-driven search had nothing measurable to select on; spend $0.00 (key usage 11.244 at 10:15, unchanged since round 1).
- Remaining weakness: heavy CPU load (2-3 programs per core): N64 7008 +1.8% at 2x load; see the load study above.

## R2 next steps

- Load robustness: decide by a 2x-load tuning run whether the surrogate SA should end earlier (SA_END) or the pass
  budgets (0.25 / 1 / 4 s) should scale with the measured progress (e.g. node counts instead of wall time).
- The solver's weak spot is a loose D at a feasible C (many walks: LP-feasible but integer-infeasible leaves); a
  stronger leaf bound (e.g. per-class parity / 2-class projections of the multiset sum) would make those checks fast.
- Simulator v3 (hop-latency sum) breaks the pure (C, D) objective; the solver still answers "is there a grid with
  every pipeline link <= C and every gradient link <= D", which remains a useful subroutine.

---

# Round 3 (2026-12-05, 10:15-): adversarial audit, robustness, readable deliverable

Fresh test set: seeds 9000-9019 x N8/16/32/64/128 (100 topologies), touched once at the end (`test_r3.py`).
Seeds 5000-5004 and 8000-8009 are spent. Final program: `best_program.py` (round-2 program kept as
`best_program_r2.py`, byte-identical to the round-2 commit).

## R3 registry

| # | what | data | result | verdict |
|---|---|---|---|---|
| R3-1 | fresh-test optima: `test_r3.py optima` (MILP, 6 workers) + second opinion `scratch/stair_exact.py` (pure-Python exact staircase, true tables, 20 s per check) on all 100 + exhaustive N8 (`scratch/n8_exhaustive.py`, 8! placements) | test 9000-9019 (optima only, no program run) | MILP == staircase on all 100 (max rel. diff < 1e-9); MILP == exhaustive on all 20 N8 (4e-13). MILP timeouts on 9: staircase proves 5 of them (N64 9004, N128 9000/9004/9014/9019); N64 9017, N128 9013/9015/9018 remain upper bounds (both methods have timeouts but agree) | `output/opt_v2/test_r3/{optima.json, stair_exact.txt, n8_exhaustive.json, best_known.json}` |
| R3-2 | stress test `scratch/stress_r3.py` (65 cases: N2/N4, single region, all-equal links, two-valued links (ties everywhere), all-distinct links (k = n) symmetric and asymmetric, asymmetric region links, 10/16/32/64/all regions, near-ties, pp = 1 / dp = 1 / pp 3, 6) on the round-2 program | synthetic | **15 hangs** (alarm at 60 s; would fail the 30 s limit): every case with k >= 32 classes (two-valued, all-distinct, 32+ regions at N32-N128). Cause: tables of size 2^k (`succ_of_mask`, `popm`), the walk-usage enumeration without a time check, the first threshold loop (`ci0`) and the inner hypothesis loop without a time check (16k pipeline values x 20k SA steps), banded orders O(k^4) at k = 128. **2 crashes** at pp = 1 (`rng.sample(range(1), 2)` in the local search; outside the scored PARALLELISM table). Everything else valid, <= 24.0 s | `output/opt_v2/stress_r3_r2.txt` |
| R3-3 | latent solver bug found by reading: packed usage vectors use 8 bits per class with the top bit as underflow guard, so a class with >= 128 GPUs (only N128 with a single class) makes the solver wrongly report "infeasible" | | harmless in practice (k = 1 is trivial) but unsound | fixed: field width = max(8, bits(max count) + 1) |
| R3-4 | readability refactor `scratch/refactor_a.py`: same algorithm, clear names, header docstring in algorithm order, dead code removed (unused solver stats / random-order / hub-order parameters, dead `ci0` recomputation, duplicate surrogate functions, `fit` tuple juggling), helpers `add_scored`, `bottlenecks`, `masks_for`, `sorted_values` replace repeated blocks. Verified with `scratch/equiv.py`: deterministic fake clock (every time() call advances 0.5 ms) so a run is a pure function of the code path | tuning N8-N128 7000-7003 (20) + hard N64 7008/7016/7039/7043/7048 | **25/25 identical rank maps and call counts** vs round 2 | behaviour-preserving. Only intended numeric difference: the initial gradient seconds-per-byte table is 1/bw (via `link_tables`) instead of (lat + 1/bw) - lat (float rounding ~1e-8 relative); no effect on these 25 |
| R3-5 | `refactor_b.py` = a + robustness fixes: time checks in the `ci0` loop, the inner hypothesis loop and the banded-order construction; exact staircase only for k <= 16 (`MAX_K_EXACT`); walk-usage enumeration checks the deadline and a 300k-vector cap; field width (R3-3); pp = 1 guard in the local search | stress 65 cases | **0 problems** (max 24.0 s); all-distinct N128 now 12.6 s, 2000 calls | |
| R3-6 | `refactor_c.py` = b + feasibility checks budgeted in **process CPU time** (`past((cpu_deadline, wall_deadline))`; per-check budgets 0.25 / 1 / 4 CPU-s, the staircase window stays wall-clock) | 2x load (12 procs on 6 cores), N32/64/128 7000-7039 | b: N64 7008 +1.82%, rest 0 off; c: 7008 +1.93% | does not fix the load miss alone |
| R3-7 | diagnosis (`scratch/dbg_c.py`, 7008 unloaded vs 2 copies on one core) | | unloaded: staircase finds the optimum's (C, D) in pass 1 at t = 14.8 s. Loaded: same checks take 2x wall; the fitted model differs (el 0 vs 0.02, fewer SA samples); the decisive check (C 0.143, D 5.46) is cut by the wall end of the window at t = 21.0 s (cpu 0.07 s used) | load miss = staircase window too short in CPU terms |
| R3-8 | `refactor_d.py` = c + load-aware split: at the SA start, slowdown = wall / CPU time so far; if > 1.2 the SA window is shortened by the factor (1 - 1/min(slowdown, 3)) and the time moved to the staircase window. No effect when slowdown <= 1.2 | 2x load (16 procs on 8 cores), N32/64/128 7000-7039 | c: 7008 +1.93% (1/40 off); **d: 0 off** | |
| R3-9 | 1x load, wall clock, 8 workers, r2 then d (`tune_r3_wall1x.txt`) | tuning 220 (N8 20, N16 40, N32 60, N64 60, N128 40) | r2: 0/220 off; **d: 0/220 off**; max time 9.2 / 13.9 / 23.1 / 23.4 / 24.0 s (r2 8.4 / 13.9 / 23.1 / 23.5 / 24.0) | no regression at normal load |
| R3-10 | 2x load, 16 workers on 8 cores, r2 then d (`tune_r3_load2x_rd.txt`) | tuning 220 | r2: N64 7008 +0.08%, **N128 7000 +22.1%** (354 calls: the model-fit failure mode of R2-14), rest 0 off. d: only 7008 +0.08% | d >= r2 under load (two 2x runs: d 0 and 1 off of 120 / 220, r2 1-2 off) |
| R3-11 | `best_program.py` = d + docstring wording (AST-identical to d apart from docstrings) | official evaluator (14 processes, cores 0-7), final then r2 | final train **1.27476** / held-out **1.32109**, 0 failures, max 23.3 s; r2 same session identical (1.27476 / 1.32109) | |
| R3-12 | stress on the final program, 8 workers on 8 cores | 65 cases | 0 problems, max 24.01 s | `stress_r3_final.txt` |

## R3 fresh test (touched once, 11:13-11:25; seeds 9000-9019 x N8/16/32/64/128)

`test_r3.py run final=best_program.py r2=best_program_r2.py r1=best_program_r1.py agent_cc=agent_cc_ref.py` (one call,
programs back to back, 8 workers on cores 0-7, wall clock, 30 s), `test_r3.py report`. Outputs
`output/opt_v2/test_r3/` (`run_*.json`, `report.txt`). Reference = MILP value; it equals the pure-Python staircase on
all 100 and the exhaustive optimum on all 20 N8 (R3-1); N64 9017, N128 9013 / 9015 / 9018 are upper bounds.

| sim / optimum (geomean, off = > 0.05% above) | N8 | N16 | N32 | N64 | N128 | mean / max time |
|---|---|---|---|---|---|---|
| **final r3** | **1.0000 (0/20)** | **1.0000 (0/20)** | **1.0000 (0/20)** | **1.0000 (0/20)** | **1.0000 (0/20)** | 13.3 / 24.0 s |
| r2 | 1.0000 (0/20) | 1.0000 (0/20) | 1.0000 (0/20) | 1.0000 (0/20) | 1.0000 (0/20) | 13.5 / 24.0 s |
| r1 | 1.0000 (0/20) | 1.0000 (0/20) | 1.0000 (0/20) | 1.0097 (6/20) | 1.0093 (5/20) | 17.0 / 24.0 s |
| agent_cc | 1.0000 (0/20) | 1.0002 (2/20) | 1.0019 (1/20) | 1.0066 (4/20) | 1.0140 (5/20) | 9.6 / 19.0 s |

- final and r2 reach the reference on all 100 (on the 4 upper-bound topologies they equal it; not proved optimal).
- No program is better than final on any topology. Largest misses of the others: agent_cc N128 9013 +11.5%,
  N128 9015 +7.1%, N64 9017 +7.0%; r1 N128 9015 +9.1%, N64 9005 +5.7%, N64 9014 +5.7%.
- 0 errors, 0 timeouts for all four programs.

## R3 spend, assumptions, remaining

- OpenRouter: $0.00 this round (no LLM run: after R3-9 / R3-10 the tuning set had at most one miss of 220 at 1x or
  2x load, so there was nothing for an LLM search to select on).
- New assumptions: none about the simulator. Robustness constants: `MAX_K_EXACT = 16` (exact phase off above 16
  classes; generated topologies have <= 8 regions), `MAX_USAGE_VECTORS = 300000`, load threshold slowdown > 1.2.
- Not verified: quality (not validity) on the synthetic k > 16 inputs (no exact optimum for them); behaviour under
  > 3x load (the SA hand-over is capped at slowdown 3); pp = 1 configurations are outside the scored table and only
  checked for validity.
- The program is specific to simulator v2's (C, D) structure. Under simulator v3.1 (other branch) the simulator
  agent reports opt_v2 at 1.188 / 1.200, tied with agent_cc / EvoX and below adaevolve 1.230 / 1.304 (reported, not
  measured here).

## R3 files

- `best_program.py` (final, = `output/opt_v2/final_r3/opt_v2_r3.py`), `best_program_r2.py` (round-2 final; the
  same bytes as `scratch/r2_frozen.py`, the path used in the R3 tuning outputs).
- `test_r3.py` (fresh test driver), `scratch/stress_r3.py`, `scratch/equiv.py` (fake-clock equivalence),
  `scratch/n8_exhaustive.py`, `scratch/refactor_{a,b,c,d}.py` (R3 registry versions; d + docstrings = final),
  `scratch/dbg_c.py` (c with staircase trace prints, R3-7).
- Outputs: `output/opt_v2/test_r3/`, `final_r3/` (official evaluator, final and r2), `tune_r3_*.txt`, `stress_r3_*.txt`,
  `equiv_a*.txt`.
