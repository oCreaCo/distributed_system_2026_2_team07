#!/bin/bash
# Round 2: score the three programs under v3 and v2 (score_ver.py, 3 workers), then the official CLI for v3, then reopt.
cd /home/yeomjy/dist2026/team07_wt/simv3
PY=skydiscover/.venv/bin/python
D=sim/scratch/r2_scores
declare -A P=([agent_cc]=adrs/dtfm_placement/output/agent_cc/best_program.py [adaevolve]=adrs/dtfm_placement/output/main_adaevolve_100/best/best_program.py [evox]=adrs/dtfm_placement/output/main_evox_100/best/best_program.py)
for name in agent_cc evox adaevolve; do
  for split in train heldout; do
    for ver in v3 v2; do
      echo "== $name $split $ver $(date +%T)"
      taskset -c 9-11 $PY sim/scratch/score_ver.py ${P[$name]} $split $ver 3 $D/${name}_${split}_${ver}.json > $D/${name}_${split}_${ver}.txt 2>&1
      grep combined_score $D/${name}_${split}_${ver}.txt
    done
  done
done
for name in agent_cc evox adaevolve; do
  for split in train heldout; do
    echo "== CLI $name $split v3 $(date +%T)"
    (cd adrs/dtfm_placement && taskset -c 9-11 ../../$PY evaluator.py ../../${P[$name]} $split) > $D/${name}_${split}_v3_cli.txt 2>&1
    grep -E "combined_score|FAILED|INVALID" $D/${name}_${split}_v3_cli.txt
  done
done
echo "== reopt $(date +%T)"
(cd sim/scratch && taskset -c 9-11 ../../$PY r2_reopt.py 3) > $D/reopt.txt 2>&1
echo "== done $(date +%T)"
