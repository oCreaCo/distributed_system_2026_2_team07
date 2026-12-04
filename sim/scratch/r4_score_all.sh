#!/bin/bash
# Round 4: score the three programs under v3.1 (sim/theta.json + regenerated caches) with score_ver.py (3 workers).
cd /home/yeomjy/dist2026/team07_wt/simv3
PY=skydiscover/.venv/bin/python
D=sim/scratch/r4_scores
mkdir -p $D
declare -A P=([agent_cc]=adrs/dtfm_placement/output/agent_cc/best_program.py [adaevolve]=adrs/dtfm_placement/output/main_adaevolve_100/best/best_program.py [evox]=adrs/dtfm_placement/output/main_evox_100/best/best_program.py)
for name in agent_cc evox adaevolve; do
  for split in train heldout; do
    echo "== $name $split v31 $(date +%T)"
    taskset -c 9-11 $PY sim/scratch/score_ver.py ${P[$name]} $split v31 3 $D/${name}_${split}_v31.json > $D/${name}_${split}_v31.txt 2>&1
    grep combined_score $D/${name}_${split}_v31.txt
  done
done
echo "== done $(date +%T)"
