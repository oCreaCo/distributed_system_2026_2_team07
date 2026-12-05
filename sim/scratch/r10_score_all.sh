#!/bin/bash
# Round 10: score the three programs under v3.2 (output/sim_v32 caches, r10_build_v32.py)
# with score_ver.py (3 workers) -> sim/scratch/r10_scores/.
cd /home/yeomjy/dist2026/team07_wt/simv3
PY=skydiscover/.venv/bin/python
D=sim/scratch/r10_scores
mkdir -p $D
declare -A P=([agent_cc]=adrs/dtfm_placement/output/agent_cc/best_program.py [adaevolve]=adrs/dtfm_placement/output/main_adaevolve_100/best/best_program.py [evox]=adrs/dtfm_placement/output/main_evox_100/best/best_program.py)
run() {  # name split ver
  echo "== $1 $2 $3 $(date +%T)"
  taskset -c 9-11 $PY sim/scratch/score_ver.py ${P[$1]} $2 $3 3 $D/${1}_${2}_${3}.json > $D/${1}_${2}_${3}.txt 2>&1
  grep combined_score $D/${1}_${2}_${3}.txt
}
for name in agent_cc evox adaevolve; do
  for split in train heldout; do run $name $split v32; done
done
echo "== done $(date +%T)"
