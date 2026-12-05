#!/bin/bash
# Round 8: score the four programs under the deployment variant (output/sim_v31_deploy caches) and the policy agent's
# program (copy r8_policy_opt_v2.py) also under v3.1, with score_ver.py (3 workers) -> sim/scratch/r8_scores/.
cd /home/yeomjy/dist2026/team07_wt/simv3
PY=skydiscover/.venv/bin/python
D=sim/scratch/r8_scores
mkdir -p $D
declare -A P=([agent_cc]=adrs/dtfm_placement/output/agent_cc/best_program.py [adaevolve]=adrs/dtfm_placement/output/main_adaevolve_100/best/best_program.py [evox]=adrs/dtfm_placement/output/main_evox_100/best/best_program.py [policy_opt_v2]=sim/scratch/r8_policy_opt_v2.py)
run() {  # name split ver
  echo "== $1 $2 $3 $(date +%T)"
  taskset -c 9-11 $PY sim/scratch/score_ver.py ${P[$1]} $2 $3 3 $D/${1}_${2}_${3}.json > $D/${1}_${2}_${3}.txt 2>&1
  grep combined_score $D/${1}_${2}_${3}.txt
}
for split in train heldout; do run policy_opt_v2 $split v31; done
for name in agent_cc evox adaevolve policy_opt_v2; do
  for split in train heldout; do run $name $split v31_deploy; done
done
echo "== done $(date +%T)"
