#!/bin/bash
# Scratch: v2 train score of the best program each run held at each checkpoint (main repo, sim v2).
cd /home/yeomjy/dist2026/distributed_system_2026_2_team07
P=skydiscover/.venv/bin/python; O=adrs/dtfm_placement/output
echo "initial $($P adrs/dtfm_placement/evaluator.py adrs/dtfm_placement/initial_program.py train 2>/dev/null | grep -o '"combined_score": [0-9.]*')"
for run in main_adaevolve_100 main_evox_100; do
  for k in 5 10 15 20 25 30 40 50 60 70 80 90 100; do
    f=$O/$run/checkpoints/checkpoint_$k/best_program.py
    [ -f $f ] || continue
    echo "$run $k $($P adrs/dtfm_placement/evaluator.py $f train 2>/dev/null | grep -o '"combined_score": [0-9.]*')"
  done
done
