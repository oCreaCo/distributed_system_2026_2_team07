#!/bin/bash
# Final test set reference (seeds 10000-10019): offline SA (ref_sa.py) + the program's search with 3x time and
# other RNG seeds (ref_prog.py), merged as min. Run from opt_v31/scratch.
P=../../../../skydiscover/.venv/bin/python
PROG=../../output/opt_v31/final_program_snapshot.py
T="taskset -c 3-11"
$T $P ref_prog.py $PROG 16 10000 10019 3 101,202 9
for spec in "32 120" "64 200" "128 300"; do
  set -- $spec
  $T $P ref_sa.py $1 10000 10019 $2 9 8
  $T $P ref_prog.py $PROG $1 10000 10019 3 101,202 9
done
echo FINAL_REF_DONE
