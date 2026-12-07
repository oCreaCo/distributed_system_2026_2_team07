#!/bin/bash
# usage: mkvar.sh <name> <sed expr...>  -> output/opt_v31/variants/<name>.py from ../best_program.py
D=/home/yeomjy/dist2026/team07_wt/optv3/adrs/dtfm_placement
mkdir -p $D/output/opt_v31/variants
name=$1; shift
cp $D/opt_v31/best_program.py $D/output/opt_v31/variants/$name.py
for e in "$@"; do sed -i "$e" $D/output/opt_v31/variants/$name.py; done
echo $D/output/opt_v31/variants/$name.py
