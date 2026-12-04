#!/usr/bin/env bash
# One SkyDiscover run for opt_v2: evolve a seed program, scored by opt_v2/evo_evaluator.py (closeness to the exact
# simulator optimum on a fixed tuning subset). Adapted from repro/run_skydiscover.sh.
#
#   adrs/dtfm_placement/opt_v2/run_evo.sh <search> <iterations> <seed_program.py> <tag>
#     -> adrs/dtfm_placement/output/opt_v2/evo_<tag>/  (+ .log); prints wall time and OpenRouter spend.
# Environment: OPENROUTER_COURSE_PROJECT_KEY (never printed), EVO_WORKERS (default 4: processes per evaluation),
#   CFG (default opt_v2/config_evo.yaml), EVO_SUBSET=hard (evaluate on the 43 tuning topologies with >= 7 regions).
set -euo pipefail
SEARCH=${1:?usage}; ITERS=${2:?usage}; SEED=$(realpath "${3:?usage}"); TAG=${4:?usage}
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
TASK=$ROOT/adrs/dtfm_placement
CFG=${CFG:-$TASK/opt_v2/config_evo.yaml}
OUT=$TASK/output/opt_v2/evo_$TAG
[ -e "$OUT" ] && { echo "refusing to overwrite $OUT" >&2; exit 1; }
: "${OPENROUTER_COURSE_PROJECT_KEY:?export OPENROUTER_COURSE_PROJECT_KEY first}"
export OPENAI_API_KEY="$OPENROUTER_COURSE_PROJECT_KEY"
unset OPENAI_API_BASE OPENAI_BASE_URL
export EVO_WORKERS=${EVO_WORKERS:-4}
usage() {
  curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $OPENROUTER_COURSE_PROJECT_KEY" |
    python3 -c "import json,sys; print(json.load(sys.stdin)['data']['usage'])"
}
U0=$(usage); T0=$(date +%s)
echo "=== $SEARCH x$ITERS seed=$SEED start $(date -Is) usage_before=$U0"
mkdir -p "$TASK/output/opt_v2"
cd "$ROOT/skydiscover"
RC=0
.venv/bin/skydiscover optimize "$SEED" "$TASK/opt_v2/evo_evaluator.py" -c "$CFG" -s "$SEARCH" -i "$ITERS" \
  -o "$OUT" > "$OUT.log" 2>&1 || RC=$?
sleep 20
U1=$(usage)
echo "=== done rc=$RC wall_s=$(( $(date +%s) - T0 )) usage_after=$U1 spent=$(python3 -c "print(round($U1 - $U0, 4))")"
exit $RC
