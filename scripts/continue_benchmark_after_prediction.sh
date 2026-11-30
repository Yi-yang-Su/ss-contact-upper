#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <workspace_dir> <expected_done_count> <poll_seconds>"
  exit 1
fi

WORKSPACE="$1"
EXPECTED="$2"
POLL_SECONDS="$3"
ENV_BIN="./external/conda/envs/ss_upper_limit/bin"

PRED_DIR="$WORKSPACE/outputs/phase2/predicted_structures"
LOG_DIR="$WORKSPACE/logs"
mkdir -p "$LOG_DIR"

while true; do
  DONE_COUNT="$(find "$PRED_DIR" -maxdepth 1 -name '*.done.txt' | wc -l | tr -d ' ')"
  if [[ "$DONE_COUNT" == "$EXPECTED" ]]; then
    break
  fi
  sleep "$POLL_SECONDS"
done

"$ENV_BIN/ssul" --config "$WORKSPACE/config.toml" phase2-index >"$LOG_DIR/phase2_index.log" 2>&1
"$ENV_BIN/ssul" --config "$WORKSPACE/config.toml" phase3-dssp --source af2 >"$LOG_DIR/phase3_af2.log" 2>&1
"$ENV_BIN/ssul" --config "$WORKSPACE/config.toml" phase5-evaluate >"$LOG_DIR/phase5_eval.log" 2>&1
