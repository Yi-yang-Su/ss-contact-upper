#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${1:?usage: run_round2_ceiling.sh PROJECT_ROOT PAIRS_TSV [OUTPUT_DIR]}"
PAIRS_TSV="${2:?usage: run_round2_ceiling.sh PROJECT_ROOT PAIRS_TSV [OUTPUT_DIR]}"
OUTPUT_DIR="${3:-$PROJECT_ROOT/outputs/analysis/round2}"
exec python "$PROJECT_ROOT/scripts/run_round2_ceiling.py" "$PROJECT_ROOT" --pairs "$PAIRS_TSV" --output-dir "$OUTPUT_DIR"

