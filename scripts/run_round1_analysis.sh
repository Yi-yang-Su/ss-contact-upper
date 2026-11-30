#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${1:-./research}"
BOOTSTRAP_REPETITIONS="${BOOTSTRAP_REPETITIONS:-1000}"
REFERENCE_CUTOFF="${REFERENCE_CUTOFF:-2022-12-31}"
RESUME_ARGS=()
if [[ "${NO_RESUME:-0}" == "1" ]]; then
  RESUME_ARGS+=(--no-resume)
fi
if [[ "${QUIET:-0}" == "1" ]]; then
  RESUME_ARGS+=(--quiet)
fi

if command -v conda >/dev/null 2>&1; then
  exec conda run --no-capture-output -n ss_upper_limit python "$PROJECT_ROOT/scripts/run_round1_analysis.py" \
    --project-root "$PROJECT_ROOT" \
    --bootstrap-repetitions "$BOOTSTRAP_REPETITIONS" \
    --reference-cutoff "$REFERENCE_CUTOFF" "${RESUME_ARGS[@]}"
fi

exec python "$PROJECT_ROOT/scripts/run_round1_analysis.py" \
  --project-root "$PROJECT_ROOT" \
  --bootstrap-repetitions "$BOOTSTRAP_REPETITIONS" \
  --reference-cutoff "$REFERENCE_CUTOFF" "${RESUME_ARGS[@]}"
