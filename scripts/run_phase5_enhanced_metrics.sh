#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
CONDA_ENV=${CONDA_ENV:-ss_upper_limit}
LOG_NAME=${LOG_NAME:-phase5_enhanced_metrics.log}

usage() {
  cat <<'EOF'
Usage: scripts/run_phase5_enhanced_metrics.sh [--skip-tests] [--include-incomplete] [--dry-run]

Recompute enhanced Phase 5 metrics for existing workspaces and rebuild summary reports.

Options:
  --skip-tests          Do not run pytest before recomputing metrics.
  --include-incomplete  Run phase5-evaluate for configs even when dssp_af2_manifest.tsv is absent.
  --dry-run             Print matching workspaces without running tests, recomputing, or reports.

Environment:
  CONDA_ENV             Conda environment name. Default: ss_upper_limit.
  LOG_NAME              Per-workspace log filename. Default: phase5_enhanced_metrics.log.
EOF
}

SKIP_TESTS=0
INCLUDE_INCOMPLETE=0
DRY_RUN=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --include-incomplete)
      INCLUDE_INCOMPLETE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_python() {
  PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
    conda run -n "${CONDA_ENV}" python "$@"
}

cd "${PROJECT_ROOT}"

if [[ "${DRY_RUN}" -eq 0 && "${SKIP_TESTS}" -eq 0 ]]; then
  run_python -m pytest tests
fi

find . -maxdepth 3 -name config.toml | sort | while read -r cfg; do
  ws=$(dirname "${cfg}")
  if [[ "${INCLUDE_INCOMPLETE}" -eq 0 && ! -f "${ws}/outputs/phase3/dssp_af2_manifest.tsv" ]]; then
    continue
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "Would recompute enhanced Phase 5 metrics: ${cfg}"
    continue
  fi
  mkdir -p "${ws}/logs"
  echo "Recomputing enhanced Phase 5 metrics: ${cfg}"
  run_python -m ss_upper_limit --config "${cfg}" phase5-evaluate > "${ws}/logs/${LOG_NAME}" 2>&1
done

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "Dry run complete."
  exit 0
fi

run_python scripts/summarize_msa_vs_single_sequence.py
run_python scripts/summarize_esmfold_vs_single_sequence.py
run_python scripts/summarize_msa_vs_esmfold.py
run_python scripts/export_benchmark_summary_files.py

echo "Enhanced Phase 5 metrics and summary reports are complete."
