#!/usr/bin/env bash
set -euo pipefail

# Re-index and evaluate existing structure predictions across every workspace
# without launching a new prediction job.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
ENV_BIN="${ENV_BIN:-./external/conda/envs/ss_upper_limit/bin}"
WORKFLOW_NAME="all-prediction-results-evaluation"
RUN_LOG_DIR="$ROOT/outputs/reports/all_prediction_evaluation"
WORKFLOW_STATE_FILE="${WORKFLOW_STATE_FILE:-$RUN_LOG_DIR/evaluate_all_prediction_results.state.json}"
WORKFLOW_RUN_ID="${WORKFLOW_RUN_ID:-$(date +%Y%m%dT%H%M%S)-$$}"
WORKFLOW_STATE_PY="$ROOT/scripts/benchmark_workflow_state.py"
PROGRESS_POLL_SECONDS="${PROGRESS_POLL_SECONDS:-60}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_TESTS="${SKIP_TESTS:-0}"
INCLUDE_INCOMPLETE="${INCLUDE_INCOMPLETE:-0}"
REBUILD_SUMMARIES="${REBUILD_SUMMARIES:-1}"

source "$SCRIPT_DIR/benchmark_workflow_lib.sh"

CONFIG_SPECS=()
PLAN_ARGS=()
CURRENT_ID=""
CURRENT_WORKSPACE=""
CURRENT_CONFIG=""
CURRENT_TARGET_COUNT=0
FAILURES=0
WORKFLOW_LOCK_DIR="$RUN_LOG_DIR/evaluate_all_prediction_results.lock"
WORKFLOW_LOCK_OWNED=0

usage() {
  cat <<'EOF'
Usage: scripts/evaluate_all_prediction_results.sh [options]

Evaluate all existing prediction structures. This script never launches a
prediction model. It runs phase3/phase5 data preparation and evaluation for
each discovered workspace, then rebuilds all comparison summaries.

Options:
  --skip-tests          Do not run pytest before evaluation.
  --include-incomplete  Include workspaces without a complete truth DSSP manifest.
  --no-summaries        Do not rebuild comparison summary reports.
  --dry-run             Only discover workspaces and print the task plan.

Environment:
  ROOT=./research
  ENV_BIN=./external/conda/envs/ss_upper_limit/bin
  GPU_IDS is ignored; no prediction is performed.
  PROGRESS_POLL_SECONDS=60
  RESET_CHECKPOINT=1    Reset active task statuses before starting.
  FORCE_CHECKPOINT=1    Rerun stages even when checkpoint/output is complete.
  INCLUDE_FIXCHECK=1    Include caths35 fixcheck workspaces.

Checkpoint:
  outputs/reports/all_prediction_evaluation/evaluate_all_prediction_results.state.json
EOF
}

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
    --no-summaries)
      REBUILD_SUMMARIES=0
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

export PATH="$ENV_BIN:${PATH}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
unset DISPLAY
unset WAYLAND_DISPLAY

timestamp() {
  date --iso-8601=seconds
}

count_tsv_rows() {
  local path="$1"
  if [[ ! -s "$path" ]]; then
    echo 0
    return
  fi
  awk 'NR > 1 {count++} END {print count + 0}' "$path"
}

workspace_prediction_exists() {
  local workspace="$1"
  [[ -f "$workspace/outputs/phase2/prediction_manifest.tsv" ]] \
    || {
      [[ -d "$workspace/outputs/phase2/predicted_structures" ]] \
        && find "$workspace/outputs/phase2/predicted_structures" -type f \
          \( -name '*.pdb' -o -name '*.cif' -o -name '*.mmcif' \) \
          -print -quit 2>/dev/null | grep -q .
    }
}

workspace_truth_ready() {
  local workspace="$1"
  [[ -f "$workspace/outputs/phase3/dssp_pdb_manifest.tsv" ]]
}

workspace_id() {
  local relative="$1"
  if [[ "$relative" == "." ]]; then
    relative="main_run"
  fi
  printf '%s' "$relative" | tr '/:' '__' | tr -c 'A-Za-z0-9_.-' '_'
}

discover_workspaces() {
  local config workspace relative id
  local include_fixcheck="${INCLUDE_FIXCHECK:-0}"
  while IFS= read -r -d '' config; do
    workspace="$(realpath -m "$(dirname "$config")")"
    relative="${workspace#"$ROOT"/}"
    if [[ "$workspace" == "$ROOT" ]]; then
      relative="."
    fi

    case "$relative" in
      .|ready_run|pilot_run|benchmarks/*|msa_runs/*|esmfold_runs/*)
        ;;
      *)
        continue
        ;;
    esac
    if [[ "$relative" == *caths35_run_fixcheck* && "$include_fixcheck" != "1" ]]; then
      continue
    fi
    if [[ ! -f "$workspace/outputs/phase1/nonredundant_targets.tsv" || \
          ! -f "$workspace/outputs/phase1/nonredundant_targets.fasta" ]]; then
      printf 'skip\t%s\tmissing phase1 targets\n' "$relative" >>"$RUN_LOG_DIR/discovery.tsv"
      continue
    fi
    if ! workspace_prediction_exists "$workspace"; then
      printf 'skip\t%s\tno prediction structure or manifest\n' "$relative" >>"$RUN_LOG_DIR/discovery.tsv"
      continue
    fi
    if [[ "$INCLUDE_INCOMPLETE" != "1" ]] && ! workspace_truth_ready "$workspace"; then
      printf 'skip\t%s\tmissing truth DSSP manifest\n' "$relative" >>"$RUN_LOG_DIR/discovery.tsv"
      continue
    fi

    id="$(workspace_id "$relative")"
    CONFIG_SPECS+=("$id|$relative|$workspace|$config")
    printf 'selected\t%s\t%s\n' "$relative" "$workspace" >>"$RUN_LOG_DIR/discovery.tsv"
  done < <(find "$ROOT" -maxdepth 3 -type f -name config.toml -print0 | sort -z)
}

build_plan() {
  local spec id relative workspace config
  PLAN_ARGS=()
  for spec in "${CONFIG_SPECS[@]}"; do
    IFS='|' read -r id relative workspace config <<<"$spec"
    PLAN_ARGS+=(--task "$(workflow_task_spec "$id::pdb_dssp" "$id" prediction pdb_dssp)")
    PLAN_ARGS+=(--task "$(workflow_task_spec "$id::index" "$id" prediction index)")
    PLAN_ARGS+=(--task "$(workflow_task_spec "$id::af2_dssp" "$id" prediction af2_dssp)")
    PLAN_ARGS+=(--task "$(workflow_task_spec "$id::evaluation" "$id" prediction evaluation)")
  done
  if [[ "$REBUILD_SUMMARIES" == "1" ]]; then
    PLAN_ARGS+=(--task "$(workflow_task_spec global::summary::msa_vs_single global summary msa_vs_single)")
    PLAN_ARGS+=(--task "$(workflow_task_spec global::summary::esmfold_vs_single global summary esmfold_vs_single)")
    PLAN_ARGS+=(--task "$(workflow_task_spec global::summary::msa_vs_esmfold global summary msa_vs_esmfold)")
    PLAN_ARGS+=(--task "$(workflow_task_spec global::summary::export global summary export)")
  fi
  workflow_state_plan "${PLAN_ARGS[@]}"
}

set_current_workspace() {
  local spec="$1"
  IFS='|' read -r CURRENT_ID _relative CURRENT_WORKSPACE CURRENT_CONFIG <<<"$spec"
  CURRENT_TARGET_COUNT="$(count_tsv_rows "$CURRENT_WORKSPACE/outputs/phase1/nonredundant_targets.tsv")"
}

prediction_manifest_ready() {
  [[ -f "$CURRENT_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
    && [[ "$(count_tsv_rows "$CURRENT_WORKSPACE/outputs/phase2/prediction_manifest.tsv")" -ge "$CURRENT_TARGET_COUNT" ]]
}

pdb_dssp_ready() {
  [[ -f "$CURRENT_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" ]] \
    && [[ "$(count_tsv_rows "$CURRENT_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv")" -ge "$CURRENT_TARGET_COUNT" ]]
}

af2_dssp_ready() {
  [[ -f "$CURRENT_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv" ]] \
    && [[ "$(count_tsv_rows "$CURRENT_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv")" -ge "$CURRENT_TARGET_COUNT" ]]
}

evaluation_ready() {
  workflow_json_valid "$CURRENT_WORKSPACE/outputs/phase5/reports/metrics.json" \
    && workflow_json_valid "$CURRENT_WORKSPACE/outputs/phase5/reports/contact/metrics.json"
}

run_pdb_dssp() {
  if pdb_dssp_ready; then
    echo "[$CURRENT_ID] truth DSSP manifest already complete."
    return 0
  fi
  "$ENV_BIN/ssul" --config "$CURRENT_CONFIG" phase3-dssp --source pdb
}

run_index() {
  "$ENV_BIN/ssul" --config "$CURRENT_CONFIG" phase2-index
}

run_af2_dssp() {
  "$ENV_BIN/ssul" --config "$CURRENT_CONFIG" phase3-dssp --source af2
}

run_evaluation() {
  "$ENV_BIN/ssul" --config "$CURRENT_CONFIG" phase5-evaluate
}

evaluate_workspace() {
  local prefix="$CURRENT_ID"
  local log_dir="$CURRENT_WORKSPACE/logs"
  mkdir -p "$log_dir" "$CURRENT_WORKSPACE/outputs/phase3/dssp_af2" "$CURRENT_WORKSPACE/outputs/phase5/reports"

  if ! workflow_run_stage \
    "${prefix}::pdb_dssp" "$CURRENT_ID" prediction pdb_dssp \
    "$WORKFLOW_CHECKPOINT_VERSION|$CURRENT_ID|pdb_dssp|$(workflow_source_stamp "$ROOT/src/ss_upper_limit/phase3.py")" \
    "$log_dir/all_evaluation.phase3_pdb.log" pdb_dssp_ready 0 "" \
    run_pdb_dssp; then
    return 1
  fi
  if ! workflow_run_stage \
    "${prefix}::index" "$CURRENT_ID" prediction index \
    "$WORKFLOW_CHECKPOINT_VERSION|$CURRENT_ID|index|$(workflow_source_stamp "$ROOT/src/ss_upper_limit/phase2.py")" \
    "$log_dir/all_evaluation.phase2_index.log" prediction_manifest_ready 0 "" \
    run_index; then
    return 1
  fi
  if ! workflow_run_stage \
    "${prefix}::af2_dssp" "$CURRENT_ID" prediction af2_dssp \
    "$WORKFLOW_CHECKPOINT_VERSION|$CURRENT_ID|af2_dssp|$(workflow_source_stamp "$ROOT/src/ss_upper_limit/phase3.py")" \
    "$log_dir/all_evaluation.phase3_af2.log" af2_dssp_ready 0 "" \
    run_af2_dssp; then
    return 1
  fi
  if ! workflow_run_stage \
    "${prefix}::evaluation" "$CURRENT_ID" prediction evaluation \
    "$WORKFLOW_CHECKPOINT_VERSION|$CURRENT_ID|evaluation|$(workflow_source_stamp "$ROOT/src/ss_upper_limit/phase5.py" "$ROOT/src/ss_upper_limit/secondary_metrics.py")" \
    "$log_dir/all_evaluation.phase5.log" evaluation_ready 0 "" \
    run_evaluation; then
    return 1
  fi
  return 0
}

summary_msa_ready() {
  [[ -s "$ROOT/msa_runs/reports/msa_vs_single_sequence_summary.md" ]] \
    && workflow_json_valid "$ROOT/msa_runs/reports/msa_vs_single_sequence_summary.json"
}

summary_esmfold_ready() {
  [[ -s "$ROOT/esmfold_runs/reports/esmfold_vs_single_sequence_summary.md" ]] \
    && workflow_json_valid "$ROOT/esmfold_runs/reports/esmfold_vs_single_sequence_summary.json"
}

summary_msa_esmfold_ready() {
  [[ -s "$ROOT/outputs/reports/msa_vs_esmfold_summary.md" ]] \
    && workflow_json_valid "$ROOT/outputs/reports/msa_vs_esmfold_summary.json"
}

summary_export_ready() {
  [[ -s "$ROOT/benchmark_summary_files/secondary_structure_prediction_summary.md" ]] \
    && [[ -s "$ROOT/benchmark_summary_files/contact_prediction_summary.md" ]]
}

run_summary_msa() {
  "$ENV_BIN/python" "$ROOT/scripts/summarize_msa_vs_single_sequence.py" \
    --project-root "$ROOT" --msa-root "$ROOT/msa_runs"
}

run_summary_esmfold() {
  "$ENV_BIN/python" "$ROOT/scripts/summarize_esmfold_vs_single_sequence.py" \
    --project-root "$ROOT" --msa-root "$ROOT/msa_runs" --esmfold-root "$ROOT/esmfold_runs"
}

run_summary_msa_esmfold() {
  "$ENV_BIN/python" "$ROOT/scripts/summarize_msa_vs_esmfold.py" --project-root "$ROOT"
}

run_summary_export() {
  "$ENV_BIN/python" "$ROOT/scripts/export_benchmark_summary_files.py" --project-root "$ROOT"
}

rebuild_summaries() {
  if [[ "$REBUILD_SUMMARIES" != "1" ]]; then
    return 0
  fi
  local failed=0
  workflow_run_stage \
    global::summary::msa_vs_single global summary msa_vs_single \
    "$WORKFLOW_CHECKPOINT_VERSION|summary|msa_vs_single|$(workflow_source_stamp "$ROOT/scripts/summarize_msa_vs_single_sequence.py")" \
    "$RUN_LOG_DIR/summary_msa_vs_single.log" summary_msa_ready 0 "" run_summary_msa || failed=1
  workflow_run_stage \
    global::summary::esmfold_vs_single global summary esmfold_vs_single \
    "$WORKFLOW_CHECKPOINT_VERSION|summary|esmfold_vs_single|$(workflow_source_stamp "$ROOT/scripts/summarize_esmfold_vs_single_sequence.py")" \
    "$RUN_LOG_DIR/summary_esmfold_vs_single.log" summary_esmfold_ready 0 "" run_summary_esmfold || failed=1
  workflow_run_stage \
    global::summary::msa_vs_esmfold global summary msa_vs_esmfold \
    "$WORKFLOW_CHECKPOINT_VERSION|summary|msa_vs_esmfold|$(workflow_source_stamp "$ROOT/scripts/summarize_msa_vs_esmfold.py")" \
    "$RUN_LOG_DIR/summary_msa_vs_esmfold.log" summary_msa_esmfold_ready 0 "" run_summary_msa_esmfold || failed=1
  workflow_run_stage \
    global::summary::export global summary export \
    "$WORKFLOW_CHECKPOINT_VERSION|summary|export|$(workflow_source_stamp "$ROOT/scripts/export_benchmark_summary_files.py")" \
    "$RUN_LOG_DIR/summary_export.log" summary_export_ready 0 "" run_summary_export || failed=1
  return "$failed"
}

acquire_lock() {
  if mkdir "$WORKFLOW_LOCK_DIR" 2>/dev/null; then
    printf '%s\n' "$$" >"$WORKFLOW_LOCK_DIR/pid"
    WORKFLOW_LOCK_OWNED=1
    return 0
  fi
  local owner=""
  [[ -f "$WORKFLOW_LOCK_DIR/pid" ]] && owner="$(tr -d '[:space:]' <"$WORKFLOW_LOCK_DIR/pid")"
  if [[ "$owner" =~ ^[0-9]+$ ]] && kill -0 "$owner" 2>/dev/null; then
    echo "Another all-prediction evaluation is running (pid=$owner)." >&2
    return 1
  fi
  rm -f "$WORKFLOW_LOCK_DIR/pid"
  rmdir "$WORKFLOW_LOCK_DIR" 2>/dev/null || true
  mkdir "$WORKFLOW_LOCK_DIR"
  printf '%s\n' "$$" >"$WORKFLOW_LOCK_DIR/pid"
  WORKFLOW_LOCK_OWNED=1
}

release_lock() {
  if [[ "$WORKFLOW_LOCK_OWNED" == "1" ]]; then
    rm -f "$WORKFLOW_LOCK_DIR/pid"
    rmdir "$WORKFLOW_LOCK_DIR" 2>/dev/null || true
  fi
}

on_exit() {
  local status="$?"
  trap - EXIT
  if [[ -f "$WORKFLOW_STATE_FILE" ]]; then
    local run_status=failed
    [[ "$status" == "0" ]] && run_status=succeeded
    workflow_state_cmd close --state "$WORKFLOW_STATE_FILE" --workflow "$WORKFLOW_NAME" \
      --status "$run_status" --exit-code "$status" --message "exit=$status" >/dev/null 2>&1 || true
  fi
  release_lock
  exit "$status"
}

main() {
  cd "$ROOT"
  mkdir -p "$RUN_LOG_DIR"
  : >"$RUN_LOG_DIR/discovery.tsv"
  printf 'status\tworkspace\tdetail\n' >"$RUN_LOG_DIR/discovery.tsv"
  acquire_lock
  trap on_exit EXIT

  discover_workspaces
  build_plan
  echo "[$(timestamp)] discovered ${#CONFIG_SPECS[@]} prediction workspaces."
  workflow_progress

  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%s\n' "${CONFIG_SPECS[@]}"
    exit 0
  fi

  if [[ "$SKIP_TESTS" != "1" ]]; then
    if ! "$ENV_BIN/python" -m pytest tests; then
      echo "pytest failed; prediction evaluation was not started." >&2
      exit 1
    fi
  fi

  local spec
  for spec in "${CONFIG_SPECS[@]}"; do
    set_current_workspace "$spec"
    echo "[$(timestamp)] evaluating $CURRENT_ID ($CURRENT_TARGET_COUNT targets)"
    if evaluate_workspace; then
      echo "[$(timestamp)] completed $CURRENT_ID"
    else
      echo "[$(timestamp)] FAILED $CURRENT_ID; continuing with remaining workspaces." >&2
      FAILURES=$((FAILURES + 1))
    fi
  done

  if ! rebuild_summaries; then
    FAILURES=$((FAILURES + 1))
  fi
  workflow_progress --verbose
  if [[ "$FAILURES" -gt 0 ]]; then
    echo "Evaluation finished with $FAILURES failed workspace/summary task group(s)." >&2
    exit 1
  fi
  echo "[$(timestamp)] all prediction-result evaluations completed."
}

main "$@"
