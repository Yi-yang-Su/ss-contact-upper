#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT="${ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
ENV_BIN="${ENV_BIN:-./external/conda/envs/ss_upper_limit/bin}"
GPU_IDS_RAW="${1:-${GPU_IDS:-0,1}}"
NO_MSA_LARGE_WORKSPACE_TARGET_THRESHOLD="${NO_MSA_LARGE_WORKSPACE_TARGET_THRESHOLD:-300}"
MSA_LARGE_WORKSPACE_TARGET_THRESHOLD="${MSA_LARGE_WORKSPACE_TARGET_THRESHOLD:-300}"
MSA_PREDICTION_MAX_ATTEMPTS="${MSA_PREDICTION_MAX_ATTEMPTS:-3}"
MSA_PREDICTION_RETRY_DELAY_SECONDS="${MSA_PREDICTION_RETRY_DELAY_SECONDS:-30}"
MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS="${MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS:-1800}"
ESMFOLD_LARGE_WORKSPACE_TARGET_THRESHOLD="${ESMFOLD_LARGE_WORKSPACE_TARGET_THRESHOLD:-300}"
NO_MSA_NUM_MODELS="${NO_MSA_NUM_MODELS:-1}"
NO_MSA_NUM_RECYCLE="${NO_MSA_NUM_RECYCLE:-1}"
OVERWRITE_EXISTING_RESULTS="${OVERWRITE_EXISTING_RESULTS:-0}"
SKIP_NO_MSA_PREDICTION="${SKIP_NO_MSA_PREDICTION:-0}"
DRY_RUN="${DRY_RUN:-0}"
PROGRESS_POLL_SECONDS="${PROGRESS_POLL_SECONDS:-60}"
INCLUDE_FIXCHECK="${INCLUDE_FIXCHECK:-0}"
GPU_MEMORY_SCHEDULER_ENABLED="${GPU_MEMORY_SCHEDULER_ENABLED:-1}"
GPU_MEMORY_POLL_SECONDS="${GPU_MEMORY_POLL_SECONDS:-60}"
GPU_MEMORY_WAIT_TIMEOUT_SECONDS="${GPU_MEMORY_WAIT_TIMEOUT_SECONDS:-0}"
GPU_MEMORY_SAFETY_MARGIN_MIB="${GPU_MEMORY_SAFETY_MARGIN_MIB:-2048}"
GPU_MEMORY_NO_MSA_BASE_MIB="${GPU_MEMORY_NO_MSA_BASE_MIB:-9000}"
GPU_MEMORY_NO_MSA_QUADRATIC="${GPU_MEMORY_NO_MSA_QUADRATIC:-0.004}"
GPU_MEMORY_NO_MSA_MIN_MIB="${GPU_MEMORY_NO_MSA_MIN_MIB:-0}"
GPU_MEMORY_MSA_BASE_MIB="${GPU_MEMORY_MSA_BASE_MIB:-11000}"
GPU_MEMORY_MSA_QUADRATIC="${GPU_MEMORY_MSA_QUADRATIC:-0.008}"
GPU_MEMORY_MSA_MIN_MIB="${GPU_MEMORY_MSA_MIN_MIB:-0}"
GPU_MEMORY_ESMFOLD_BASE_MIB="${GPU_MEMORY_ESMFOLD_BASE_MIB:-12000}"
GPU_MEMORY_ESMFOLD_QUADRATIC="${GPU_MEMORY_ESMFOLD_QUADRATIC:-0.010}"
GPU_MEMORY_ESMFOLD_MIN_MIB="${GPU_MEMORY_ESMFOLD_MIN_MIB:-0}"

MSA_WORKER="$ROOT/scripts/run_msa_comparison_workspace.sh"
ESMFOLD_WORKER="$ROOT/scripts/run_esmfold_workspace.sh"
RUN_LOG_DIR="$ROOT/outputs/reports/three_mode_completion_logs"
WORKFLOW_NAME="three-mode-benchmark-completion"
WORKFLOW_STATE_FILE="${WORKFLOW_STATE_FILE:-$RUN_LOG_DIR/complete_three_mode_benchmarks.state.json}"
WORKFLOW_RUN_ID="${WORKFLOW_RUN_ID:-$(date +%Y%m%dT%H%M%S)-$$}"
WORKFLOW_STATE_PY="$ROOT/scripts/benchmark_workflow_state.py"

source "$SCRIPT_DIR/benchmark_workflow_lib.sh"

TARGET_SPECS=()

usage() {
  cat <<'EOF'
Usage: scripts/complete_three_mode_benchmarks.sh [gpu_id|gpu_ids|cpu]

Complete AF2/SS no-MSA, MSA ColabFold, and ESMFold runs for:
  - casp16_run
  - pdb_timesplit_nr25_run
  - caths35_run
  - caths35_run_fixcheck when INCLUDE_FIXCHECK=1

Environment overrides:
  ROOT=./research
  ENV_BIN=./external/conda/envs/ss_upper_limit/bin
  GPU_IDS=0,1
  DRY_RUN=1
  OVERWRITE_EXISTING_RESULTS=0
  SKIP_NO_MSA_PREDICTION=0
  NO_MSA_LARGE_WORKSPACE_TARGET_THRESHOLD=300
  MSA_LARGE_WORKSPACE_TARGET_THRESHOLD=300
  MSA_PREDICTION_MAX_ATTEMPTS=3
  MSA_PREDICTION_RETRY_DELAY_SECONDS=30
  MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS=1800
  ESMFOLD_LARGE_WORKSPACE_TARGET_THRESHOLD=300
  NO_MSA_NUM_MODELS=1
  NO_MSA_NUM_RECYCLE=1
  INCLUDE_FIXCHECK=0
  PROGRESS_POLL_SECONDS=60
  GPU_MEMORY_SCHEDULER_ENABLED=1
  GPU_MEMORY_POLL_SECONDS=60
  GPU_MEMORY_WAIT_TIMEOUT_SECONDS=0   0 means wait indefinitely
  GPU_MEMORY_SAFETY_MARGIN_MIB=2048
  GPU_MEMORY_NO_MSA_BASE_MIB=9000
  GPU_MEMORY_NO_MSA_QUADRATIC=0.004
  GPU_MEMORY_NO_MSA_MIN_MIB=0         optional fixed minimum override
  GPU_MEMORY_MSA_BASE_MIB=11000
  GPU_MEMORY_MSA_QUADRATIC=0.008
  GPU_MEMORY_MSA_MIN_MIB=0
  GPU_MEMORY_ESMFOLD_BASE_MIB=12000
  GPU_MEMORY_ESMFOLD_QUADRATIC=0.010
  GPU_MEMORY_ESMFOLD_MIN_MIB=0
  RESET_CHECKPOINT=1       reset active stage status before starting
  FORCE_CHECKPOINT=1       rerun stages even when checkpoint/output is complete

The script records each stage in
outputs/reports/three_mode_completion_logs/complete_three_mode_benchmarks.state.json.
Completed stages are skipped after their output validator passes; failed or
interrupted stages are retried on the next invocation.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

export PATH="$ENV_BIN:${PATH}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
unset DISPLAY
unset WAYLAND_DISPLAY
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

timestamp() {
  date --iso-8601=seconds
}

normalize_devices() {
  printf '%s\n' "$1" | tr ',' ' ' | xargs
}

safe_label() {
  printf '%s' "$1" | tr -c 'A-Za-z0-9_.-' '_'
}

count_tsv_rows() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo 0
    return
  fi
  local lines
  lines="$(wc -l <"$path" | tr -d ' ')"
  if [[ "$lines" -gt 0 ]]; then
    echo $((lines - 1))
  else
    echo 0
  fi
}

count_fasta_records() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo 0
    return
  fi
  grep -c '^>' "$path" || true
}

count_done_files() {
  workflow_count_done_files "$1"
}

manifest_ok_count() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo 0
    return
  fi
  "$ENV_BIN/python" - "$path" <<'PY'
from __future__ import annotations

import csv
import sys

with open(sys.argv[1], "r", encoding="utf-8", newline="") as handle:
    reader = csv.DictReader(handle, delimiter="\t")
    print(sum(1 for row in reader if row.get("status") == "ok"))
PY
}

workspace_ready() {
  local workspace="$1"
  [[ -f "$workspace/config.toml" ]] \
    && [[ -f "$workspace/outputs/phase1/nonredundant_targets.tsv" ]] \
    && [[ -f "$workspace/outputs/phase1/nonredundant_targets.fasta" ]] \
    && [[ -f "$workspace/outputs/phase3/dssp_pdb_manifest.tsv" ]]
}

workspace_downstream_complete() {
  local workspace="$1"
  [[ -f "$workspace/outputs/phase2/prediction_manifest.tsv" ]] \
    && [[ -f "$workspace/outputs/phase3/dssp_af2_manifest.tsv" ]] \
    && [[ -f "$workspace/outputs/phase5/reports/metrics.json" ]]
}

add_target_if_ready() {
  local label="$1"
  local workspace="$2"
  if workspace_ready "$workspace"; then
    TARGET_SPECS+=("$label:$workspace")
  else
    echo "Skipping $label; source workspace is incomplete: $workspace" >&2
  fi
}

build_target_specs() {
  TARGET_SPECS=()
  add_target_if_ready "casp16_run" "$ROOT/benchmarks/casp16_run"
  add_target_if_ready "pdb_timesplit_nr25_run" "$ROOT/benchmarks/pdb_timesplit_nr25_run"
  add_target_if_ready "caths35_run" "$ROOT/benchmarks/caths35_run"
  if [[ "$INCLUDE_FIXCHECK" == "1" ]]; then
    add_target_if_ready "caths35_run_fixcheck" "$ROOT/benchmarks/caths35_run_fixcheck"
  fi
}

configure_no_msa_device_env() {
  local device="$1"
  export PATH="$ENV_BIN:${PATH}"
  export MPLBACKEND="${MPLBACKEND:-Agg}"
  export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
  unset DISPLAY
  unset WAYLAND_DISPLAY
  export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
  if [[ "$device" == "cpu" ]]; then
    unset CUDA_VISIBLE_DEVICES
    export JAX_PLATFORMS="cpu"
    unset XLA_FLAGS
  else
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="$device"
    export JAX_PLATFORMS="cuda"
    export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_triton_gemm=false}"
    export LD_LIBRARY_PATH="$ENV_BIN/../lib/python3.11/site-packages/nvidia/cuda_runtime/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cuda_nvcc/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cuda_cupti/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cublas/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cudnn/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cufft/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cusolver/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cusparse/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/nvjitlink/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
  fi
}

split_fasta_balanced() {
  local fasta="$1"
  local split_dir="$2"
  shift 2
  mkdir -p "$split_dir"
  "$ENV_BIN/python" - "$fasta" "$split_dir" "$@" <<'PY'
from __future__ import annotations

import re
import sys
from pathlib import Path

fasta = Path(sys.argv[1])
split_dir = Path(sys.argv[2])
devices = sys.argv[3:]

records: list[tuple[str, str, str, int]] = []
header: str | None = None
parts: list[str] = []
for line in fasta.read_text(encoding="utf-8").splitlines():
    if line.startswith(">"):
        if header is not None:
            seq = "".join(parts)
            records.append((header, header.split()[0], seq, len(seq)))
        header = line[1:].strip()
        parts = []
    else:
        parts.append(line.strip())
if header is not None:
    seq = "".join(parts)
    records.append((header, header.split()[0], seq, len(seq)))

if not records:
    raise SystemExit("No FASTA records found")

buckets = {device: {"length": 0, "records": []} for device in devices}
for record in sorted(records, key=lambda item: item[3], reverse=True):
    device = min(devices, key=lambda name: (buckets[name]["length"], name))
    buckets[device]["records"].append(record)
    buckets[device]["length"] += record[3]

manifest = ["device\tsplit_fasta\ttarget_count\ttotal_sequence_length"]
for device in devices:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", device)
    out_path = split_dir / f"nonredundant_targets.{safe}.fasta"
    with out_path.open("w", encoding="utf-8") as handle:
        for header, _target_id, seq, _length in sorted(buckets[device]["records"], key=lambda item: item[1]):
            handle.write(f">{header}\n")
            for start in range(0, len(seq), 80):
                handle.write(seq[start:start+80] + "\n")
    manifest.append(f"{device}\t{out_path}\t{len(buckets[device]['records'])}\t{buckets[device]['length']}")

(split_dir / "split_manifest.tsv").write_text("\n".join(manifest) + "\n", encoding="utf-8")
PY
}

run_no_msa_colabfold() {
  local label="$1"
  local workspace="$2"
  local target_count="$3"
  local devices_text
  devices_text="$(normalize_devices "$GPU_IDS_RAW")"
  read -r -a devices <<<"$devices_text"
  local split=0
  if [[ "$target_count" -ge "$NO_MSA_LARGE_WORKSPACE_TARGET_THRESHOLD" && "${#devices[@]}" -ge 2 && "${devices[0]}" != "cpu" ]]; then
    split=1
  fi

  local cmd_common=(
    "$ENV_BIN/colabfold_batch"
    --msa-mode single_sequence
    --num-models "$NO_MSA_NUM_MODELS"
    --num-recycle "$NO_MSA_NUM_RECYCLE"
    --sort-queries-by length
  )
  if [[ "$OVERWRITE_EXISTING_RESULTS" == "1" ]]; then
    cmd_common+=(--overwrite-existing-results)
  fi

  mkdir -p "$workspace/logs" "$workspace/outputs/phase2/predicted_structures"

  if [[ "$split" == "1" ]]; then
    local split_dir="$workspace/outputs/phase1/no_msa_splits"
    split_fasta_balanced "$workspace/outputs/phase1/nonredundant_targets.fasta" "$split_dir" "${devices[@]}"
    local pids=()
    local pid_labels=()
    for device in "${devices[@]}"; do
      local safe
      safe="$(safe_label "$device")"
      local split_fasta="$split_dir/nonredundant_targets.${safe}.fasta"
      local output_dir="$workspace/outputs/phase2/predicted_structures/gpu${safe}"
      local pending_fasta="$split_dir/pending_targets.${safe}.fasta"
      local pending_count
      pending_count="$(workflow_fasta_pending "$split_fasta" "$pending_fasta" "$output_dir")"
      if [[ "$pending_count" -le 0 ]]; then
        echo "[$label] no-MSA device $device has no pending targets; skipping."
        continue
      fi
      (
        workflow_acquire_gpu no_msa "$pending_fasta" "$label/no_msa/slot${safe}" "${devices[@]}"
        trap workflow_release_gpu EXIT
        local selected_device="$WORKFLOW_GPU_DEVICE"
        configure_no_msa_device_env "$selected_device"
        echo "[$label] starting no-MSA slot $safe on GPU $selected_device for $pending_count pending targets."
        local command_status=0
        "${cmd_common[@]}" \
          "$pending_fasta" \
          "$output_dir" \
          >"$workspace/logs/phase2_predict_no_msa.gpu${safe}.log" 2>&1 || command_status=$?
        workflow_release_gpu
        return "$command_status"
      ) &
      pids+=("$!")
      pid_labels+=("$device")
    done
    local failed=0
    for idx in "${!pids[@]}"; do
      if ! wait "${pids[$idx]}"; then
        echo "[$label] no-MSA ColabFold failed on device ${pid_labels[$idx]}." >&2
        failed=1
      fi
    done
    [[ "$failed" == "0" ]]
  else
    local pending_fasta="$workspace/outputs/phase1/pending_targets.no_msa.fasta"
    local pending_count
    pending_count="$(workflow_fasta_pending \
      "$workspace/outputs/phase1/nonredundant_targets.fasta" \
      "$pending_fasta" \
      "$workspace/outputs/phase2/predicted_structures")"
    if [[ "$pending_count" -le 0 ]]; then
      echo "[$label] no-MSA prediction has no pending targets."
      return 0
    fi
    workflow_acquire_gpu no_msa "$pending_fasta" "$label/no_msa" "${devices[@]}"
    local selected_device="$WORKFLOW_GPU_DEVICE"
    configure_no_msa_device_env "$selected_device"
    echo "[$label] starting no-MSA on GPU $selected_device for $pending_count pending targets."
    local command_status=0
    "${cmd_common[@]}" \
      "$pending_fasta" \
      "$workspace/outputs/phase2/predicted_structures" \
      >"$workspace/logs/phase2_predict_no_msa.log" 2>&1 || command_status=$?
    workflow_release_gpu
    return "$command_status"
  fi
}

NO_MSA_WORKSPACE=""
NO_MSA_TARGET_COUNT=0
NO_MSA_LABEL=""

no_msa_pdb_ready() {
  [[ -f "$NO_MSA_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" ]] \
    && [[ "$(workflow_tsv_row_count "$NO_MSA_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv")" -ge "$NO_MSA_TARGET_COUNT" ]]
}

no_msa_prediction_ready() {
  if [[ "$SKIP_NO_MSA_PREDICTION" == "1" ]]; then
    [[ -f "$NO_MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
      || [[ "$(count_done_files "$NO_MSA_WORKSPACE/outputs/phase2/predicted_structures")" -gt 0 ]]
    return
  fi
  [[ "$NO_MSA_TARGET_COUNT" -gt 0 ]] \
    && [[ "$(count_done_files "$NO_MSA_WORKSPACE/outputs/phase2/predicted_structures")" -ge "$NO_MSA_TARGET_COUNT" ]]
}

no_msa_index_ready() {
  [[ -f "$NO_MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
    && [[ "$(workflow_tsv_row_count "$NO_MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv")" -ge "$NO_MSA_TARGET_COUNT" ]]
}

no_msa_af2_dssp_ready() {
  [[ -f "$NO_MSA_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv" ]] \
    && [[ "$(workflow_tsv_row_count "$NO_MSA_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv")" -ge "$NO_MSA_TARGET_COUNT" ]]
}

no_msa_evaluation_ready() {
  workflow_json_valid "$NO_MSA_WORKSPACE/outputs/phase5/reports/metrics.json"
}

run_no_msa_pdb_stage() {
  if no_msa_pdb_ready; then
    echo "[$NO_MSA_WORKSPACE] PDB DSSP manifest already present."
    return 0
  fi
  "$ENV_BIN/ssul" --config "$NO_MSA_WORKSPACE/config.toml" phase3-dssp --source pdb
}

run_no_msa_prediction_stage() {
  local done_count
  local manifest_ok
  done_count="$(count_done_files "$NO_MSA_WORKSPACE/outputs/phase2/predicted_structures")"
  manifest_ok="$(manifest_ok_count "$NO_MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv")"
  if [[ "$SKIP_NO_MSA_PREDICTION" == "1" ]]; then
    echo "[$NO_MSA_WORKSPACE] SKIP_NO_MSA_PREDICTION=1; using existing prediction files."
  elif no_msa_prediction_ready; then
    echo "[$NO_MSA_WORKSPACE] no-MSA prediction already complete: $done_count/$NO_MSA_TARGET_COUNT; manifest ok: $manifest_ok/$NO_MSA_TARGET_COUNT"
  else
    echo "[$NO_MSA_WORKSPACE] running no-MSA ColabFold. Existing done: $done_count/$NO_MSA_TARGET_COUNT; manifest ok: $manifest_ok/$NO_MSA_TARGET_COUNT"
    run_no_msa_colabfold "$NO_MSA_LABEL" "$NO_MSA_WORKSPACE" "$NO_MSA_TARGET_COUNT"
  fi
}

run_no_msa_index_stage() {
  "$ENV_BIN/ssul" --config "$NO_MSA_WORKSPACE/config.toml" phase2-index
}

run_no_msa_af2_dssp_stage() {
  "$ENV_BIN/ssul" --config "$NO_MSA_WORKSPACE/config.toml" phase3-dssp --source af2
}

run_no_msa_evaluation_stage() {
  "$ENV_BIN/ssul" --config "$NO_MSA_WORKSPACE/config.toml" phase5-evaluate
}

run_no_msa_workspace() {
  local label="$1"
  local workspace="$2"
  local target_count
  target_count="$(count_tsv_rows "$workspace/outputs/phase1/nonredundant_targets.tsv")"

  echo "[$(timestamp)] no-MSA plan: $label ($target_count targets)"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN no-MSA: $workspace"
    return
  fi

  mkdir -p "$workspace/logs" "$workspace/outputs/phase2/predicted_structures" "$workspace/outputs/phase3/dssp_af2" "$workspace/outputs/phase5/reports"

  NO_MSA_WORKSPACE="$workspace"
  NO_MSA_TARGET_COUNT="$target_count"
  NO_MSA_LABEL="$label"
  local prefix="$label::no_msa::"
  workflow_run_stage \
    "${prefix}pdb_dssp" "$label" no_msa pdb_dssp \
    "$WORKFLOW_CHECKPOINT_VERSION|$label|no_msa|pdb_dssp" \
    "$workspace/logs/phase3_pdb_no_msa.log" no_msa_pdb_ready 0 "" \
    run_no_msa_pdb_stage
  workflow_run_stage \
    "${prefix}prediction" "$label" no_msa prediction \
    "$WORKFLOW_CHECKPOINT_VERSION|$label|no_msa|prediction|$NO_MSA_NUM_MODELS|$NO_MSA_NUM_RECYCLE" \
    "$workspace/logs/phase2_predict_no_msa.driver.log" no_msa_prediction_ready "$target_count" "$workspace/outputs/phase2/predicted_structures" \
    run_no_msa_prediction_stage
  if [[ "$WORKFLOW_STAGE_RAN" == "1" ]]; then
    workflow_state_invalidate_tasks "no-MSA prediction outputs changed" \
      "${prefix}index" \
      "${prefix}af2_dssp" \
      "${prefix}evaluation"
  fi
  workflow_run_stage \
    "${prefix}index" "$label" no_msa index \
    "$WORKFLOW_CHECKPOINT_VERSION|$label|no_msa|index|$(workflow_source_stamp "$ROOT/src/ss_upper_limit/phase2.py")" \
    "$workspace/logs/phase2_index_no_msa.log" no_msa_index_ready 0 "" \
    run_no_msa_index_stage
  workflow_run_stage \
    "${prefix}af2_dssp" "$label" no_msa af2_dssp \
    "$WORKFLOW_CHECKPOINT_VERSION|$label|no_msa|af2_dssp|$(workflow_source_stamp "$ROOT/src/ss_upper_limit/phase3.py")" \
    "$workspace/logs/phase3_af2_no_msa.log" no_msa_af2_dssp_ready 0 "" \
    run_no_msa_af2_dssp_stage
  workflow_run_stage \
    "${prefix}evaluation" "$label" no_msa evaluation \
    "$WORKFLOW_CHECKPOINT_VERSION|$label|no_msa|evaluation|$(workflow_source_stamp "$ROOT/src/ss_upper_limit/phase5.py" "$ROOT/src/ss_upper_limit/secondary_metrics.py")" \
    "$workspace/logs/phase5_eval_no_msa.log" no_msa_evaluation_ready 0 "" \
    run_no_msa_evaluation_stage
}

run_worker_logged() {
  local label="$1"
  local method="$2"
  local source_workspace="$3"
  local dest_workspace="$4"
  local split_threshold="$5"
  local worker="$6"
  local target_count
  local split=0
  target_count="$(count_tsv_rows "$source_workspace/outputs/phase1/nonredundant_targets.tsv")"
  local devices_text
  devices_text="$(normalize_devices "$GPU_IDS_RAW")"
  read -r -a devices <<<"$devices_text"
  if [[ "$target_count" -ge "$split_threshold" && "${#devices[@]}" -ge 2 && "${devices[0]}" != "cpu" ]]; then
    split=1
  fi

  echo "[$(timestamp)] $method plan: $label ($target_count targets) -> $dest_workspace split=$split"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN $method: $worker $source_workspace $dest_workspace $GPU_IDS_RAW"
    return
  fi

  mkdir -p "$RUN_LOG_DIR"
  (
    WORKSPACE_LABEL="$label" \
    SPLIT_FASTA="$split" \
    GPU_IDS="$GPU_IDS_RAW" \
    PROGRESS_POLL_SECONDS="$PROGRESS_POLL_SECONDS" \
    DRY_RUN="$DRY_RUN" \
    OVERWRITE_EXISTING_RESULTS="$OVERWRITE_EXISTING_RESULTS" \
    MSA_PREDICTION_MAX_ATTEMPTS="$MSA_PREDICTION_MAX_ATTEMPTS" \
    MSA_PREDICTION_RETRY_DELAY_SECONDS="$MSA_PREDICTION_RETRY_DELAY_SECONDS" \
    MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS="$MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS" \
    GPU_MEMORY_SCHEDULER_ENABLED="$GPU_MEMORY_SCHEDULER_ENABLED" \
    GPU_MEMORY_POLL_SECONDS="$GPU_MEMORY_POLL_SECONDS" \
    GPU_MEMORY_WAIT_TIMEOUT_SECONDS="$GPU_MEMORY_WAIT_TIMEOUT_SECONDS" \
    GPU_MEMORY_SAFETY_MARGIN_MIB="$GPU_MEMORY_SAFETY_MARGIN_MIB" \
    GPU_MEMORY_NO_MSA_BASE_MIB="$GPU_MEMORY_NO_MSA_BASE_MIB" \
    GPU_MEMORY_NO_MSA_QUADRATIC="$GPU_MEMORY_NO_MSA_QUADRATIC" \
    GPU_MEMORY_NO_MSA_MIN_MIB="$GPU_MEMORY_NO_MSA_MIN_MIB" \
    GPU_MEMORY_MSA_BASE_MIB="$GPU_MEMORY_MSA_BASE_MIB" \
    GPU_MEMORY_MSA_QUADRATIC="$GPU_MEMORY_MSA_QUADRATIC" \
    GPU_MEMORY_MSA_MIN_MIB="$GPU_MEMORY_MSA_MIN_MIB" \
    GPU_MEMORY_ESMFOLD_BASE_MIB="$GPU_MEMORY_ESMFOLD_BASE_MIB" \
    GPU_MEMORY_ESMFOLD_QUADRATIC="$GPU_MEMORY_ESMFOLD_QUADRATIC" \
    GPU_MEMORY_ESMFOLD_MIN_MIB="$GPU_MEMORY_ESMFOLD_MIN_MIB" \
    WORKFLOW_NAME="$WORKFLOW_NAME" \
    WORKFLOW_STATE_FILE="$WORKFLOW_STATE_FILE" \
    WORKFLOW_STATE_PY="$WORKFLOW_STATE_PY" \
    WORKFLOW_RUN_ID="$WORKFLOW_RUN_ID" \
    RESET_CHECKPOINT="${RESET_CHECKPOINT:-0}" \
    FORCE_CHECKPOINT="${FORCE_CHECKPOINT:-0}" \
    "$worker" "$source_workspace" "$dest_workspace" "$GPU_IDS_RAW"
  ) > >(tee -a "$RUN_LOG_DIR/${label}.${method}.driver.log") 2>&1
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
    --project-root "$ROOT" \
    --msa-root "$ROOT/msa_runs"
}

run_summary_esmfold() {
  "$ENV_BIN/python" "$ROOT/scripts/summarize_esmfold_vs_single_sequence.py" \
    --project-root "$ROOT" \
    --msa-root "$ROOT/msa_runs" \
    --esmfold-root "$ROOT/esmfold_runs"
}

run_summary_msa_esmfold() {
  "$ENV_BIN/python" "$ROOT/scripts/summarize_msa_vs_esmfold.py" \
    --project-root "$ROOT"
}

run_summary_export() {
  "$ENV_BIN/python" "$ROOT/scripts/export_benchmark_summary_files.py" \
    --project-root "$ROOT"
}

rebuild_summaries() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "DRY_RUN summaries"
    return
  fi
  workflow_run_stage \
    "global::summary::msa_vs_single" global summary msa_vs_single \
    "$WORKFLOW_CHECKPOINT_VERSION|summary|msa_vs_single|$(workflow_source_stamp "$ROOT/scripts/summarize_msa_vs_single_sequence.py")" \
    "$RUN_LOG_DIR/summary_msa_vs_single.log" summary_msa_ready 0 "" \
    run_summary_msa
  workflow_run_stage \
    "global::summary::esmfold_vs_single" global summary esmfold_vs_single \
    "$WORKFLOW_CHECKPOINT_VERSION|summary|esmfold_vs_single|$(workflow_source_stamp "$ROOT/scripts/summarize_esmfold_vs_single_sequence.py")" \
    "$RUN_LOG_DIR/summary_esmfold_vs_single.log" summary_esmfold_ready 0 "" \
    run_summary_esmfold
  workflow_run_stage \
    "global::summary::msa_vs_esmfold" global summary msa_vs_esmfold \
    "$WORKFLOW_CHECKPOINT_VERSION|summary|msa_vs_esmfold|$(workflow_source_stamp "$ROOT/scripts/summarize_msa_vs_esmfold.py")" \
    "$RUN_LOG_DIR/summary_msa_vs_esmfold.log" summary_msa_esmfold_ready 0 "" \
    run_summary_msa_esmfold
  workflow_run_stage \
    "global::summary::export" global summary export \
    "$WORKFLOW_CHECKPOINT_VERSION|summary|export|$(workflow_source_stamp "$ROOT/scripts/export_benchmark_summary_files.py")" \
    "$RUN_LOG_DIR/summary_export.log" summary_export_ready 0 "" \
    run_summary_export
}

WORKFLOW_LOCK_DIR="$RUN_LOG_DIR/complete_three_mode_benchmarks.lock"
WORKFLOW_LOCK_OWNED=0

acquire_workflow_lock() {
  if mkdir "$WORKFLOW_LOCK_DIR" 2>/dev/null; then
    printf '%s\n' "$$" >"$WORKFLOW_LOCK_DIR/pid"
    printf '%s\n' "$(timestamp)" >"$WORKFLOW_LOCK_DIR/started_at"
    WORKFLOW_LOCK_OWNED=1
    return 0
  fi

  local owner=""
  if [[ -f "$WORKFLOW_LOCK_DIR/pid" ]]; then
    owner="$(tr -d '[:space:]' <"$WORKFLOW_LOCK_DIR/pid")"
  fi
  if [[ "$owner" =~ ^[0-9]+$ ]] && kill -0 "$owner" 2>/dev/null; then
    echo "A benchmark workflow is already running (pid=$owner): $WORKFLOW_LOCK_DIR" >&2
    return 1
  fi
  echo "Removing stale benchmark workflow lock: $WORKFLOW_LOCK_DIR" >&2
  rm -f "$WORKFLOW_LOCK_DIR/pid" "$WORKFLOW_LOCK_DIR/started_at"
  rmdir "$WORKFLOW_LOCK_DIR" 2>/dev/null || true
  mkdir "$WORKFLOW_LOCK_DIR"
  printf '%s\n' "$$" >"$WORKFLOW_LOCK_DIR/pid"
  printf '%s\n' "$(timestamp)" >"$WORKFLOW_LOCK_DIR/started_at"
  WORKFLOW_LOCK_OWNED=1
}

release_workflow_lock() {
  if [[ "$WORKFLOW_LOCK_OWNED" == "1" ]]; then
    rm -f "$WORKFLOW_LOCK_DIR/pid" "$WORKFLOW_LOCK_DIR/started_at"
    rmdir "$WORKFLOW_LOCK_DIR" 2>/dev/null || true
    WORKFLOW_LOCK_OWNED=0
  fi
}

workflow_on_exit() {
  local exit_code="$?"
  trap - EXIT
  if [[ -f "$WORKFLOW_STATE_FILE" ]]; then
    local run_status=failed
    [[ "$exit_code" == "0" ]] && run_status=succeeded
    workflow_state_cmd close \
      --state "$WORKFLOW_STATE_FILE" \
      --workflow "$WORKFLOW_NAME" \
      --status "$run_status" \
      --exit-code "$exit_code" \
      --message "workflow exited with code $exit_code" \
      >/dev/null 2>&1 || true
  fi
  release_workflow_lock
  exit "$exit_code"
}

build_workflow_plan() {
  local plan_args=()
  local spec
  for spec in "${TARGET_SPECS[@]}"; do
    local label="${spec%%:*}"
    plan_args+=(--task "$(workflow_task_spec "$label::no_msa::pdb_dssp" "$label" no_msa pdb_dssp)")
    plan_args+=(--task "$(workflow_task_spec "$label::no_msa::prediction" "$label" no_msa prediction)")
    plan_args+=(--task "$(workflow_task_spec "$label::no_msa::index" "$label" no_msa index)")
    plan_args+=(--task "$(workflow_task_spec "$label::no_msa::af2_dssp" "$label" no_msa af2_dssp)")
    plan_args+=(--task "$(workflow_task_spec "$label::no_msa::evaluation" "$label" no_msa evaluation)")
    plan_args+=(--task "$(workflow_task_spec "$label::msa::prepare" "$label" msa prepare)")
    plan_args+=(--task "$(workflow_task_spec "$label::msa::pdb_dssp" "$label" msa pdb_dssp)")
    plan_args+=(--task "$(workflow_task_spec "$label::msa::prediction" "$label" msa prediction)")
    plan_args+=(--task "$(workflow_task_spec "$label::msa::index" "$label" msa index)")
    plan_args+=(--task "$(workflow_task_spec "$label::msa::af2_dssp" "$label" msa af2_dssp)")
    plan_args+=(--task "$(workflow_task_spec "$label::msa::evaluation" "$label" msa evaluation)")
    plan_args+=(--task "$(workflow_task_spec "$label::esmfold::prepare" "$label" esmfold prepare)")
    plan_args+=(--task "$(workflow_task_spec "$label::esmfold::prediction" "$label" esmfold prediction)")
    plan_args+=(--task "$(workflow_task_spec "$label::esmfold::index" "$label" esmfold index)")
    plan_args+=(--task "$(workflow_task_spec "$label::esmfold::af2_dssp" "$label" esmfold af2_dssp)")
    plan_args+=(--task "$(workflow_task_spec "$label::esmfold::evaluation" "$label" esmfold evaluation)")
  done
  plan_args+=(--task "$(workflow_task_spec global::summary::msa_vs_single global summary msa_vs_single)")
  plan_args+=(--task "$(workflow_task_spec global::summary::esmfold_vs_single global summary esmfold_vs_single)")
  plan_args+=(--task "$(workflow_task_spec global::summary::msa_vs_esmfold global summary msa_vs_esmfold)")
  plan_args+=(--task "$(workflow_task_spec global::summary::export global summary export)")
  workflow_state_plan "${plan_args[@]}"
}

main() {
  cd "$ROOT"
  mkdir -p "$RUN_LOG_DIR"
  acquire_workflow_lock
  trap workflow_on_exit EXIT
  if [[ ! -x "$MSA_WORKER" || ! -x "$ESMFOLD_WORKER" ]]; then
    echo "Required worker script is not executable." >&2
    echo "MSA worker: $MSA_WORKER" >&2
    echo "ESMFold worker: $ESMFOLD_WORKER" >&2
    exit 2
  fi

  {
    echo "root=$ROOT"
    echo "gpu_ids=$GPU_IDS_RAW"
    echo "dry_run=$DRY_RUN"
    echo "overwrite_existing_results=$OVERWRITE_EXISTING_RESULTS"
    echo "include_fixcheck=$INCLUDE_FIXCHECK"
    echo "progress_poll_seconds=$PROGRESS_POLL_SECONDS"
    echo "gpu_memory_scheduler_enabled=$GPU_MEMORY_SCHEDULER_ENABLED"
    echo "gpu_memory_poll_seconds=$GPU_MEMORY_POLL_SECONDS"
    echo "gpu_memory_wait_timeout_seconds=$GPU_MEMORY_WAIT_TIMEOUT_SECONDS"
    echo "gpu_memory_safety_margin_mib=$GPU_MEMORY_SAFETY_MARGIN_MIB"
    echo "gpu_memory_no_msa_formula=${GPU_MEMORY_NO_MSA_BASE_MIB}+${GPU_MEMORY_NO_MSA_QUADRATIC}*length^2"
    echo "gpu_memory_msa_formula=${GPU_MEMORY_MSA_BASE_MIB}+${GPU_MEMORY_MSA_QUADRATIC}*length^2"
    echo "gpu_memory_esmfold_formula=${GPU_MEMORY_ESMFOLD_BASE_MIB}+${GPU_MEMORY_ESMFOLD_QUADRATIC}*length^2 (ESMFOLD_CHUNK_SIZE default=64)"
    echo "workflow_state_file=$WORKFLOW_STATE_FILE"
    echo "workflow_run_id=$WORKFLOW_RUN_ID"
    echo "started_at=$(timestamp)"
  } >"$RUN_LOG_DIR/complete_three_mode_benchmarks.env"

  build_target_specs
  build_workflow_plan
  for spec in "${TARGET_SPECS[@]}"; do
    local label="${spec%%:*}"
    local source_workspace="${spec#*:}"
    if ! workspace_ready "$source_workspace"; then
      echo "Skipping $label; source workspace is incomplete: $source_workspace" >&2
      continue
    fi
    run_no_msa_workspace "$label" "$source_workspace"
    run_worker_logged "$label" "msa" "$source_workspace" "$ROOT/msa_runs/$label" "$MSA_LARGE_WORKSPACE_TARGET_THRESHOLD" "$MSA_WORKER"
    run_worker_logged "$label" "esmfold" "$source_workspace" "$ROOT/esmfold_runs/$label" "$ESMFOLD_LARGE_WORKSPACE_TARGET_THRESHOLD" "$ESMFOLD_WORKER"
  done

  rebuild_summaries
  echo "[$(timestamp)] three-mode completion finished."
}

main "$@"
