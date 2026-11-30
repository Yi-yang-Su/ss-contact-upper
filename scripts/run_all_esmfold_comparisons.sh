#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-./research}"
DEST_ROOT="${DEST_ROOT:-$ROOT/esmfold_runs}"
GPU_IDS_RAW="${1:-${GPU_IDS:-0,1}}"
WORKER="$ROOT/scripts/run_esmfold_workspace.sh"
PYTHON="${PYTHON:-${ENV_BIN:-./external/conda/envs/ss_upper_limit/bin}/python}"
LARGE_WORKSPACE_TARGET_THRESHOLD="${LARGE_WORKSPACE_TARGET_THRESHOLD:-300}"
PROGRESS_POLL_SECONDS="${PROGRESS_POLL_SECONDS:-60}"

if [[ ! -x "$WORKER" ]]; then
  echo "Worker script is not executable: $WORKER" >&2
  exit 2
fi

normalize_devices() {
  printf '%s\n' "$1" | tr ',' ' ' | xargs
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

workspace_is_ready() {
  local workspace="$1"
  [[ -f "$workspace/outputs/phase1/nonredundant_targets.tsv" ]] \
    && [[ -f "$workspace/outputs/phase1/nonredundant_targets.fasta" ]] \
    && [[ -f "$workspace/outputs/phase3/dssp_pdb_manifest.tsv" ]]
}

add_workspace_if_ready() {
  local label="$1"
  local source_workspace="$2"
  if workspace_is_ready "$source_workspace"; then
    WORKSPACES+=("$label:$source_workspace")
  else
    echo "Skipping $label; source workspace is incomplete: $source_workspace" | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log"
  fi
}

timestamp() {
  date --iso-8601=seconds
}

run_worker_logged() {
  local label="$1"
  local source_workspace="$2"
  local esmfold_workspace="$3"
  local device="$4"
  local split="$5"
  local log_file="$DEST_ROOT/logs/${label}.driver.log"

  mkdir -p "$(dirname "$log_file")"
  (
    WORKSPACE_LABEL="$label" \
    SPLIT_FASTA="$split" \
    GPU_IDS="$GPU_IDS" \
    PROGRESS_POLL_SECONDS="$PROGRESS_POLL_SECONDS" \
    "$WORKER" "$source_workspace" "$esmfold_workspace" "$device"
  ) > >(tee -a "$log_file") 2>&1
}

GPU_IDS="$(normalize_devices "$GPU_IDS_RAW")"
read -r -a GPU_LIST <<<"$GPU_IDS"
if [[ "${#GPU_LIST[@]}" -eq 0 ]]; then
  echo "No GPU device IDs supplied." >&2
  exit 2
fi

mkdir -p "$DEST_ROOT/logs"

WORKSPACES=()
add_workspace_if_ready "main_run" "$ROOT"
add_workspace_if_ready "ready_run" "$ROOT/ready_run"
if [[ -d "$ROOT/benchmarks" ]]; then
  while IFS= read -r -d '' benchmark_workspace; do
    label="$(basename "$benchmark_workspace")"
    if [[ "$label" == *_fixcheck && "${INCLUDE_FIXCHECK:-0}" != "1" ]]; then
      continue
    fi
    if ! workspace_is_ready "$benchmark_workspace"; then
      continue
    fi
    add_workspace_if_ready "$label" "$benchmark_workspace"
  done < <(find "$ROOT/benchmarks" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
fi

{
  echo "root=$ROOT"
  echo "dest_root=$DEST_ROOT"
  echo "gpu_ids=$GPU_IDS"
  echo "started_at=$(timestamp)"
  echo "large_workspace_target_threshold=$LARGE_WORKSPACE_TARGET_THRESHOLD"
  echo "esmfold_num_recycles=${ESMFOLD_NUM_RECYCLES:-4}"
  echo "esmfold_chunk_size=${ESMFOLD_CHUNK_SIZE:-}"
  echo "esmfold_max_sequence_length=${ESMFOLD_MAX_SEQUENCE_LENGTH:-0}"
  echo "esmfold_target_limit=${ESMFOLD_TARGET_LIMIT:-0}"
} >"$DEST_ROOT/logs/run_all_esmfold_comparisons.env"

ALL_LABELS=()
ALL_SOURCES=()
ALL_COUNTS=()
LARGE_LABELS=()
LARGE_SOURCES=()
LARGE_COUNTS=()
SMALL_LABELS=()
SMALL_SOURCES=()
SMALL_COUNTS=()

for spec in "${WORKSPACES[@]}"; do
  label="${spec%%:*}"
  source_workspace="${spec#*:}"
  targets_tsv="$source_workspace/outputs/phase1/nonredundant_targets.tsv"
  targets_fasta="$source_workspace/outputs/phase1/nonredundant_targets.fasta"
  truth_manifest="$source_workspace/outputs/phase3/dssp_pdb_manifest.tsv"

  if [[ ! -f "$targets_fasta" || ! -f "$targets_tsv" || ! -f "$truth_manifest" ]]; then
    echo "Skipping $label; source workspace is incomplete: $source_workspace" | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log"
    continue
  fi

  count="$(count_tsv_rows "$targets_tsv")"
  ALL_LABELS+=("$label")
  ALL_SOURCES+=("$source_workspace")
  ALL_COUNTS+=("$count")

  if [[ "$count" -ge "$LARGE_WORKSPACE_TARGET_THRESHOLD" && "${#GPU_LIST[@]}" -ge 2 && "${GPU_LIST[0]}" != "cpu" ]]; then
    LARGE_LABELS+=("$label")
    LARGE_SOURCES+=("$source_workspace")
    LARGE_COUNTS+=("$count")
  else
    SMALL_LABELS+=("$label")
    SMALL_SOURCES+=("$source_workspace")
    SMALL_COUNTS+=("$count")
  fi
done

TOTAL="${#ALL_LABELS[@]}"
COMPLETED=0

echo "[$(timestamp)] ESMFold comparison plan: $TOTAL workspaces; ${#LARGE_LABELS[@]} large split runs; ${#SMALL_LABELS[@]} small/medium queued runs." | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log"
echo "[$(timestamp)] Devices: $GPU_IDS" | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log"

for idx in "${!LARGE_LABELS[@]}"; do
  label="${LARGE_LABELS[$idx]}"
  source_workspace="${LARGE_SOURCES[$idx]}"
  count="${LARGE_COUNTS[$idx]}"
  esmfold_workspace="$DEST_ROOT/$label"

  echo "[$(timestamp)] [$((COMPLETED + 1))/$TOTAL] Large split run: $label ($count targets) -> $esmfold_workspace" | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log"
  run_worker_logged "$label" "$source_workspace" "$esmfold_workspace" "$GPU_IDS_RAW" "1"
  COMPLETED=$((COMPLETED + 1))
  echo "[$(timestamp)] [$COMPLETED/$TOTAL] Finished: $label" | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log"
done

small_idx=0
while [[ "$small_idx" -lt "${#SMALL_LABELS[@]}" ]]; do
  pids=()
  pid_labels=()
  batch_slots="${#GPU_LIST[@]}"
  if [[ "${GPU_LIST[0]}" == "cpu" ]]; then
    batch_slots=1
  fi

  for slot in $(seq 0 $((batch_slots - 1))); do
    if [[ "$small_idx" -ge "${#SMALL_LABELS[@]}" ]]; then
      break
    fi

    label="${SMALL_LABELS[$small_idx]}"
    source_workspace="${SMALL_SOURCES[$small_idx]}"
    count="${SMALL_COUNTS[$small_idx]}"
    device="${GPU_LIST[$slot]}"
    esmfold_workspace="$DEST_ROOT/$label"

    echo "[$(timestamp)] [$((COMPLETED + ${#pids[@]} + 1))/$TOTAL] Queued run: $label ($count targets) on device $device -> $esmfold_workspace" | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log"
    run_worker_logged "$label" "$source_workspace" "$esmfold_workspace" "$device" "0" &
    pids+=("$!")
    pid_labels+=("$label")
    small_idx=$((small_idx + 1))
  done

  failed=0
  for idx in "${!pids[@]}"; do
    if wait "${pids[$idx]}"; then
      COMPLETED=$((COMPLETED + 1))
      echo "[$(timestamp)] [$COMPLETED/$TOTAL] Finished: ${pid_labels[$idx]}" | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log"
    else
      echo "[$(timestamp)] Failed: ${pid_labels[$idx]}" | tee -a "$DEST_ROOT/logs/run_all_esmfold_comparisons.log" >&2
      failed=1
    fi
  done
  if [[ "$failed" != "0" ]]; then
    exit 1
  fi
done

"$PYTHON" "$ROOT/scripts/summarize_esmfold_vs_single_sequence.py" \
  --project-root "$ROOT" \
  --msa-root "$ROOT/msa_runs" \
  --esmfold-root "$DEST_ROOT" \
  >"$DEST_ROOT/logs/summarize_esmfold_vs_single_sequence.log" 2>&1

echo "[$(timestamp)] All ESMFold comparison workspaces finished under: $DEST_ROOT"
echo "Summary: $DEST_ROOT/reports/esmfold_vs_single_sequence_summary.md"
