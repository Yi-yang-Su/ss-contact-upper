#!/usr/bin/env bash

# Shared state and progress helpers for the benchmark drivers.  The library
# intentionally has no project-specific output paths; callers provide them.

WORKFLOW_CHECKPOINT_VERSION="${WORKFLOW_CHECKPOINT_VERSION:-3}"
WORKFLOW_NAME="${WORKFLOW_NAME:-three-mode-benchmark-completion}"
WORKFLOW_STATE_PY="${WORKFLOW_STATE_PY:-${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}/scripts/benchmark_workflow_state.py}"
WORKFLOW_STATE_FILE="${WORKFLOW_STATE_FILE:-}"
WORKFLOW_RUN_ID="${WORKFLOW_RUN_ID:-}"
PROGRESS_POLL_SECONDS="${PROGRESS_POLL_SECONDS:-60}"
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
GPU_MEMORY_LOCK_DIR="${GPU_MEMORY_LOCK_DIR:-/tmp/ss_upper_limit_gpu_locks}"
WORKFLOW_GPU_DEVICE=""
WORKFLOW_GPU_LOCK_FD=""
WORKFLOW_STAGE_RAN=0

workflow_timestamp() {
  date --iso-8601=seconds
}

workflow_normalize_poll_seconds() {
  if [[ ! "${PROGRESS_POLL_SECONDS:-60}" =~ ^[0-9]+$ ]] || [[ "${PROGRESS_POLL_SECONDS:-60}" -lt 1 ]]; then
    PROGRESS_POLL_SECONDS=60
  fi
}

workflow_state_cmd() {
  "$ENV_BIN/python" "$WORKFLOW_STATE_PY" "$@"
}

workflow_task_spec() {
  local key="$1"
  local label="$2"
  local method="$3"
  local stage="$4"
  printf '%s|%s|%s|%s' "$key" "$label" "$method" "$stage"
}

workflow_state_plan() {
  local reset_flag=()
  if [[ "${RESET_CHECKPOINT:-0}" == "1" ]]; then
    reset_flag=(--reset)
  fi
  workflow_state_cmd plan \
    --state "$WORKFLOW_STATE_FILE" \
    --workflow "$WORKFLOW_NAME" \
    --run-id "$WORKFLOW_RUN_ID" \
    "${reset_flag[@]}" \
    "$@"
}

workflow_state_ensure_tasks() {
  workflow_state_cmd ensure \
    --state "$WORKFLOW_STATE_FILE" \
    --workflow "$WORKFLOW_NAME" \
    --run-id "$WORKFLOW_RUN_ID" \
    "$@"
}

workflow_progress() {
  if [[ -f "$WORKFLOW_STATE_FILE" ]]; then
    workflow_state_cmd progress --state "$WORKFLOW_STATE_FILE" "$@" || true
  fi
}

workflow_task_is_complete() {
  local key="$1"
  local signature="$2"
  if [[ "${FORCE_CHECKPOINT:-0}" == "1" || "${OVERWRITE_EXISTING_RESULTS:-0}" == "1" ]]; then
    return 1
  fi
  workflow_state_cmd check \
    --state "$WORKFLOW_STATE_FILE" \
    --task "$key" \
    --signature "$signature" \
    >/dev/null 2>&1
}

workflow_state_start() {
  local key="$1"
  local signature="$2"
  local log_file="$3"
  local command_text="$4"
  workflow_state_cmd start \
    --state "$WORKFLOW_STATE_FILE" \
    --workflow "$WORKFLOW_NAME" \
    --task "$key" \
    --signature "$signature" \
    --log "$log_file" \
    --command "$command_text"
}

workflow_state_finish() {
  local key="$1"
  local status="$2"
  local signature="$3"
  local exit_code="$4"
  local message="$5"
  workflow_state_cmd finish \
    --state "$WORKFLOW_STATE_FILE" \
    --workflow "$WORKFLOW_NAME" \
    --task "$key" \
    --status "$status" \
    --signature "$signature" \
    --exit-code "$exit_code" \
    --message "$message" \
    >/dev/null
}

workflow_state_invalidate_tasks() {
  local reason="$1"
  shift
  local args=(
    invalidate
    --state "$WORKFLOW_STATE_FILE"
    --workflow "$WORKFLOW_NAME"
    --reason "$reason"
  )
  local key
  for key in "$@"; do
    args+=(--task "$key")
  done
  workflow_state_cmd "${args[@]}"
}

workflow_count_done_files() {
  local root="$1"
  if [[ ! -d "$root" ]]; then
    echo 0
    return
  fi
  "$ENV_BIN/python" - "$root" <<'PY'
from __future__ import annotations

import os
import sys
from pathlib import Path

root = Path(sys.argv[1])

def count_markers(path: Path) -> int:
    with os.scandir(path) as entries:
        return sum(entry.name.endswith(".done.txt") for entry in entries)

count = count_markers(root)
with os.scandir(root) as entries:
    split_dirs = [Path(entry.path) for entry in entries if entry.name.startswith("gpu") and entry.is_dir()]
count += sum(count_markers(path) for path in split_dirs)
print(count)
PY
}

workflow_gpu_memory_requirement() {
  local mode="$1"
  local fasta="$2"
  local base
  local quadratic
  local minimum
  case "$mode" in
    no_msa)
      base="$GPU_MEMORY_NO_MSA_BASE_MIB"
      quadratic="$GPU_MEMORY_NO_MSA_QUADRATIC"
      minimum="$GPU_MEMORY_NO_MSA_MIN_MIB"
      ;;
    msa)
      base="$GPU_MEMORY_MSA_BASE_MIB"
      quadratic="$GPU_MEMORY_MSA_QUADRATIC"
      minimum="$GPU_MEMORY_MSA_MIN_MIB"
      ;;
    esmfold)
      base="$GPU_MEMORY_ESMFOLD_BASE_MIB"
      quadratic="$GPU_MEMORY_ESMFOLD_QUADRATIC"
      minimum="$GPU_MEMORY_ESMFOLD_MIN_MIB"
      ;;
    *)
      echo "Unknown GPU memory estimation mode: $mode" >&2
      return 2
      ;;
  esac

  "$ENV_BIN/python" - "$fasta" "$base" "$quadratic" "$minimum" "$GPU_MEMORY_SAFETY_MARGIN_MIB" <<'PY'
from __future__ import annotations

import math
import sys
from pathlib import Path

fasta = Path(sys.argv[1])
base, quadratic, minimum, margin = map(float, sys.argv[2:])
maximum = 0
current = 0
for raw_line in fasta.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line:
        continue
    if line.startswith(">"):
        maximum = max(maximum, current)
        current = 0
    else:
        current += len(line)
maximum = max(maximum, current)
if maximum <= 0:
    raise SystemExit(f"No FASTA sequences found: {fasta}")
estimated = max(minimum, base + quadratic * maximum * maximum) + margin
print(maximum, math.ceil(estimated))
PY
}

workflow_release_gpu() {
  if [[ -n "$WORKFLOW_GPU_LOCK_FD" ]]; then
    flock -u "$WORKFLOW_GPU_LOCK_FD" 2>/dev/null || true
    eval "exec ${WORKFLOW_GPU_LOCK_FD}>&-"
  fi
  WORKFLOW_GPU_LOCK_FD=""
  WORKFLOW_GPU_DEVICE=""
}

workflow_acquire_gpu() {
  local mode="$1"
  local fasta="$2"
  local label="$3"
  shift 3
  local candidates=("$@")

  WORKFLOW_GPU_DEVICE=""
  WORKFLOW_GPU_LOCK_FD=""
  if [[ "${candidates[0]:-}" == "cpu" ]]; then
    WORKFLOW_GPU_DEVICE="cpu"
    return 0
  fi
  if [[ "$GPU_MEMORY_SCHEDULER_ENABLED" != "1" ]]; then
    WORKFLOW_GPU_DEVICE="${candidates[0]}"
    echo "[$label] GPU memory scheduler disabled; using device $WORKFLOW_GPU_DEVICE."
    return 0
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[$label] nvidia-smi is unavailable; cannot schedule by free GPU memory." >&2
    return 2
  fi
  if [[ ! "$GPU_MEMORY_POLL_SECONDS" =~ ^[1-9][0-9]*$ ]] \
    || [[ ! "$GPU_MEMORY_WAIT_TIMEOUT_SECONDS" =~ ^[0-9]+$ ]]; then
    echo "[$label] GPU memory poll/timeout settings must be integers." >&2
    return 2
  fi

  local maximum_length
  local required_mib
  read -r maximum_length required_mib < <(workflow_gpu_memory_requirement "$mode" "$fasta")
  mkdir -p "$GPU_MEMORY_LOCK_DIR"
  local started_epoch
  started_epoch="$(date +%s)"
  echo "[$label] estimated GPU memory: ${required_mib} MiB (mode=$mode, max_length=$maximum_length, safety_margin=${GPU_MEMORY_SAFETY_MARGIN_MIB} MiB)."

  while true; do
    local query
    if ! query="$(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null)"; then
      echo "[$label] failed to query GPU memory with nvidia-smi; retrying in ${GPU_MEMORY_POLL_SECONDS}s." >&2
      sleep "$GPU_MEMORY_POLL_SECONDS"
      continue
    fi

    local ranked=()
    local status_parts=()
    local candidate
    for candidate in "${candidates[@]}"; do
      if [[ ! "$candidate" =~ ^[0-9]+$ ]]; then
        echo "[$label] unsupported GPU id '$candidate'; numeric indices are required." >&2
        return 2
      fi
      local row
      row="$(awk -F',' -v wanted="$candidate" '{gsub(/[[:space:]]/, "", $1); if ($1 == wanted) {gsub(/[[:space:]]/, "", $2); gsub(/[[:space:]]/, "", $3); print $2, $3; exit}}' <<<"$query")"
      local free_mib="${row%% *}"
      local total_mib="${row#* }"
      if [[ -z "$row" || ! "$free_mib" =~ ^[0-9]+$ || ! "$total_mib" =~ ^[0-9]+$ ]]; then
        status_parts+=("gpu${candidate}=unavailable")
        continue
      fi
      ranked+=("$candidate $free_mib $total_mib")
      status_parts+=("gpu${candidate}=${free_mib}/${total_mib}MiB")
    done

    local max_total=0
    local item
    for item in "${ranked[@]}"; do
      local item_total="${item##* }"
      (( item_total > max_total )) && max_total="$item_total"
    done
    if (( max_total > 0 && required_mib > max_total )); then
      echo "[$label] estimated requirement ${required_mib} MiB exceeds every candidate GPU (largest=${max_total} MiB). Adjust the mode-specific GPU_MEMORY_* settings if the estimate is too conservative." >&2
      return 2
    fi

    while read -r candidate free_mib total_mib; do
      [[ -n "$candidate" ]] || continue
      local lock_fd
      exec {lock_fd}>"$GPU_MEMORY_LOCK_DIR/gpu${candidate}.lock"
      if flock -n "$lock_fd"; then
        if (( free_mib >= required_mib )); then
          WORKFLOW_GPU_DEVICE="$candidate"
          WORKFLOW_GPU_LOCK_FD="$lock_fd"
          echo "[$label] acquired GPU $candidate: free=${free_mib} MiB, required=${required_mib} MiB, total=${total_mib} MiB."
          return 0
        fi
        flock -u "$lock_fd" 2>/dev/null || true
      fi
      eval "exec ${lock_fd}>&-"
    done < <(printf '%s\n' "${ranked[@]}" | sort -k2,2nr)

    local elapsed=$(( $(date +%s) - started_epoch ))
    echo "[$label] waiting for GPU memory: required=${required_mib} MiB; ${status_parts[*]}; elapsed=${elapsed}s."
    if (( GPU_MEMORY_WAIT_TIMEOUT_SECONDS > 0 && elapsed >= GPU_MEMORY_WAIT_TIMEOUT_SECONDS )); then
      echo "[$label] timed out waiting for sufficient GPU memory after ${elapsed}s." >&2
      return 1
    fi
    sleep "$GPU_MEMORY_POLL_SECONDS"
  done
}

workflow_fasta_pending() {
  local input_fasta="$1"
  local output_fasta="$2"
  local output_root="$3"
  "$ENV_BIN/python" - "$input_fasta" "$output_fasta" "$output_root" <<'PY'
from __future__ import annotations

import re
import sys
from pathlib import Path

input_path, output_path, output_root = map(Path, sys.argv[1:])
done_paths = list(output_root.glob("*.done.txt")) if output_root.exists() else []
if output_root.exists() and not done_paths:
    done_paths = list(output_root.rglob("*.done.txt"))
done_names = {path.name for path in done_paths}

def safe_stem(target_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", target_id)

records: list[tuple[str, list[str]]] = []
header: str | None = None
sequence: list[str] = []
for raw_line in input_path.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line:
        continue
    if line.startswith(">"):
        if header is not None:
            records.append((header, sequence))
        header = line
        sequence = []
    else:
        sequence.append(line)
if header is not None:
    records.append((header, sequence))

pending: list[tuple[str, list[str]]] = []
target_stems = {safe_stem(header[1:].split()[0]) for header, _ in records}
finished_stems = {
    stem
    for stem in target_stems
    if f"{stem}.done.txt" in done_names
    or any(name.startswith(f"{stem}_") for name in done_names)
}
for header, sequence in records:
    target_id = header[1:].split()[0]
    stem = safe_stem(target_id)
    if stem not in finished_stems:
        pending.append((header, sequence))

output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8") as handle:
    for header, sequence in pending:
        handle.write(header + "\n")
        handle.write("\n".join(sequence) + "\n")
print(len(pending))
PY
}

workflow_tsv_row_count() {
  local path="$1"
  if [[ ! -s "$path" ]]; then
    echo 0
    return
  fi
  awk 'NR > 1 {count++} END {print count + 0}' "$path"
}

workflow_json_valid() {
  local path="$1"
  [[ -s "$path" ]] || return 1
  "$ENV_BIN/python" - "$path" <<'PY' >/dev/null 2>&1
from __future__ import annotations

import json
import sys
from pathlib import Path

json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
PY
}

workflow_source_stamp() {
  local path
  for path in "$@"; do
    stat -c '%n:%Y:%s' "$path" 2>/dev/null || printf '%s:missing\n' "$path"
  done | tr '\n' ','
}

workflow_command_text() {
  local item
  for item in "$@"; do
    printf '%q ' "$item"
  done
}

workflow_emit_heartbeat() {
  local label="$1"
  local method="$2"
  local stage="$3"
  local started_epoch="$4"
  local log_file="$5"
  local expected="$6"
  local progress_root="$7"
  local elapsed=$(( $(date +%s) - started_epoch ))
  local log_size=0
  if [[ -f "$log_file" ]]; then
    log_size="$(stat -c '%s' "$log_file" 2>/dev/null || echo 0)"
  fi
  local target_text=""
  if [[ -n "$progress_root" && "$expected" -gt 0 ]]; then
    local done_count
    done_count="$(workflow_count_done_files "$progress_root")"
    local percent
    percent="$(awk -v done="$done_count" -v total="$expected" 'BEGIN {
      value = 100 * done / total
      if (done < total && value >= 99.995) value = 99.99
      printf "%.2f", value
    }')"
    target_text=" targets=${done_count}/${expected} (${percent}%)"
  fi
  printf '[%s] %s/%s/%s running: elapsed=%ss%s log_bytes=%s\n' \
    "$(workflow_timestamp)" "$label" "$method" "$stage" "$elapsed" "$target_text" "$log_size"
  workflow_progress
}

workflow_process_alive() {
  local pid="$1"
  kill -0 "$pid" 2>/dev/null || return 1
  if [[ -r "/proc/$pid/stat" ]] && [[ "$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null)" == "Z" ]]; then
    return 1
  fi
  return 0
}

# Run one resumable stage.  The final seven arguments describe the checkpoint;
# all remaining arguments are the command or shell function to execute.
workflow_run_stage() {
  local key="$1"
  local label="$2"
  local method="$3"
  local stage="$4"
  local signature="$5"
  local log_file="$6"
  local validator="$7"
  local expected="$8"
  local progress_root="$9"
  shift 9
  WORKFLOW_STAGE_RAN=0

  workflow_normalize_poll_seconds
  mkdir -p "$(dirname "$log_file")"

  if workflow_task_is_complete "$key" "$signature" && "$validator" >/dev/null 2>&1; then
    printf '[%s] %s/%s/%s checkpoint complete; skipping.\n' \
      "$(workflow_timestamp)" "$label" "$method" "$stage"
    workflow_progress
    return 0
  fi

  local command_text
  command_text="$(workflow_command_text "$@")"
  workflow_state_start "$key" "$signature" "$log_file" "$command_text"
  printf '[%s] %s/%s/%s started; log=%s\n' \
    "$(workflow_timestamp)" "$label" "$method" "$stage" "$log_file"
  workflow_progress

  local started_epoch
  started_epoch="$(date +%s)"
  local pid
  local status=0
  (
    "$@"
  ) >"$log_file" 2>&1 &
  pid=$!

  while workflow_process_alive "$pid"; do
    workflow_emit_heartbeat "$label" "$method" "$stage" "$started_epoch" "$log_file" "$expected" "$progress_root"
    local waited=0
    while [[ "$waited" -lt "$PROGRESS_POLL_SECONDS" ]]; do
      workflow_process_alive "$pid" || break
      sleep 1 || true
      waited=$((waited + 1))
    done
  done
  wait "$pid" || status=$?
  WORKFLOW_STAGE_RAN=1

  local message=""
  if [[ "$status" == "0" ]]; then
    if ! "$validator" >/dev/null 2>&1; then
      status=1
      message="command exited successfully but output validation failed"
    else
      message="stage completed"
    fi
  else
    message="stage command failed; see $log_file"
  fi

  if [[ "$status" == "0" ]]; then
    workflow_state_finish "$key" succeeded "$signature" 0 "$message" || true
    printf '[%s] %s/%s/%s succeeded.\n' \
      "$(workflow_timestamp)" "$label" "$method" "$stage"
    workflow_progress
    return 0
  fi

  workflow_state_finish "$key" failed "$signature" "$status" "$message" || true
  printf '[%s] %s/%s/%s FAILED (exit=%s). %s\n' \
    "$(workflow_timestamp)" "$label" "$method" "$stage" "$status" "$message" >&2
  workflow_progress --verbose
  return "$status"
}
