#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <source_workspace_dir> <esmfold_workspace_dir> <gpu_id|gpu_ids|cpu>"
  echo
  echo "Environment overrides:"
  echo "  ENV_BIN=/path/to/conda/env/bin"
  echo "  GPU_IDS=0,1"
  echo "  SPLIT_FASTA=1"
  echo "  ESMFOLD_NUM_RECYCLES=4"
  echo "  ESMFOLD_CHUNK_SIZE=64"
  echo "  ESMFOLD_MAX_SEQUENCE_LENGTH=0"
  echo "  ESMFOLD_TARGET_LIMIT=0"
  echo "  OVERWRITE_EXISTING_RESULTS=0"
  echo "  ALLOW_PARAMETER_MISMATCH=0"
  echo "  SKIP_PREDICTION=0"
  echo "  GPU_MEMORY_SCHEDULER_ENABLED=1"
  echo "  GPU_MEMORY_POLL_SECONDS=60"
  echo "  GPU_MEMORY_WAIT_TIMEOUT_SECONDS=0"
  echo "  GPU_MEMORY_ESMFOLD_MIN_MIB=0"
  echo "  DRY_RUN=1"
  exit 1
fi

SOURCE_WORKSPACE="$(realpath -m "$1")"
ESMFOLD_WORKSPACE="$(realpath -m "$2")"
DEVICE_ARG="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(realpath -m "$SCRIPT_DIR/..")"
ENV_BIN="${ENV_BIN:-./external/conda/envs/ss_upper_limit/bin}"
SPLIT_FASTA="${SPLIT_FASTA:-0}"
GPU_IDS="${GPU_IDS:-$DEVICE_ARG}"
WORKSPACE_LABEL="${WORKSPACE_LABEL:-$(basename "$ESMFOLD_WORKSPACE")}"
PROGRESS_POLL_SECONDS="${PROGRESS_POLL_SECONDS:-60}"
ESMFOLD_NUM_RECYCLES="${ESMFOLD_NUM_RECYCLES:-4}"
ESMFOLD_CHUNK_SIZE="${ESMFOLD_CHUNK_SIZE:-64}"
ESMFOLD_MAX_SEQUENCE_LENGTH="${ESMFOLD_MAX_SEQUENCE_LENGTH:-0}"
ESMFOLD_TARGET_LIMIT="${ESMFOLD_TARGET_LIMIT:-0}"
OVERWRITE_EXISTING_RESULTS="${OVERWRITE_EXISTING_RESULTS:-0}"
ALLOW_PARAMETER_MISMATCH="${ALLOW_PARAMETER_MISMATCH:-0}"
SKIP_PREDICTION="${SKIP_PREDICTION:-0}"
DRY_RUN="${DRY_RUN:-0}"
WORKFLOW_NAME="${WORKFLOW_NAME:-three-mode-benchmark-completion}"
WORKFLOW_STATE_FILE="${WORKFLOW_STATE_FILE:-$ESMFOLD_WORKSPACE/logs/workflow.state.json}"
WORKFLOW_RUN_ID="${WORKFLOW_RUN_ID:-$(date +%Y%m%dT%H%M%S)-$$}"
WORKFLOW_STATE_PY="${WORKFLOW_STATE_PY:-$PROJECT_ROOT/scripts/benchmark_workflow_state.py}"

source "$SCRIPT_DIR/benchmark_workflow_lib.sh"

export PATH="$ENV_BIN:${PATH}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
unset DISPLAY
unset WAYLAND_DISPLAY

PARAM_FILE="$ESMFOLD_WORKSPACE/logs/esmfold_experiment_parameters.env"
DONE_MARKER="$ESMFOLD_WORKSPACE/logs/esmfold_workspace.done"
PRED_ROOT="$ESMFOLD_WORKSPACE/outputs/phase2/predicted_structures"

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "Required file is missing: $path" >&2
    exit 2
  fi
}

copy_file() {
  local src="$1"
  local dst="$2"
  require_file "$src"
  mkdir -p "$(dirname "$dst")"
  cp -a "$src" "$dst"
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

write_esmfold_config() {
  local src_config="$1"
  local dst_config="$2"
  "$ENV_BIN/python" - "$src_config" "$dst_config" "$ENV_BIN/python" "$PROJECT_ROOT/scripts/run_esmfold_predictions.py" "$ESMFOLD_NUM_RECYCLES" "$ESMFOLD_CHUNK_SIZE" "$ESMFOLD_MAX_SEQUENCE_LENGTH" <<'PY'
from __future__ import annotations

import sys
from pathlib import Path

src, dst, python_bin, runner, num_recycles, chunk_size, max_sequence_length = sys.argv[1:]
lines = Path(src).read_text(encoding="utf-8").splitlines()
replacement = [
    "prediction_command = [",
    f'  "{python_bin}",',
    f'  "{runner}",',
    '  "--input-fasta",',
    '  "{input_fasta}",',
    '  "--output-dir",',
    '  "{output_dir}",',
    '  "--device",',
    '  "auto",',
    '  "--num-recycles",',
    f'  "{num_recycles}",',
]
if chunk_size:
    replacement.extend(['  "--chunk-size",', f'  "{chunk_size}",'])
if max_sequence_length != "0":
    replacement.extend(['  "--max-sequence-length",', f'  "{max_sequence_length}",'])
replacement.extend(['  "--skip-existing",', "]"])

out: list[str] = []
i = 0
replaced = False
while i < len(lines):
    stripped = lines[i].strip()
    if stripped.startswith("prediction_command"):
        out.extend(replacement)
        replaced = True
        if "[" in lines[i] and "]" not in lines[i]:
            i += 1
            while i < len(lines) and lines[i].strip() != "]":
                i += 1
        i += 1
        continue
    out.append(lines[i])
    i += 1

if not replaced:
    out.extend(["", "[phase2]", *replacement])

Path(dst).write_text("\n".join(out) + "\n", encoding="utf-8")
PY
}

write_current_params() {
  local output="$1"
  {
    echo "source_workspace=$SOURCE_WORKSPACE"
    echo "esmfold_workspace=$ESMFOLD_WORKSPACE"
    echo "esmfold_num_recycles=$ESMFOLD_NUM_RECYCLES"
    echo "esmfold_chunk_size=$ESMFOLD_CHUNK_SIZE"
    echo "esmfold_max_sequence_length=$ESMFOLD_MAX_SEQUENCE_LENGTH"
    echo "esmfold_target_limit=$ESMFOLD_TARGET_LIMIT"
  } >"$output"
}

check_or_record_params() {
  local current="$ESMFOLD_WORKSPACE/logs/esmfold_experiment_parameters.current"
  write_current_params "$current"
  if [[ -f "$PARAM_FILE" ]] && ! "$ENV_BIN/python" - "$PARAM_FILE" "$current" "$ESMFOLD_WORKSPACE/logs/esmfold_experiment_parameters.diff" <<'PY'
from __future__ import annotations

import sys
from pathlib import Path

old_path, new_path, diff_path = map(Path, sys.argv[1:])

def load_env(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        data[key] = value
    return data

old = load_env(old_path)
new = load_env(new_path)
critical = [
    "source_workspace",
    "esmfold_num_recycles",
    "esmfold_max_sequence_length",
    "esmfold_target_limit",
]
mismatches = [
    (key, old.get(key, ""), new.get(key, ""))
    for key in critical
    if old.get(key, "") != new.get(key, "")
]
if mismatches:
    diff_path.write_text(
        "\n".join(f"{key}: old={old_value!r} new={new_value!r}" for key, old_value, new_value in mismatches) + "\n",
        encoding="utf-8",
    )
    raise SystemExit(1)
raise SystemExit(0)
PY
  then
    if [[ "$ALLOW_PARAMETER_MISMATCH" != "1" && "$OVERWRITE_EXISTING_RESULTS" != "1" ]]; then
      echo "Parameter mismatch for $WORKSPACE_LABEL. Refusing to mix outputs." >&2
      echo "See: $ESMFOLD_WORKSPACE/logs/esmfold_experiment_parameters.diff" >&2
      exit 3
    fi
  fi
  mv "$current" "$PARAM_FILE"
}

prepare_workspace() {
  require_file "$SOURCE_WORKSPACE/config.toml"
  require_file "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.fasta"
  require_file "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.tsv"
  require_file "$SOURCE_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv"

  mkdir -p "$ESMFOLD_WORKSPACE/logs"
  mkdir -p "$ESMFOLD_WORKSPACE/outputs/phase1"
  mkdir -p "$ESMFOLD_WORKSPACE/outputs/phase2"
  mkdir -p "$PRED_ROOT"
  mkdir -p "$ESMFOLD_WORKSPACE/outputs/phase3/dssp_pdb"
  mkdir -p "$ESMFOLD_WORKSPACE/outputs/phase3/dssp_af2"
  mkdir -p "$ESMFOLD_WORKSPACE/outputs/phase5/reports"

  check_or_record_params
  write_esmfold_config "$SOURCE_WORKSPACE/config.toml" "$ESMFOLD_WORKSPACE/config.toml"
  copy_file "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" "$ESMFOLD_WORKSPACE/outputs/phase1/nonredundant_targets.fasta"
  copy_file "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.tsv" "$ESMFOLD_WORKSPACE/outputs/phase1/nonredundant_targets.tsv"

  if [[ -f "$SOURCE_WORKSPACE/outputs/phase2/pdb_manifest.tsv" ]]; then
    copy_file "$SOURCE_WORKSPACE/outputs/phase2/pdb_manifest.tsv" "$ESMFOLD_WORKSPACE/outputs/phase2/pdb_manifest.tsv"
  fi

  copy_file "$SOURCE_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" "$ESMFOLD_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv"
  cp -a "$SOURCE_WORKSPACE/outputs/phase3/dssp_pdb/." "$ESMFOLD_WORKSPACE/outputs/phase3/dssp_pdb/"
}

configure_device_env() {
  local device="$1"
  export PATH="$ENV_BIN:${PATH}"
  export LD_LIBRARY_PATH="$ENV_BIN/../lib:${LD_LIBRARY_PATH:-}"
  if [[ "$device" == "cpu" ]]; then
    unset CUDA_VISIBLE_DEVICES
  else
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="$device"
    export LD_LIBRARY_PATH="$ENV_BIN/../lib/python3.11/site-packages/nvidia/cuda_runtime/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cuda_nvcc/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cuda_cupti/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cublas/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cudnn/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cufft/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cusolver/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/cusparse/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/nvjitlink/lib:$ENV_BIN/../lib/python3.11/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH"
  fi
}

format_command_file() {
  local output="$1"
  shift
  printf '%q ' "$@" >"$output"
  printf '\n' >>"$output"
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
seq_parts: list[str] = []
for line in fasta.read_text(encoding="utf-8").splitlines():
    if line.startswith(">"):
        if header is not None:
            seq = "".join(seq_parts)
            records.append((header, header.split()[0], seq, len(seq)))
        header = line[1:].strip()
        seq_parts = []
    else:
        seq_parts.append(line.strip())
if header is not None:
    seq = "".join(seq_parts)
    records.append((header, header.split()[0], seq, len(seq)))

if not records:
    raise SystemExit("No FASTA records found")

buckets = {device: {"length": 0, "records": []} for device in devices}
for record in sorted(records, key=lambda item: item[3], reverse=True):
    device = min(devices, key=lambda name: (buckets[name]["length"], name))
    buckets[device]["records"].append(record)
    buckets[device]["length"] += record[3]

manifest_lines = ["device\tsplit_fasta\ttarget_count\ttotal_sequence_length"]
for device in devices:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", device)
    out_path = split_dir / f"nonredundant_targets.{safe}.fasta"
    with out_path.open("w", encoding="utf-8") as handle:
        for header, _target_id, seq, _length in sorted(buckets[device]["records"], key=lambda item: item[1]):
            handle.write(f">{header}\n")
            for start in range(0, len(seq), 80):
                handle.write(seq[start : start + 80] + "\n")
    manifest_lines.append(
        f"{device}\t{out_path}\t{len(buckets[device]['records'])}\t{buckets[device]['length']}"
    )

(split_dir / "split_manifest.tsv").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
PY
}

monitor_progress() {
  local expected="$1"
  local stop_file="$2"
  while [[ ! -f "$stop_file" ]]; do
    local done_count
    done_count="$(count_done_files "$PRED_ROOT")"
    "$ENV_BIN/python" - "$WORKSPACE_LABEL" "$done_count" "$expected" <<'PY'
from __future__ import annotations

import sys
from datetime import datetime

label, done_text, expected_text = sys.argv[1:]
done = int(done_text)
expected = int(expected_text)
pct = 100.0 * done / expected if expected else 0.0
now = datetime.now().isoformat(timespec="seconds")
print(f"[{now}] {label}: ESMFold progress {done}/{expected} ({pct:.1f}%)", flush=True)
PY
    local waited=0
    while [[ "$waited" -lt "$PROGRESS_POLL_SECONDS" ]]; do
      [[ -f "$stop_file" ]] && break
      sleep 1 || true
      waited=$((waited + 1))
    done
  done
}

workspace_downstream_complete() {
  [[ -f "$ESMFOLD_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
    && [[ -f "$ESMFOLD_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv" ]] \
    && [[ -f "$ESMFOLD_WORKSPACE/outputs/phase5/reports/metrics.json" ]] \
    && [[ -f "$ESMFOLD_WORKSPACE/outputs/phase5/reports/contact/metrics.json" ]]
}

esmfold_prepare_ready() {
  [[ -f "$ESMFOLD_WORKSPACE/config.toml" ]] \
    && [[ -f "$ESMFOLD_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" ]] \
    && [[ -f "$ESMFOLD_WORKSPACE/outputs/phase1/nonredundant_targets.tsv" ]] \
    && [[ -f "$ESMFOLD_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" ]]
}

esmfold_prediction_ready() {
  if [[ "$SKIP_PREDICTION" == "1" ]]; then
    [[ -f "$ESMFOLD_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
      || [[ "$(count_done_files "$PRED_ROOT")" -gt 0 ]]
    return
  fi
  [[ "$TARGET_COUNT" -gt 0 ]] \
    && [[ "$(count_done_files "$PRED_ROOT")" -ge "$TARGET_COUNT" ]]
}

esmfold_index_ready() {
  [[ -f "$ESMFOLD_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
    && [[ "$(workflow_tsv_row_count "$ESMFOLD_WORKSPACE/outputs/phase2/prediction_manifest.tsv")" -ge "$TARGET_COUNT" ]]
}

esmfold_af2_dssp_ready() {
  [[ -f "$ESMFOLD_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv" ]] \
    && [[ "$(workflow_tsv_row_count "$ESMFOLD_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv")" -ge "$TARGET_COUNT" ]]
}

esmfold_evaluation_ready() {
  workflow_json_valid "$ESMFOLD_WORKSPACE/outputs/phase5/reports/metrics.json"
}

run_esmfold_prediction_stage() {
  local done_count
  local manifest_ok
  done_count="$(count_done_files "$PRED_ROOT")"
  manifest_ok="$(manifest_ok_count "$ESMFOLD_WORKSPACE/outputs/phase2/prediction_manifest.tsv")"
  if [[ "$SKIP_PREDICTION" == "1" ]]; then
    echo "[$WORKSPACE_LABEL] SKIP_PREDICTION=1; using existing prediction files."
  elif esmfold_prediction_ready; then
    echo "[$WORKSPACE_LABEL] prediction files already complete: $done_count/$TARGET_COUNT; manifest ok: $manifest_ok/$TARGET_COUNT"
  else
    echo "[$WORKSPACE_LABEL] running ESMFold. Existing done: $done_count/$TARGET_COUNT; manifest ok: $manifest_ok/$TARGET_COUNT"
    run_prediction_with_monitor "$TARGET_COUNT"
  fi
}

run_esmfold_index_stage() {
  "$ENV_BIN/ssul" --config "$ESMFOLD_WORKSPACE/config.toml" phase2-index
  local ok_count
  ok_count="$(manifest_ok_count "$ESMFOLD_WORKSPACE/outputs/phase2/prediction_manifest.tsv")"
  echo "[$WORKSPACE_LABEL] prediction manifest ok: $ok_count/$TARGET_COUNT"
}

run_esmfold_af2_dssp_stage() {
  "$ENV_BIN/ssul" --config "$ESMFOLD_WORKSPACE/config.toml" phase3-dssp --source af2
}

run_esmfold_evaluation_stage() {
  "$ENV_BIN/ssul" --config "$ESMFOLD_WORKSPACE/config.toml" phase5-evaluate
}

run_esmfold_process() (
  local device="$1"
  local input_fasta="$2"
  local out_dir="$3"
  local log_file="$4"
  local command_file="$5"
  local expected="$6"
  local existing_done
  local model_device

  mkdir -p "$out_dir" "$(dirname "$log_file")"
  existing_done="$(count_done_files "$out_dir")"
  local pending_fasta="$out_dir/.pending_targets.fasta"
  local pending_count
  pending_count="$(workflow_fasta_pending "$input_fasta" "$pending_fasta" "$out_dir")"
  if [[ "$pending_count" -le 0 ]]; then
    echo "[$WORKSPACE_LABEL] no pending targets for device $device; skipping."
    return 0
  fi
  if [[ "$device" == "cpu" ]]; then
    model_device="cpu"
  else
    model_device="cuda"
  fi

  local cmd=(
    "$ENV_BIN/python"
    "$PROJECT_ROOT/scripts/run_esmfold_predictions.py"
    --input-fasta "$pending_fasta"
    --output-dir "$out_dir"
    --device "$model_device"
    --num-recycles "$ESMFOLD_NUM_RECYCLES"
  )
  if [[ -n "$ESMFOLD_CHUNK_SIZE" ]]; then
    cmd+=(--chunk-size "$ESMFOLD_CHUNK_SIZE")
  fi
  if [[ "$ESMFOLD_MAX_SEQUENCE_LENGTH" != "0" ]]; then
    cmd+=(--max-sequence-length "$ESMFOLD_MAX_SEQUENCE_LENGTH")
  fi
  if [[ "$ESMFOLD_TARGET_LIMIT" != "0" ]]; then
    cmd+=(--target-limit "$ESMFOLD_TARGET_LIMIT")
  fi
  if [[ "$OVERWRITE_EXISTING_RESULTS" != "1" ]]; then
    cmd+=(--skip-existing)
  fi
  format_command_file "$command_file" "${cmd[@]}"

  if [[ "$OVERWRITE_EXISTING_RESULTS" != "1" && "$existing_done" -ge "$expected" && "$expected" -gt 0 ]]; then
    echo "[$WORKSPACE_LABEL] split already has $existing_done/$expected done files; skipping $device."
    return 0
  fi

  local devices_text
  devices_text="$(normalize_devices "$GPU_IDS")"
  local candidate_devices=()
  read -r -a candidate_devices <<<"$devices_text"
  if [[ "$device" == "cpu" ]]; then
    candidate_devices=(cpu)
  fi
  workflow_acquire_gpu esmfold "$pending_fasta" "$WORKSPACE_LABEL/esmfold/slot$(safe_label "$device")" "${candidate_devices[@]}"
  trap workflow_release_gpu EXIT
  local selected_device="$WORKFLOW_GPU_DEVICE"
  configure_device_env "$selected_device"
  echo "[$WORKSPACE_LABEL] starting ESMFold slot $device on device $selected_device for $pending_count pending targets (existing done: $existing_done/$expected)."
  local command_status=0
  "${cmd[@]}" >"$log_file" 2>&1 || command_status=$?
  workflow_release_gpu
  return "$command_status"
)

run_prediction_single() {
  local expected="$1"
  local input_fasta="$ESMFOLD_WORKSPACE/outputs/phase1/nonredundant_targets.fasta"
  run_esmfold_process \
    "$DEVICE_ARG" \
    "$input_fasta" \
    "$PRED_ROOT" \
    "$ESMFOLD_WORKSPACE/logs/phase2_predict_esmfold.log" \
    "$ESMFOLD_WORKSPACE/logs/phase2_predict_esmfold.command.txt" \
    "$expected"
}

run_prediction_split() {
  local expected="$1"
  local devices_text
  devices_text="$(normalize_devices "$GPU_IDS")"
  read -r -a devices <<<"$devices_text"

  if [[ "${#devices[@]}" -lt 2 || "${devices[0]}" == "cpu" ]]; then
    echo "[$WORKSPACE_LABEL] split requested but fewer than 2 GPU devices are available; falling back to single run."
    run_prediction_single "$expected"
    return
  fi

  local split_dir="$ESMFOLD_WORKSPACE/outputs/phase1/splits"
  split_fasta_balanced "$ESMFOLD_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" "$split_dir" "${devices[@]}"

  local pids=()
  local labels=()
  for device in "${devices[@]}"; do
    local safe
    safe="$(safe_label "$device")"
    local split_fasta="$split_dir/nonredundant_targets.${safe}.fasta"
    local split_expected
    split_expected="$(count_fasta_records "$split_fasta")"
    if [[ "$split_expected" -le 0 ]]; then
      echo "[$WORKSPACE_LABEL] skipping device $device; split is empty."
      continue
    fi
    run_esmfold_process \
      "$device" \
      "$split_fasta" \
      "$PRED_ROOT/gpu${safe}" \
      "$ESMFOLD_WORKSPACE/logs/phase2_predict_esmfold.gpu${safe}.log" \
      "$ESMFOLD_WORKSPACE/logs/phase2_predict_esmfold.gpu${safe}.command.txt" \
      "$split_expected" &
    pids+=("$!")
    labels+=("$device")
  done

  local failed=0
  for idx in "${!pids[@]}"; do
    if ! wait "${pids[$idx]}"; then
      echo "[$WORKSPACE_LABEL] ESMFold split failed on device ${labels[$idx]}." >&2
      failed=1
    fi
  done
  if [[ "$failed" != "0" ]]; then
    return 1
  fi
}

run_prediction_with_monitor() {
  local expected="$1"
  local prediction_status=0
  if [[ "$SPLIT_FASTA" == "1" ]]; then
    run_prediction_split "$expected" || prediction_status=$?
  else
    run_prediction_single "$expected" || prediction_status=$?
  fi
  local final_done
  final_done="$(count_done_files "$PRED_ROOT")"
  echo "[$WORKSPACE_LABEL] ESMFold progress final: $final_done/$expected"
  return "$prediction_status"
}

run_downstream() {
  echo "[$WORKSPACE_LABEL] phase2-index"
  "$ENV_BIN/ssul" --config "$ESMFOLD_WORKSPACE/config.toml" phase2-index >"$ESMFOLD_WORKSPACE/logs/phase2_index_esmfold.log" 2>&1
  local ok_count
  ok_count="$(manifest_ok_count "$ESMFOLD_WORKSPACE/outputs/phase2/prediction_manifest.tsv")"
  echo "[$WORKSPACE_LABEL] prediction manifest ok: $ok_count/$TARGET_COUNT"

  echo "[$WORKSPACE_LABEL] phase3-dssp --source af2"
  "$ENV_BIN/ssul" --config "$ESMFOLD_WORKSPACE/config.toml" phase3-dssp --source af2 >"$ESMFOLD_WORKSPACE/logs/phase3_esmfold_dssp.log" 2>&1

  echo "[$WORKSPACE_LABEL] phase5-evaluate"
  "$ENV_BIN/ssul" --config "$ESMFOLD_WORKSPACE/config.toml" phase5-evaluate >"$ESMFOLD_WORKSPACE/logs/phase5_eval_esmfold.log" 2>&1
}

TARGET_COUNT="$(count_tsv_rows "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.tsv")"
if [[ "$TARGET_COUNT" -le 0 ]]; then
  echo "[$WORKSPACE_LABEL] no targets found; nothing to run." >&2
  exit 2
fi

mkdir -p "$ESMFOLD_WORKSPACE/logs"
workflow_state_ensure_tasks \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::esmfold::prepare" "$WORKSPACE_LABEL" esmfold prepare)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::esmfold::prediction" "$WORKSPACE_LABEL" esmfold prediction)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::esmfold::index" "$WORKSPACE_LABEL" esmfold index)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::esmfold::af2_dssp" "$WORKSPACE_LABEL" esmfold af2_dssp)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::esmfold::evaluation" "$WORKSPACE_LABEL" esmfold evaluation)"

SOURCE_STAMP="$(stat -c '%Y:%s' \
  "$SOURCE_WORKSPACE/config.toml" \
  "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" \
  "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.tsv" \
  "$SOURCE_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" 2>/dev/null | tr '\n' ',')"
workflow_run_stage \
  "$WORKSPACE_LABEL::esmfold::prepare" "$WORKSPACE_LABEL" esmfold prepare \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|esmfold|prepare|$SOURCE_STAMP" \
  "$ESMFOLD_WORKSPACE/logs/prepare_esmfold.log" esmfold_prepare_ready 0 "" \
  prepare_workspace
if [[ "$WORKFLOW_STAGE_RAN" == "1" ]]; then
  workflow_state_invalidate_tasks "ESMFold preparation changed downstream inputs" \
    "$WORKSPACE_LABEL::esmfold::prediction" \
    "$WORKSPACE_LABEL::esmfold::index" \
    "$WORKSPACE_LABEL::esmfold::af2_dssp" \
    "$WORKSPACE_LABEL::esmfold::evaluation"
fi

TARGET_COUNT="$(count_tsv_rows "$ESMFOLD_WORKSPACE/outputs/phase1/nonredundant_targets.tsv")"

if [[ "$TARGET_COUNT" -le 0 ]]; then
  echo "[$WORKSPACE_LABEL] no targets found after preparation; nothing to run." >&2
  exit 2
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run prepared: $ESMFOLD_WORKSPACE"
  echo "Targets: $TARGET_COUNT"
  echo "Strategy: $([[ "$SPLIT_FASTA" == "1" ]] && echo split || echo single)"
  if [[ "$SPLIT_FASTA" == "1" ]]; then
    split_fasta_balanced "$ESMFOLD_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" "$ESMFOLD_WORKSPACE/outputs/phase1/splits" $(normalize_devices "$GPU_IDS")
    cat "$ESMFOLD_WORKSPACE/outputs/phase1/splits/split_manifest.tsv"
  fi
  exit 0
fi

workflow_run_stage \
  "$WORKSPACE_LABEL::esmfold::prediction" "$WORKSPACE_LABEL" esmfold prediction \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|esmfold|prediction|$ESMFOLD_NUM_RECYCLES|$ESMFOLD_CHUNK_SIZE|$ESMFOLD_MAX_SEQUENCE_LENGTH|$SPLIT_FASTA" \
  "$ESMFOLD_WORKSPACE/logs/phase2_predict_esmfold.driver.log" esmfold_prediction_ready "$TARGET_COUNT" "$PRED_ROOT" \
  run_esmfold_prediction_stage
if [[ "$WORKFLOW_STAGE_RAN" == "1" ]]; then
  workflow_state_invalidate_tasks "ESMFold prediction outputs changed" \
    "$WORKSPACE_LABEL::esmfold::index" \
    "$WORKSPACE_LABEL::esmfold::af2_dssp" \
    "$WORKSPACE_LABEL::esmfold::evaluation"
fi
workflow_run_stage \
  "$WORKSPACE_LABEL::esmfold::index" "$WORKSPACE_LABEL" esmfold index \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|esmfold|index|$(workflow_source_stamp "$PROJECT_ROOT/src/ss_upper_limit/phase2.py")" \
  "$ESMFOLD_WORKSPACE/logs/phase2_index_esmfold.log" esmfold_index_ready 0 "" \
  run_esmfold_index_stage
workflow_run_stage \
  "$WORKSPACE_LABEL::esmfold::af2_dssp" "$WORKSPACE_LABEL" esmfold af2_dssp \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|esmfold|af2_dssp|$(workflow_source_stamp "$PROJECT_ROOT/src/ss_upper_limit/phase3.py")" \
  "$ESMFOLD_WORKSPACE/logs/phase3_esmfold_dssp.log" esmfold_af2_dssp_ready 0 "" \
  run_esmfold_af2_dssp_stage
workflow_run_stage \
  "$WORKSPACE_LABEL::esmfold::evaluation" "$WORKSPACE_LABEL" esmfold evaluation \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|esmfold|evaluation|$(workflow_source_stamp "$PROJECT_ROOT/src/ss_upper_limit/phase5.py" "$PROJECT_ROOT/src/ss_upper_limit/secondary_metrics.py")" \
  "$ESMFOLD_WORKSPACE/logs/phase5_eval_esmfold.log" esmfold_evaluation_ready 0 "" \
  run_esmfold_evaluation_stage

date --iso-8601=seconds >"$DONE_MARKER"
echo "ESMFold comparison finished: $ESMFOLD_WORKSPACE"
