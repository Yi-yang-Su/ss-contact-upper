#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <source_workspace_dir> <msa_workspace_dir> <gpu_id|gpu_ids|cpu>"
  echo
  echo "Environment overrides:"
  echo "  ENV_BIN=/path/to/conda/env/bin"
  echo "  MSA_MODE=mmseqs2_uniref_env"
  echo "  MODEL_TYPE=alphafold2_ptm"
  echo "  NUM_MODELS=1"
  echo "  NUM_RECYCLE=3"
  echo "  NUM_SEEDS=1"
  echo "  USE_TEMPLATES=0"
  echo "  SPLIT_FASTA=1"
  echo "  GPU_IDS=0,1"
  echo "  OVERWRITE_EXISTING_RESULTS=0"
  echo "  MSA_PREDICTION_MAX_ATTEMPTS=3"
  echo "  MSA_PREDICTION_RETRY_DELAY_SECONDS=30"
  echo "  MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS=1800"
  echo "  GPU_MEMORY_SCHEDULER_ENABLED=1"
  echo "  GPU_MEMORY_POLL_SECONDS=60"
  echo "  GPU_MEMORY_WAIT_TIMEOUT_SECONDS=0"
  echo "  GPU_MEMORY_MSA_MIN_MIB=0"
  echo "  DRY_RUN=1"
  exit 1
fi

SOURCE_WORKSPACE="$(realpath -m "$1")"
MSA_WORKSPACE="$(realpath -m "$2")"
DEVICE_ARG="$3"

ENV_BIN="${ENV_BIN:-./external/conda/envs/ss_upper_limit/bin}"
MSA_MODE="${MSA_MODE:-mmseqs2_uniref_env}"
MODEL_TYPE="${MODEL_TYPE:-alphafold2_ptm}"
NUM_MODELS="${NUM_MODELS:-1}"
NUM_RECYCLE="${NUM_RECYCLE:-3}"
NUM_SEEDS="${NUM_SEEDS:-1}"
USE_TEMPLATES="${USE_TEMPLATES:-0}"
MAX_TEMPLATE_DATE="${MAX_TEMPLATE_DATE:-2022-12-31}"
MAX_TEMPLATE_HITS="${MAX_TEMPLATE_HITS:-20}"
MAX_MSA="${MAX_MSA:-}"
HOST_URL="${HOST_URL:-}"
RECYCLE_EARLY_STOP_TOLERANCE="${RECYCLE_EARLY_STOP_TOLERANCE:-}"
OVERWRITE_EXISTING_RESULTS="${OVERWRITE_EXISTING_RESULTS:-0}"
MSA_PREDICTION_MAX_ATTEMPTS="${MSA_PREDICTION_MAX_ATTEMPTS:-3}"
MSA_PREDICTION_RETRY_DELAY_SECONDS="${MSA_PREDICTION_RETRY_DELAY_SECONDS:-30}"
MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS="${MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS:-1800}"
ALLOW_PARAMETER_MISMATCH="${ALLOW_PARAMETER_MISMATCH:-0}"
RUN_PDB_DSSP="${RUN_PDB_DSSP:-0}"
SKIP_PREDICTION="${SKIP_PREDICTION:-0}"
SPLIT_FASTA="${SPLIT_FASTA:-0}"
GPU_IDS="${GPU_IDS:-$DEVICE_ARG}"
WORKSPACE_LABEL="${WORKSPACE_LABEL:-$(basename "$MSA_WORKSPACE")}"
PROGRESS_POLL_SECONDS="${PROGRESS_POLL_SECONDS:-60}"
DRY_RUN="${DRY_RUN:-0}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(realpath -m "$SCRIPT_DIR/..")"
WORKFLOW_NAME="${WORKFLOW_NAME:-three-mode-benchmark-completion}"
WORKFLOW_STATE_FILE="${WORKFLOW_STATE_FILE:-$MSA_WORKSPACE/logs/workflow.state.json}"
WORKFLOW_RUN_ID="${WORKFLOW_RUN_ID:-$(date +%Y%m%dT%H%M%S)-$$}"
WORKFLOW_STATE_PY="${WORKFLOW_STATE_PY:-$PROJECT_ROOT/scripts/benchmark_workflow_state.py}"

if [[ ! "$MSA_PREDICTION_MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "MSA_PREDICTION_MAX_ATTEMPTS must be a positive integer." >&2
  exit 2
fi
if [[ ! "$MSA_PREDICTION_RETRY_DELAY_SECONDS" =~ ^[0-9]+$ ]]; then
  echo "MSA_PREDICTION_RETRY_DELAY_SECONDS must be a non-negative integer." >&2
  exit 2
fi
if [[ ! "$MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS" =~ ^[0-9]+$ ]]; then
  echo "MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS must be a non-negative integer." >&2
  exit 2
fi

source "$SCRIPT_DIR/benchmark_workflow_lib.sh"

export PATH="$ENV_BIN:${PATH}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
unset DISPLAY
unset WAYLAND_DISPLAY
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

PARAM_FILE="$MSA_WORKSPACE/logs/msa_experiment_parameters.env"
DONE_MARKER="$MSA_WORKSPACE/logs/msa_workspace.done"
PRED_ROOT="$MSA_WORKSPACE/outputs/phase2/predicted_structures"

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

import sys
import pandas as pd

path = sys.argv[1]
try:
    df = pd.read_csv(path, sep="\t")
except Exception:
    print(0)
else:
    print(int((df.get("status") == "ok").sum()) if "status" in df else 0)
PY
}

write_msa_config() {
  local src_config="$1"
  local dst_config="$2"
  "$ENV_BIN/python" - "$src_config" "$dst_config" "$MSA_MODE" "$MODEL_TYPE" "$NUM_MODELS" "$NUM_RECYCLE" "$NUM_SEEDS" <<'PY'
from __future__ import annotations

import sys
from pathlib import Path

src, dst, msa_mode, model_type, num_models, num_recycle, num_seeds = sys.argv[1:]
lines = Path(src).read_text(encoding="utf-8").splitlines()
replacement = [
    "prediction_command = [",
    '  "colabfold_batch",',
    '  "--msa-mode",',
    f'  "{msa_mode}",',
    '  "--model-type",',
    f'  "{model_type}",',
    '  "--num-models",',
    f'  "{num_models}",',
    '  "--num-recycle",',
    f'  "{num_recycle}",',
    '  "--num-seeds",',
    f'  "{num_seeds}",',
    '  "--sort-queries-by",',
    '  "length",',
    '  "{input_fasta}",',
    '  "{output_dir}",',
    "]",
]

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
    echo "msa_workspace=$MSA_WORKSPACE"
    echo "msa_mode=$MSA_MODE"
    echo "model_type=$MODEL_TYPE"
    echo "num_models=$NUM_MODELS"
    echo "num_recycle=$NUM_RECYCLE"
    echo "num_seeds=$NUM_SEEDS"
    echo "use_templates=$USE_TEMPLATES"
    echo "max_template_date=$MAX_TEMPLATE_DATE"
    echo "max_template_hits=$MAX_TEMPLATE_HITS"
    echo "max_msa=$MAX_MSA"
    echo "host_url=$HOST_URL"
    echo "recycle_early_stop_tolerance=$RECYCLE_EARLY_STOP_TOLERANCE"
  } >"$output"
}

check_or_record_params() {
  local current="$MSA_WORKSPACE/logs/msa_experiment_parameters.current"
  write_current_params "$current"
  if [[ -f "$PARAM_FILE" ]] && ! "$ENV_BIN/python" - "$PARAM_FILE" "$current" "$MSA_WORKSPACE/logs/msa_experiment_parameters.diff" <<'PY'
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
    "msa_mode",
    "model_type",
    "num_models",
    "num_recycle",
    "num_seeds",
    "use_templates",
    "max_template_date",
    "max_msa",
    "host_url",
    "recycle_early_stop_tolerance",
]
if old.get("use_templates", new.get("use_templates", "0")) == "1" or new.get("use_templates", "0") == "1":
    critical.append("max_template_hits")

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
      echo "See: $MSA_WORKSPACE/logs/msa_experiment_parameters.diff" >&2
      echo "Use ALLOW_PARAMETER_MISMATCH=1 or OVERWRITE_EXISTING_RESULTS=1 if this is intentional." >&2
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

  mkdir -p "$MSA_WORKSPACE/logs"
  mkdir -p "$MSA_WORKSPACE/outputs/phase1"
  mkdir -p "$PRED_ROOT"
  mkdir -p "$MSA_WORKSPACE/outputs/phase3/dssp_pdb"
  mkdir -p "$MSA_WORKSPACE/outputs/phase3/dssp_af2"
  mkdir -p "$MSA_WORKSPACE/outputs/phase5/reports"

  check_or_record_params
  write_msa_config "$SOURCE_WORKSPACE/config.toml" "$MSA_WORKSPACE/config.toml"
  copy_file "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" "$MSA_WORKSPACE/outputs/phase1/nonredundant_targets.fasta"
  copy_file "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.tsv" "$MSA_WORKSPACE/outputs/phase1/nonredundant_targets.tsv"

  if [[ -f "$SOURCE_WORKSPACE/outputs/phase2/pdb_manifest.tsv" ]]; then
    copy_file "$SOURCE_WORKSPACE/outputs/phase2/pdb_manifest.tsv" "$MSA_WORKSPACE/outputs/phase2/pdb_manifest.tsv"
  fi

  copy_file "$SOURCE_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" "$MSA_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv"
  cp -a "$SOURCE_WORKSPACE/outputs/phase3/dssp_pdb/." "$MSA_WORKSPACE/outputs/phase3/dssp_pdb/"
}

build_colabfold_base_command() {
  COLABFOLD_BASE_CMD=(
    "$ENV_BIN/colabfold_batch"
    --msa-mode "$MSA_MODE"
    --model-type "$MODEL_TYPE"
    --num-models "$NUM_MODELS"
    --num-recycle "$NUM_RECYCLE"
    --num-seeds "$NUM_SEEDS"
    --sort-queries-by length
  )

  if [[ -n "$RECYCLE_EARLY_STOP_TOLERANCE" ]]; then
    COLABFOLD_BASE_CMD+=(--recycle-early-stop-tolerance "$RECYCLE_EARLY_STOP_TOLERANCE")
  fi
  if [[ -n "$MAX_MSA" ]]; then
    COLABFOLD_BASE_CMD+=(--max-msa "$MAX_MSA")
  fi
  if [[ -n "$HOST_URL" ]]; then
    COLABFOLD_BASE_CMD+=(--host-url "$HOST_URL")
  fi
  if [[ "$USE_TEMPLATES" == "1" ]]; then
    COLABFOLD_BASE_CMD+=(--templates --max-template-date "$MAX_TEMPLATE_DATE" --max-template-hits "$MAX_TEMPLATE_HITS")
  fi
  if [[ "$OVERWRITE_EXISTING_RESULTS" == "1" ]]; then
    COLABFOLD_BASE_CMD+=(--overwrite-existing-results)
  fi
}

configure_device_env() {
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
print(f"[{now}] {label}: ColabFold progress {done}/{expected} ({pct:.1f}%)", flush=True)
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
  [[ -f "$MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
    && [[ -f "$MSA_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv" ]] \
    && [[ -f "$MSA_WORKSPACE/outputs/phase5/reports/metrics.json" ]]
}

msa_prepare_ready() {
  [[ -f "$MSA_WORKSPACE/config.toml" ]] \
    && [[ -f "$MSA_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" ]] \
    && [[ -f "$MSA_WORKSPACE/outputs/phase1/nonredundant_targets.tsv" ]] \
    && [[ -f "$MSA_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" ]]
}

msa_pdb_dssp_ready() {
  if [[ "$RUN_PDB_DSSP" != "1" ]]; then
    return 0
  fi
  [[ -f "$MSA_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" ]] \
    && [[ "$(workflow_tsv_row_count "$MSA_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv")" -ge "$TARGET_COUNT" ]]
}

msa_prediction_ready() {
  if [[ "$SKIP_PREDICTION" == "1" ]]; then
    [[ -f "$MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
      || [[ "$(count_done_files "$PRED_ROOT")" -gt 0 ]]
    return
  fi
  [[ "$TARGET_COUNT" -gt 0 ]] \
    && [[ "$(count_done_files "$PRED_ROOT")" -ge "$TARGET_COUNT" ]]
}

msa_index_ready() {
  [[ -f "$MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv" ]] \
    && [[ "$(workflow_tsv_row_count "$MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv")" -ge "$TARGET_COUNT" ]]
}

msa_af2_dssp_ready() {
  [[ -f "$MSA_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv" ]] \
    && [[ "$(workflow_tsv_row_count "$MSA_WORKSPACE/outputs/phase3/dssp_af2_manifest.tsv")" -ge "$TARGET_COUNT" ]]
}

msa_evaluation_ready() {
  workflow_json_valid "$MSA_WORKSPACE/outputs/phase5/reports/metrics.json"
}

run_msa_pdb_dssp_stage() {
  if [[ "$RUN_PDB_DSSP" != "1" ]]; then
    echo "[$WORKSPACE_LABEL] PDB DSSP refresh disabled; using copied truth DSSP files."
    return 0
  fi
  "$ENV_BIN/ssul" --config "$MSA_WORKSPACE/config.toml" phase3-dssp --source pdb
}

run_msa_index_stage() {
  "$ENV_BIN/ssul" --config "$MSA_WORKSPACE/config.toml" phase2-index
  local ok_count
  ok_count="$(manifest_ok_count "$MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv")"
  echo "[$WORKSPACE_LABEL] prediction manifest ok: $ok_count/$TARGET_COUNT"
}

run_msa_prediction_stage() {
  local done_count
  local manifest_ok
  done_count="$(count_done_files "$PRED_ROOT")"
  manifest_ok="$(manifest_ok_count "$MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv")"
  if [[ "$SKIP_PREDICTION" == "1" ]]; then
    echo "[$WORKSPACE_LABEL] SKIP_PREDICTION=1; using existing prediction files."
  elif msa_prediction_ready; then
    echo "[$WORKSPACE_LABEL] prediction files already complete: $done_count/$TARGET_COUNT; manifest ok: $manifest_ok/$TARGET_COUNT"
  else
    echo "[$WORKSPACE_LABEL] running MSA ColabFold. Existing done: $done_count/$TARGET_COUNT; manifest ok: $manifest_ok/$TARGET_COUNT"
    run_prediction_with_monitor "$TARGET_COUNT"
  fi
}

run_msa_af2_dssp_stage() {
  "$ENV_BIN/ssul" --config "$MSA_WORKSPACE/config.toml" phase3-dssp --source af2
}

run_msa_evaluation_stage() {
  "$ENV_BIN/ssul" --config "$MSA_WORKSPACE/config.toml" phase5-evaluate
}

run_colabfold_process() (
  local device="$1"
  local input_fasta="$2"
  local out_dir="$3"
  local log_file="$4"
  local command_file="$5"
  local expected="$6"
  local existing_done

  mkdir -p "$out_dir" "$(dirname "$log_file")"
  existing_done="$(count_done_files "$out_dir")"
  local pending_fasta="$out_dir/.pending_targets.fasta"
  local pending_count
  pending_count="$(workflow_fasta_pending "$input_fasta" "$pending_fasta" "$out_dir")"
  if [[ "$pending_count" -le 0 ]]; then
    echo "[$WORKSPACE_LABEL] no pending targets for device $device; skipping."
    return 0
  fi
  local cmd=("${COLABFOLD_BASE_CMD[@]}" "$pending_fasta" "$out_dir")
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
  workflow_acquire_gpu msa "$pending_fasta" "$WORKSPACE_LABEL/msa/slot$(safe_label "$device")" "${candidate_devices[@]}"
  trap workflow_release_gpu EXIT
  local selected_device="$WORKFLOW_GPU_DEVICE"
  configure_device_env "$selected_device"
  echo "[$WORKSPACE_LABEL] starting ColabFold slot $device on device $selected_device for $pending_count pending targets (existing done: $existing_done/$expected)."
  local command_status=0
  if [[ "$MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS" -gt 0 ]]; then
    timeout --signal=TERM --kill-after=60 "$MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS" \
      "${cmd[@]}" >"$log_file" 2>&1 || command_status=$?
    if [[ "$command_status" == "124" || "$command_status" == "137" ]]; then
      echo "[$WORKSPACE_LABEL] ColabFold on device $device timed out after ${MSA_PREDICTION_ATTEMPT_TIMEOUT_SECONDS}s; log=$log_file" >&2
    fi
  else
    "${cmd[@]}" >"$log_file" 2>&1 || command_status=$?
  fi
  workflow_release_gpu
  return "$command_status"
)

run_prediction_single() {
  local expected="$1"
  local attempt="${2:-1}"
  local input_fasta="$MSA_WORKSPACE/outputs/phase1/nonredundant_targets.fasta"
  local log_suffix=""
  if [[ "$attempt" -gt 1 ]]; then
    log_suffix=".retry${attempt}"
  fi
  run_colabfold_process \
    "$DEVICE_ARG" \
    "$input_fasta" \
    "$PRED_ROOT" \
    "$MSA_WORKSPACE/logs/phase2_predict_msa${log_suffix}.log" \
    "$MSA_WORKSPACE/logs/phase2_predict_msa${log_suffix}.command.txt" \
    "$expected"
}

run_prediction_split() {
  local expected="$1"
  local attempt="${2:-1}"
  local devices_text
  devices_text="$(normalize_devices "$GPU_IDS")"
  read -r -a devices <<<"$devices_text"

  if [[ "${#devices[@]}" -lt 2 || "${devices[0]}" == "cpu" ]]; then
    echo "[$WORKSPACE_LABEL] split requested but fewer than 2 GPU devices are available; falling back to single run."
    run_prediction_single "$expected" "$attempt"
    return
  fi

  local split_dir="$MSA_WORKSPACE/outputs/phase1/splits"
  split_fasta_balanced "$MSA_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" "$split_dir" "${devices[@]}"

  local pids=()
  local labels=()
  for device in "${devices[@]}"; do
    local safe
    safe="$(safe_label "$device")"
    local split_fasta="$split_dir/nonredundant_targets.${safe}.fasta"
    local split_expected
    local log_suffix=""
    if [[ "$attempt" -gt 1 ]]; then
      log_suffix=".retry${attempt}"
    fi
    split_expected="$(count_fasta_records "$split_fasta")"
    if [[ "$split_expected" -le 0 ]]; then
      echo "[$WORKSPACE_LABEL] skipping device $device; split is empty."
      continue
    fi
    run_colabfold_process \
      "$device" \
      "$split_fasta" \
      "$PRED_ROOT/gpu${safe}" \
      "$MSA_WORKSPACE/logs/phase2_predict_msa.gpu${safe}${log_suffix}.log" \
      "$MSA_WORKSPACE/logs/phase2_predict_msa.gpu${safe}${log_suffix}.command.txt" \
      "$split_expected" &
    pids+=("$!")
    labels+=("$device")
  done

  local failed=0
  for idx in "${!pids[@]}"; do
    if ! wait "${pids[$idx]}"; then
      echo "[$WORKSPACE_LABEL] ColabFold split failed on device ${labels[$idx]}." >&2
      failed=1
    fi
  done
  if [[ "$failed" != "0" ]]; then
    return 1
  fi
}

run_prediction_with_monitor() {
  local expected="$1"
  local attempt=1
  local final_done
  while [[ "$attempt" -le "$MSA_PREDICTION_MAX_ATTEMPTS" ]]; do
    local prediction_status=0
    if [[ "$attempt" -gt 1 ]]; then
      echo "[$WORKSPACE_LABEL] retrying incomplete ColabFold targets (attempt $attempt/$MSA_PREDICTION_MAX_ATTEMPTS)."
    fi
    if [[ "$SPLIT_FASTA" == "1" ]]; then
      run_prediction_split "$expected" "$attempt" || prediction_status=$?
    else
      run_prediction_single "$expected" "$attempt" || prediction_status=$?
    fi

    final_done="$(count_done_files "$PRED_ROOT")"
    echo "[$WORKSPACE_LABEL] ColabFold progress after attempt $attempt: $final_done/$expected"
    if [[ "$prediction_status" == "0" && "$final_done" -ge "$expected" ]]; then
      return 0
    fi
    if [[ "$attempt" -ge "$MSA_PREDICTION_MAX_ATTEMPTS" ]]; then
      if [[ "$prediction_status" != "0" ]]; then
        return "$prediction_status"
      fi
      echo "[$WORKSPACE_LABEL] ColabFold remained incomplete after $attempt attempts: $final_done/$expected done." >&2
      return 1
    fi
    if [[ "$MSA_PREDICTION_RETRY_DELAY_SECONDS" -gt 0 ]]; then
      sleep "$MSA_PREDICTION_RETRY_DELAY_SECONDS"
    fi
    attempt=$((attempt + 1))
  done
}

run_downstream() {
  echo "[$WORKSPACE_LABEL] phase2-index"
  "$ENV_BIN/ssul" --config "$MSA_WORKSPACE/config.toml" phase2-index >"$MSA_WORKSPACE/logs/phase2_index_msa.log" 2>&1
  local ok_count
  ok_count="$(manifest_ok_count "$MSA_WORKSPACE/outputs/phase2/prediction_manifest.tsv")"
  echo "[$WORKSPACE_LABEL] prediction manifest ok: $ok_count/$TARGET_COUNT"

  echo "[$WORKSPACE_LABEL] phase3-dssp --source af2"
  "$ENV_BIN/ssul" --config "$MSA_WORKSPACE/config.toml" phase3-dssp --source af2 >"$MSA_WORKSPACE/logs/phase3_af2_msa.log" 2>&1

  echo "[$WORKSPACE_LABEL] phase5-evaluate"
  "$ENV_BIN/ssul" --config "$MSA_WORKSPACE/config.toml" phase5-evaluate >"$MSA_WORKSPACE/logs/phase5_eval_msa.log" 2>&1
}

TARGET_COUNT="$(count_tsv_rows "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.tsv")"
if [[ "$TARGET_COUNT" -le 0 ]]; then
  echo "[$WORKSPACE_LABEL] no targets found; nothing to run." >&2
  exit 2
fi

mkdir -p "$MSA_WORKSPACE/logs"
workflow_state_ensure_tasks \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::msa::prepare" "$WORKSPACE_LABEL" msa prepare)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::msa::pdb_dssp" "$WORKSPACE_LABEL" msa pdb_dssp)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::msa::prediction" "$WORKSPACE_LABEL" msa prediction)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::msa::index" "$WORKSPACE_LABEL" msa index)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::msa::af2_dssp" "$WORKSPACE_LABEL" msa af2_dssp)" \
  --task "$(workflow_task_spec "$WORKSPACE_LABEL::msa::evaluation" "$WORKSPACE_LABEL" msa evaluation)"

SOURCE_STAMP="$(stat -c '%Y:%s' \
  "$SOURCE_WORKSPACE/config.toml" \
  "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" \
  "$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.tsv" \
  "$SOURCE_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv" 2>/dev/null | tr '\n' ',')"
workflow_run_stage \
  "$WORKSPACE_LABEL::msa::prepare" "$WORKSPACE_LABEL" msa prepare \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|msa|prepare|$SOURCE_STAMP" \
  "$MSA_WORKSPACE/logs/prepare_msa.log" msa_prepare_ready 0 "" \
  prepare_workspace
if [[ "$WORKFLOW_STAGE_RAN" == "1" ]]; then
  workflow_state_invalidate_tasks "MSA preparation changed downstream inputs" \
    "$WORKSPACE_LABEL::msa::pdb_dssp" \
    "$WORKSPACE_LABEL::msa::prediction" \
    "$WORKSPACE_LABEL::msa::index" \
    "$WORKSPACE_LABEL::msa::af2_dssp" \
    "$WORKSPACE_LABEL::msa::evaluation"
fi

build_colabfold_base_command
TARGET_COUNT="$(count_tsv_rows "$MSA_WORKSPACE/outputs/phase1/nonredundant_targets.tsv")"

if [[ "$TARGET_COUNT" -le 0 ]]; then
  echo "[$WORKSPACE_LABEL] no targets found after preparation; nothing to run." >&2
  exit 2
fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run prepared: $MSA_WORKSPACE"
  echo "Targets: $TARGET_COUNT"
  echo "Strategy: $([[ "$SPLIT_FASTA" == "1" ]] && echo split || echo single)"
  if [[ "$SPLIT_FASTA" == "1" ]]; then
    split_fasta_balanced "$MSA_WORKSPACE/outputs/phase1/nonredundant_targets.fasta" "$MSA_WORKSPACE/outputs/phase1/splits" $(normalize_devices "$GPU_IDS")
    cat "$MSA_WORKSPACE/outputs/phase1/splits/split_manifest.tsv"
  fi
  exit 0
fi

workflow_run_stage \
  "$WORKSPACE_LABEL::msa::pdb_dssp" "$WORKSPACE_LABEL" msa pdb_dssp \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|msa|pdb_dssp|$RUN_PDB_DSSP" \
  "$MSA_WORKSPACE/logs/phase3_pdb_msa_workspace.log" msa_pdb_dssp_ready 0 "" \
  run_msa_pdb_dssp_stage
workflow_run_stage \
  "$WORKSPACE_LABEL::msa::prediction" "$WORKSPACE_LABEL" msa prediction \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|msa|prediction|$MSA_MODE|$MODEL_TYPE|$NUM_MODELS|$NUM_RECYCLE|$NUM_SEEDS|$SPLIT_FASTA" \
  "$MSA_WORKSPACE/logs/phase2_predict_msa.driver.log" msa_prediction_ready "$TARGET_COUNT" "$PRED_ROOT" \
  run_msa_prediction_stage
if [[ "$WORKFLOW_STAGE_RAN" == "1" ]]; then
  workflow_state_invalidate_tasks "MSA prediction outputs changed" \
    "$WORKSPACE_LABEL::msa::index" \
    "$WORKSPACE_LABEL::msa::af2_dssp" \
    "$WORKSPACE_LABEL::msa::evaluation"
fi
workflow_run_stage \
  "$WORKSPACE_LABEL::msa::index" "$WORKSPACE_LABEL" msa index \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|msa|index|$(workflow_source_stamp "$PROJECT_ROOT/src/ss_upper_limit/phase2.py")" \
  "$MSA_WORKSPACE/logs/phase2_index_msa.log" msa_index_ready 0 "" \
  run_msa_index_stage
workflow_run_stage \
  "$WORKSPACE_LABEL::msa::af2_dssp" "$WORKSPACE_LABEL" msa af2_dssp \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|msa|af2_dssp|$(workflow_source_stamp "$PROJECT_ROOT/src/ss_upper_limit/phase3.py")" \
  "$MSA_WORKSPACE/logs/phase3_af2_msa.log" msa_af2_dssp_ready 0 "" \
  run_msa_af2_dssp_stage
workflow_run_stage \
  "$WORKSPACE_LABEL::msa::evaluation" "$WORKSPACE_LABEL" msa evaluation \
  "$WORKFLOW_CHECKPOINT_VERSION|$WORKSPACE_LABEL|msa|evaluation|$(workflow_source_stamp "$PROJECT_ROOT/src/ss_upper_limit/phase5.py" "$PROJECT_ROOT/src/ss_upper_limit/secondary_metrics.py")" \
  "$MSA_WORKSPACE/logs/phase5_eval_msa.log" msa_evaluation_ready 0 "" \
  run_msa_evaluation_stage

date --iso-8601=seconds >"$DONE_MARKER"
echo "MSA comparison finished: $MSA_WORKSPACE"
