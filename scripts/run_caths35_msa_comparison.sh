#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-./research}"
CATHS35_ROOT="${CATHS35_ROOT:-./external/user-data/data/CATH/CATH_classification_4_4_0/CATHs35_extract_pdb}"
SOURCE_WORKSPACE="${SOURCE_WORKSPACE:-$ROOT/benchmarks/caths35_run}"
MSA_ROOT="${MSA_ROOT:-$ROOT/msa_runs}"
MSA_WORKSPACE="${MSA_WORKSPACE:-$MSA_ROOT/caths35_run}"
GPU_IDS_RAW="${1:-${GPU_IDS:-0,1}}"
WORKER="$ROOT/scripts/run_msa_comparison_workspace.sh"
ENV_BIN="${ENV_BIN:-./external/conda/envs/ss_upper_limit/bin}"
PYTHON="${PYTHON:-$ENV_BIN/python}"

PREPARE="${PREPARE:-1}"
OVERWRITE_PREPARE="${OVERWRITE_PREPARE:-0}"
RUN_PDB_DSSP="${RUN_PDB_DSSP:-1}"
OVERWRITE_PDB_DSSP="${OVERWRITE_PDB_DSSP:-0}"
RUN_MSA="${RUN_MSA:-1}"
SPLIT_FASTA="${SPLIT_FASTA:-1}"
MAX_TARGETS="${MAX_TARGETS:-}"
STANDARD_ONLY="${STANDARD_ONLY:-0}"
STRICT_CATH_SEQUENCE="${STRICT_CATH_SEQUENCE:-0}"
ALLOW_SEQUENCE_MISMATCH="${ALLOW_SEQUENCE_MISMATCH:-0}"
DRY_RUN="${DRY_RUN:-0}"
WORKSPACE_LABEL="${WORKSPACE_LABEL:-caths35_run}"
PROGRESS_POLL_SECONDS="${PROGRESS_POLL_SECONDS:-60}"

usage() {
  cat <<EOF
Usage: $0 [gpu_ids|cpu]

Environment overrides:
  ROOT=$ROOT
  CATHS35_ROOT=$CATHS35_ROOT
  SOURCE_WORKSPACE=$SOURCE_WORKSPACE
  MSA_ROOT=$MSA_ROOT
  MSA_WORKSPACE=$MSA_WORKSPACE
  ENV_BIN=$ENV_BIN
  PREPARE=1
  OVERWRITE_PREPARE=0
  RUN_PDB_DSSP=1
  OVERWRITE_PDB_DSSP=0
  RUN_MSA=1
  SPLIT_FASTA=1
  MAX_TARGETS=
  STANDARD_ONLY=0
  STRICT_CATH_SEQUENCE=0
  ALLOW_SEQUENCE_MISMATCH=0
  DRY_RUN=0

Examples:
  $0 0,1
  MAX_TARGETS=100 DRY_RUN=1 OVERWRITE_PREPARE=1 $0 0,1
  PREPARE=0 RUN_PDB_DSSP=0 SKIP_PREDICTION=1 $0 0,1
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

timestamp() {
  date --iso-8601=seconds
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

require_executable() {
  local path="$1"
  if [[ ! -x "$path" ]]; then
    echo "Required executable is missing or not executable: $path" >&2
    exit 2
  fi
}

require_executable "$WORKER"
require_executable "$PYTHON"

export PATH="$ENV_BIN:${PATH}"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
unset DISPLAY
unset WAYLAND_DISPLAY

mkdir -p "$MSA_ROOT/logs" "$SOURCE_WORKSPACE/logs"
DRIVER_LOG="$MSA_ROOT/logs/${WORKSPACE_LABEL}.driver.log"
ENV_LOG="$MSA_ROOT/logs/${WORKSPACE_LABEL}.env"

{
  echo "root=$ROOT"
  echo "caths35_root=$CATHS35_ROOT"
  echo "source_workspace=$SOURCE_WORKSPACE"
  echo "msa_workspace=$MSA_WORKSPACE"
  echo "gpu_ids=$GPU_IDS_RAW"
  echo "started_at=$(timestamp)"
  echo "prepare=$PREPARE"
  echo "run_pdb_dssp=$RUN_PDB_DSSP"
  echo "run_msa=$RUN_MSA"
  echo "split_fasta=$SPLIT_FASTA"
  echo "max_targets=$MAX_TARGETS"
  echo "standard_only=$STANDARD_ONLY"
  echo "strict_cath_sequence=$STRICT_CATH_SEQUENCE"
  echo "dry_run=$DRY_RUN"
  echo "msa_mode=${MSA_MODE:-mmseqs2_uniref_env}"
  echo "model_type=${MODEL_TYPE:-alphafold2_ptm}"
  echo "num_models=${NUM_MODELS:-1}"
  echo "num_recycle=${NUM_RECYCLE:-3}"
  echo "num_seeds=${NUM_SEEDS:-1}"
  echo "use_templates=${USE_TEMPLATES:-0}"
} >"$ENV_LOG"

run_logged() {
  "$@" 2>&1 | tee -a "$DRIVER_LOG"
}

if [[ "$PREPARE" == "1" ]]; then
  prepare_args=(
    "$ROOT/scripts/prepare_caths35_benchmark.py"
    --caths35-root "$CATHS35_ROOT"
    --project-root "$ROOT"
    --output-root "$SOURCE_WORKSPACE"
    --benchmark-name "CATHS35"
  )
  if [[ "$OVERWRITE_PREPARE" == "1" ]]; then
    prepare_args+=(--overwrite)
  fi
  if [[ -n "$MAX_TARGETS" ]]; then
    prepare_args+=(--max-targets "$MAX_TARGETS")
  fi
  if [[ "$STANDARD_ONLY" == "1" ]]; then
    prepare_args+=(--standard-only)
  fi
  if [[ "$STRICT_CATH_SEQUENCE" == "1" ]]; then
    prepare_args+=(--strict-cath-sequence)
  fi
  if [[ "$ALLOW_SEQUENCE_MISMATCH" == "1" ]]; then
    prepare_args+=(--allow-sequence-mismatch)
  fi

  echo "[$(timestamp)] preparing CATHs35 source workspace: $SOURCE_WORKSPACE" | tee -a "$DRIVER_LOG"
  run_logged "$PYTHON" "${prepare_args[@]}"
else
  echo "[$(timestamp)] PREPARE=0; using existing source workspace: $SOURCE_WORKSPACE" | tee -a "$DRIVER_LOG"
fi

TARGETS_TSV="$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.tsv"
TARGETS_FASTA="$SOURCE_WORKSPACE/outputs/phase1/nonredundant_targets.fasta"
PDB_DSSP_MANIFEST="$SOURCE_WORKSPACE/outputs/phase3/dssp_pdb_manifest.tsv"

if [[ ! -f "$TARGETS_TSV" || ! -f "$TARGETS_FASTA" ]]; then
  echo "Prepared source workspace is incomplete: $SOURCE_WORKSPACE" >&2
  exit 2
fi

TARGET_COUNT="$(count_tsv_rows "$TARGETS_TSV")"
echo "[$(timestamp)] source target count: $TARGET_COUNT" | tee -a "$DRIVER_LOG"

if [[ "$RUN_PDB_DSSP" == "1" ]]; then
  if [[ "$OVERWRITE_PDB_DSSP" == "1" || ! -f "$PDB_DSSP_MANIFEST" ]]; then
    echo "[$(timestamp)] running source PDB DSSP for CATHs35" | tee -a "$DRIVER_LOG"
    "$ENV_BIN/ssul" --config "$SOURCE_WORKSPACE/config.toml" phase3-dssp --source pdb \
      >"$SOURCE_WORKSPACE/logs/phase3_pdb.log" 2>&1
  else
    echo "[$(timestamp)] source PDB DSSP manifest exists; skipping" | tee -a "$DRIVER_LOG"
  fi
fi

if [[ "$RUN_MSA" != "1" ]]; then
  echo "[$(timestamp)] RUN_MSA=0; source workspace is ready: $SOURCE_WORKSPACE" | tee -a "$DRIVER_LOG"
  exit 0
fi

if [[ ! -f "$PDB_DSSP_MANIFEST" ]]; then
  echo "Missing source PDB DSSP manifest: $PDB_DSSP_MANIFEST" >&2
  echo "Run with RUN_PDB_DSSP=1 before starting the MSA workspace." >&2
  exit 2
fi

echo "[$(timestamp)] running CATHs35 MSA workspace: $MSA_WORKSPACE" | tee -a "$DRIVER_LOG"
(
  ENV_BIN="$ENV_BIN" \
  WORKSPACE_LABEL="$WORKSPACE_LABEL" \
  SPLIT_FASTA="$SPLIT_FASTA" \
  GPU_IDS="$GPU_IDS_RAW" \
  PROGRESS_POLL_SECONDS="$PROGRESS_POLL_SECONDS" \
  DRY_RUN="$DRY_RUN" \
  "$WORKER" "$SOURCE_WORKSPACE" "$MSA_WORKSPACE" "$GPU_IDS_RAW"
) 2>&1 | tee -a "$DRIVER_LOG"

echo "[$(timestamp)] CATHs35 MSA run finished: $MSA_WORKSPACE" | tee -a "$DRIVER_LOG"
