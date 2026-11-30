#!/usr/bin/env bash
set -euo pipefail

ROOT="./research"
READY_ROOT="$ROOT/ready_run"
ENV_PY="./external/conda/envs/ss_upper_limit/bin/python"
ENV_SSUL="./external/conda/envs/ss_upper_limit/bin/ssul"
ENV_COLABFOLD="./external/conda/envs/ss_upper_limit/bin/colabfold_batch"

export LD_LIBRARY_PATH="./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cuda_nvcc/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cuda_cupti/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cublas/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cudnn/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cufft/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cusolver/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cusparse/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/nvjitlink/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
export JAX_PLATFORMS="cuda"
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
unset DISPLAY
unset WAYLAND_DISPLAY

mkdir -p "$READY_ROOT/logs"
mkdir -p "$READY_ROOT/outputs/phase1"
mkdir -p "$READY_ROOT/outputs/phase2/predicted_structures"
mkdir -p "$READY_ROOT/outputs/phase3/dssp_pdb"
mkdir -p "$READY_ROOT/outputs/phase3/dssp_af2"
mkdir -p "$READY_ROOT/outputs/phase5/reports"

"$ENV_PY" - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("./research")
ready_root = root / "ready_run"

ready_tsv = root / "outputs/phase3/pdb_dssp_ready_targets.tsv"
ready_fasta = root / "outputs/phase3/pdb_dssp_ready_targets.fasta"
main_pdb_manifest = root / "outputs/phase2/pdb_manifest.tsv"
main_dssp_manifest = root / "outputs/phase3/dssp_pdb_manifest.tsv"
main_dssp_dir = root / "outputs/phase3/dssp_pdb"

out_phase1 = ready_root / "outputs/phase1"
out_phase2 = ready_root / "outputs/phase2"
out_phase3 = ready_root / "outputs/phase3"

targets = pd.read_csv(ready_tsv, sep="\t").sort_values("target_id").reset_index(drop=True)
targets.to_csv(out_phase1 / "nonredundant_targets.tsv", sep="\t", index=False)
(out_phase1 / "nonredundant_targets.fasta").write_text(ready_fasta.read_text(), encoding="utf-8")

entry_ids = sorted(set(targets["entry_id"]))
pdb_manifest = pd.read_csv(main_pdb_manifest, sep="\t")
pdb_manifest = pdb_manifest[pdb_manifest["entry_id"].isin(entry_ids)].copy().sort_values("entry_id")
pdb_manifest.to_csv(out_phase2 / "pdb_manifest.tsv", sep="\t", index=False)

dssp_manifest = pd.read_csv(main_dssp_manifest, sep="\t")
dssp_manifest = dssp_manifest[dssp_manifest["target_id"].isin(set(targets["target_id"]))].copy().sort_values("target_id")
dssp_manifest.to_csv(out_phase3 / "dssp_pdb_manifest.tsv", sep="\t", index=False)

for row in targets.itertuples(index=False):
    src = main_dssp_dir / f"{row.target_id}.tsv"
    dst = out_phase3 / "dssp_pdb" / f"{row.target_id}.tsv"
    if not dst.exists():
        dst.write_text(src.read_text(), encoding="utf-8")

records = targets[["target_id", "sequence", "sequence_length"]].copy()
gpu_buckets = {0: [], 1: []}
bucket_lengths = {0: 0, 1: 0}
for row in records.sort_values("sequence_length", ascending=False).itertuples(index=False):
    gpu_id = 0 if bucket_lengths[0] <= bucket_lengths[1] else 1
    gpu_buckets[gpu_id].append(row)
    bucket_lengths[gpu_id] += int(row.sequence_length)

source_headers = {}
current_id = None
current_header = None
sequence_parts = []
with ready_fasta.open("r", encoding="utf-8") as handle:
    for line in handle:
        if line.startswith(">"):
            if current_id is not None:
                source_headers[current_id] = (current_header, "".join(sequence_parts))
            current_header = line[1:].strip()
            current_id = current_header.split()[0]
            sequence_parts = []
        else:
            sequence_parts.append(line.strip())
    if current_id is not None:
        source_headers[current_id] = (current_header, "".join(sequence_parts))

for gpu_id, rows in gpu_buckets.items():
    split_tsv = out_phase1 / f"ready_targets_gpu{gpu_id}.tsv"
    split_fasta = out_phase1 / f"ready_targets_gpu{gpu_id}.fasta"
    frame = pd.DataFrame([r._asdict() for r in rows]).sort_values("target_id").reset_index(drop=True)
    frame.to_csv(split_tsv, sep="\t", index=False)
    with split_fasta.open("w", encoding="utf-8") as out:
        for row in frame.itertuples(index=False):
            header, sequence = source_headers[row.target_id]
            out.write(f">{header}\n")
            for start in range(0, len(sequence), 80):
                out.write(sequence[start : start + 80] + "\n")
PY

run_gpu() {
  local gpu_id="$1"
  local split_fasta="$READY_ROOT/outputs/phase1/ready_targets_gpu${gpu_id}.fasta"
  local out_dir="$READY_ROOT/outputs/phase2/predicted_structures/gpu${gpu_id}"
  mkdir -p "$out_dir"
  CUDA_VISIBLE_DEVICES="$gpu_id" "$ENV_COLABFOLD" \
    --num-models 1 \
    --num-recycle 1 \
    --overwrite-existing-results \
    "$split_fasta" \
    "$out_dir" \
    >"$READY_ROOT/logs/gpu${gpu_id}.log" 2>&1
}

run_gpu 0 &
PID0=$!
run_gpu 1 &
PID1=$!

wait "$PID0"
wait "$PID1"

"$ENV_SSUL" --config "$READY_ROOT/config.toml" phase2-index >"$READY_ROOT/logs/phase2_index.log" 2>&1
"$ENV_SSUL" --config "$READY_ROOT/config.toml" phase3-dssp --source af2 >"$READY_ROOT/logs/phase3_af2.log" 2>&1
"$ENV_SSUL" --config "$READY_ROOT/config.toml" phase5-evaluate >"$READY_ROOT/logs/phase5_eval.log" 2>&1
