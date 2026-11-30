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
mkdir -p "$READY_ROOT/outputs/phase2/predicted_structures"
mkdir -p "$READY_ROOT/outputs/phase3/dssp_af2"
mkdir -p "$READY_ROOT/outputs/phase5/reports"

run_gpu() {
  local gpu_id="$1"
  local split_fasta="$READY_ROOT/outputs/phase1/ready_targets_gpu${gpu_id}.fasta"
  local out_dir="$READY_ROOT/outputs/phase2/predicted_structures/gpu${gpu_id}"
  mkdir -p "$out_dir"
  CUDA_VISIBLE_DEVICES="$gpu_id" "$ENV_COLABFOLD" \
    --msa-mode single_sequence \
    --num-models 1 \
    --num-recycle 1 \
    --overwrite-existing-results \
    "$split_fasta" \
    "$out_dir" \
    >"$READY_ROOT/logs/gpu${gpu_id}.single_sequence.log" 2>&1
}

run_gpu 0 &
PID0=$!
run_gpu 1 &
PID1=$!

wait "$PID0"
wait "$PID1"

"$ENV_SSUL" --config "$READY_ROOT/config.toml" phase2-index >"$READY_ROOT/logs/phase2_index.single_sequence.log" 2>&1
"$ENV_SSUL" --config "$READY_ROOT/config.toml" phase3-dssp --source af2 >"$READY_ROOT/logs/phase3_af2.single_sequence.log" 2>&1
"$ENV_SSUL" --config "$READY_ROOT/config.toml" phase5-evaluate >"$READY_ROOT/logs/phase5_eval.single_sequence.log" 2>&1
