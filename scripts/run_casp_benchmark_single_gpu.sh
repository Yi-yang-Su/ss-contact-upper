#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <workspace_dir> <gpu_id|cpu>"
  exit 1
fi

WORKSPACE="$1"
DEVICE="$2"
ENV_BIN="./external/conda/envs/ss_upper_limit/bin"
export PATH="$ENV_BIN:${PATH}"

export XLA_PYTHON_CLIENT_PREALLOCATE="false"
if [[ "$DEVICE" == "cpu" ]]; then
  unset CUDA_VISIBLE_DEVICES
  export JAX_PLATFORMS="cpu"
  unset XLA_FLAGS
else
  export LD_LIBRARY_PATH="./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cuda_nvcc/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cuda_cupti/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cublas/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cudnn/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cufft/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cusolver/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/cusparse/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/nvjitlink/lib:./external/conda/envs/ss_upper_limit/lib/python3.11/site-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH:-}"
  export CUDA_VISIBLE_DEVICES="$DEVICE"
  export JAX_PLATFORMS="cuda"
  export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
fi

export MPLBACKEND="${MPLBACKEND:-Agg}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
unset DISPLAY
unset WAYLAND_DISPLAY

mkdir -p "$WORKSPACE/logs"
mkdir -p "$WORKSPACE/outputs/phase2/predicted_structures"
mkdir -p "$WORKSPACE/outputs/phase3/dssp_pdb"
mkdir -p "$WORKSPACE/outputs/phase3/dssp_af2"
mkdir -p "$WORKSPACE/outputs/phase5/reports"

"$ENV_BIN/ssul" --config "$WORKSPACE/config.toml" phase3-dssp --source pdb >"$WORKSPACE/logs/phase3_pdb.log" 2>&1

"$ENV_BIN/colabfold_batch" \
  --msa-mode single_sequence \
  --num-models 1 \
  --num-recycle 1 \
  --sort-queries-by length \
  --overwrite-existing-results \
  "$WORKSPACE/outputs/phase1/nonredundant_targets.fasta" \
  "$WORKSPACE/outputs/phase2/predicted_structures" \
  >"$WORKSPACE/logs/phase2_predict.log" 2>&1

"$ENV_BIN/ssul" --config "$WORKSPACE/config.toml" phase2-index >"$WORKSPACE/logs/phase2_index.log" 2>&1
"$ENV_BIN/ssul" --config "$WORKSPACE/config.toml" phase3-dssp --source af2 >"$WORKSPACE/logs/phase3_af2.log" 2>&1
"$ENV_BIN/ssul" --config "$WORKSPACE/config.toml" phase5-evaluate >"$WORKSPACE/logs/phase5_eval.log" 2>&1
