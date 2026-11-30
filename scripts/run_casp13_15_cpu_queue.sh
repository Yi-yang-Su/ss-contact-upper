#!/usr/bin/env bash
set -euo pipefail

ROOT="./research"
cd "$ROOT"

for ds in benchmarks/casp13_run benchmarks/casp14_run benchmarks/casp15_run; do
  echo "[$(date -Is)] START $ds"
  ./scripts/run_casp_benchmark_single_gpu.sh "$ds" cpu
  echo "[$(date -Is)] DONE $ds"
done
