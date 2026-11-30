#!/bin/bash
set -euo pipefail
ROOT=./research
OUT=$ROOT/benchmark_summary_files
PY=./external/conda/envs/ss_upper_limit/bin/python
stamp=$(date +%Y%m%d_%H%M%S)
backup=$OUT/backups/rebuild_$stamp
mkdir -p "$backup"
for stem in secondary_structure_prediction_summary contact_prediction_summary completed_experiment_summary; do
  for ext in md xlsx docx; do cp "$OUT/$stem.$ext" "$backup/"; done
done
SS_UPPER_LIMIT_ROOT="$ROOT" "$PY" "$ROOT/scripts/update_temporal_benchmark_summaries.py"
qa=$(mktemp -d /tmp/ss_upper_limit_docx_qa.XXXXXX)
trap 'rm -rf -- "$qa"' EXIT
for stem in secondary_structure_prediction_summary contact_prediction_summary completed_experiment_summary; do
  grep -q 'TEMPORAL_POST_CUTOFF_START' "$OUT/$stem.md"
  unzip -tqq "$OUT/$stem.xlsx"
  unzip -tqq "$OUT/$stem.docx"
  libreoffice --headless --convert-to pdf --outdir "$qa" "$OUT/$stem.docx" >/dev/null 2>&1
  test -s "$qa/$stem.pdf"
  pdfinfo "$qa/$stem.pdf" | grep -E '^Pages:'
done
echo "benchmark summaries rebuilt; backup=$backup"
