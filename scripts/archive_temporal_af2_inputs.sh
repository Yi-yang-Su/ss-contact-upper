#!/bin/bash
set -euo pipefail

PROJECT=./research
H=$PROJECT/homologous_structure_ceiling
RUN=$H/model_runs/temporal_model_complete
PARAM_DIR=./external/home/.cache/colabfold/params
PY=./external/conda/envs/ss_upper_limit/bin/python
STAMP=${ARCHIVE_STAMP:-20260926}
OUT=${1:-$PROJECT/reproducibility_archives/temporal_af2_$STAMP}

if [[ -e "$OUT/.archive_complete" ]]; then
  echo "archive already complete: $OUT"
  exit 0
fi
mkdir -p "$OUT"/{a3m,configs,software,weights,scripts,checksums}

cp -a "$RUN/af2/shared_msa_input/." "$OUT/a3m/"

while IFS= read -r file; do
  rel=${file#"$RUN/"}
  mkdir -p "$OUT/configs/$(dirname "$rel")"
  cp -a "$file" "$OUT/configs/$rel"
done < <(find "$RUN/af2" -maxdepth 4 -type f \( -name config.json -o -name config.toml \) | sort)

for file in \
  "$RUN/source_workspace/config.toml" \
  "$RUN/source_workspace/temporal_model_workspace.json"; do
  [[ -f "$file" ]] && cp -a "$file" "$OUT/configs/"
done

for file in \
  run_temporal_af2_conditions.sh run_temporal_model_matrix.sh finalize_temporal_model_matrix.sh \
  launch_temporal_matrix.sh restart_temporal_matrix.sh prepare_temporal_model_workspace.py \
  summarize_temporal_model_results.py audit_temporal_msa.py evaluate_tertiary_metrics.py; do
  [[ -f "$H/$file" ]] && cp -a "$H/$file" "$OUT/scripts/"
done

weight=$PARAM_DIR/params_model_1_ptm.npz
test -s "$weight"
sha256sum "$weight" >"$OUT/weights/params_model_1_ptm.sha256"
stat --printf='path=%n\nsize_bytes=%s\nmtime=%y\n' "$weight" >"$OUT/weights/params_model_1_ptm.metadata.txt"
cp -a "$PARAM_DIR/LICENSE" "$PARAM_DIR/download_finished.txt" "$OUT/weights/"

{
  "$PY" --version
  ./external/conda/envs/ss_upper_limit/bin/pip show colabfold biopython jax jaxlib numpy pandas 2>/dev/null | grep -E '^(Name|Version):'
  ./external/home/.local/bin/USalign 2>&1 | head -n 4 || true
  sha256sum "$H/run_temporal_model_matrix.sh" "$H/run_temporal_af2_conditions.sh" "$H/finalize_temporal_model_matrix.sh"
} >"$OUT/software/versions.txt"
./external/conda/envs/ss_upper_limit/bin/pip freeze >"$OUT/software/pip-freeze.txt"
cp -a "$PROJECT/environment.yml" "$OUT/software/environment.yml"

find "$OUT/a3m" -maxdepth 1 -type f -name '*.a3m' -printf '%f\n' | sort >"$OUT/a3m_files.txt"
test "$(wc -l <"$OUT/a3m_files.txt")" -eq 200
(cd "$OUT/a3m" && sha256sum -- *.a3m | sort -k2) >"$OUT/checksums/a3m_sha256.txt"

"$PY" - "$OUT" "$weight" <<'PY'
import hashlib, json, sys
from pathlib import Path
out=Path(sys.argv[1]); weight=Path(sys.argv[2])
digest=hashlib.sha256()
with weight.open('rb') as handle:
  for chunk in iter(lambda: handle.read(8*1024*1024), b''): digest.update(chunk)
configs=list((out/'configs').rglob('config.json'))
data={
  'archive_version':1,
  'purpose':'Exact temporal AF2 input and configuration archive',
  'a3m_count':len(list((out/'a3m').glob('*.a3m'))),
  'prediction_config_count':len(configs),
  'colabfold_version':'1.6.1',
  'model_type':'alphafold2_ptm',
  'model_name':'model_1_ptm',
  'random_seed':20260912,
  'weight_source_path':str(weight),
  'weight_size_bytes':weight.stat().st_size,
  'weight_sha256':digest.hexdigest(),
  'msa_database_snapshot':'unknown; A3M files are archived as the immutable operational input',
  'notes':['The weight binary is identified by path, size and SHA-256; it is not duplicated in this archive.',
           'Rerun from archived A3M files to avoid changes in the live MMseqs2 service.']
}
(out/'manifest.json').write_text(json.dumps(data,indent=2)+'\n')
PY

(cd "$OUT" && find a3m configs software weights scripts -type f -print0 | sort -z | xargs -0 sha256sum) >"$OUT/checksums/archive_files_sha256.txt"
tar -C "$(dirname "$OUT")" -czf "$OUT.tar.gz" "$(basename "$OUT")"
sha256sum "$OUT.tar.gz" >"$OUT.tar.gz.sha256"
touch "$OUT/.archive_complete"
echo "archive=$OUT"
echo "tar=$OUT.tar.gz"
cat "$OUT/manifest.json"
