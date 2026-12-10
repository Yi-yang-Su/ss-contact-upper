# ss-contact-upper

Secondary-structure and contact upper-limit benchmarking across AlphaFold2,
AlphaFold 3, Boltz-1 and ESMFold, with MSA versus single-sequence comparisons
and natural-reference transfer decoupling across 408 CATH H-level domains.

- **Manuscript**: *Inference-time information and reference selection in protein structure recovery* (Yiyang Su, School of Life Sciences, Tsinghua University; ORCID `0009-0002-5660-2126`).
- **Zenodo Open Data Archive (v1.0.0)**: [https://doi.org/10.5281/zenodo.24857099](https://doi.org/10.5281/zenodo.24857099) (Concept DOI: `10.5281/zenodo.24857098`).
- **Preprint / Journal link**: bioRxiv preprint link and journal publication link will be added here upon posting/acceptance.

## Quick start (CPU)

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-tested.txt
python -m pip install -e .
python -m pytest -q
ssul --help
python inference/run.py --help
python evaluation/score_labels.py --help
python analysis/paired_bootstrap.py --help
python tools/verify_release.py
```

GPU model environments are separate. See [inference](inference/README.md),
[local MSA protocol](msa/README.md), [evaluation](evaluation/README.md),
[analysis](analysis/README.md), and [figure replay](figures/README.md).
No model or search is started by installation or verification.

## Contents and Zenodo open archive

This GitHub repository holds the code, evaluation scripts, plotting scripts,
machine-readable summary tables, and frozen evidence index:

- `src/ss_upper_limit/`, `scripts/`: original pipeline and evaluation modules.
- `inference/`: explicit AF2 / AF3 / Boltz-1 / ESMFold launch entry point.
- `msa/`: frozen local-search recipe and source of filtering parameters.
- `evaluation/`: Q3/Q5/Q8, SOV'99, contact and β-turn implementations.
- `analysis/`: paired bootstrap plus historical extension/TS115 code.
- `data_index/`: frozen evidence index (`DATA_INDEX_FROZEN.tsv` with SHA-256 checksums).
- `tables/`: machine-readable main and supplementary TSV tables.
- `figures/`: captions and original plotting scripts; no rendered large figures.

The full study-specific supporting data archives and compiled supplementary
workbook are openly deposited on Zenodo at
[https://doi.org/10.5281/zenodo.24857099](https://doi.org/10.5281/zenodo.24857099):

1. `ss_upper_limit_core_data.zip` (`174,535,817 B`, MD5 `e1f809dc912c61910ac568b159db5579`): full-precision supporting tables and result-to-evidence guide.
2. `ss_upper_limit_natural_reference_reproduction.zip` (`2,269,677,546 B`, MD5 `f535281b2777e4fc26ba79e317caa2f5`): native labels, paths, masks, position counts, bootstrap indices and reproducible analysis commands for CATH/SCOPe transfer analyses.
3. `ss_upper_limit_archive_data.zip` (`7,722,917,556 B`, MD5 `e993996ebfb6d26f125862ce18c4651b`): additional indexed sources for the structure-recovery analyses.
4. `Supplementary_Tables.xlsx` (`7,588,917 B`, MD5 `22b6b9a5fe9418a9cb1d1c3210ca0535`): compiled 12-sheet workbook (`S1`–`S12`).

Original scripts preserve scientific logic with server-specific paths
sanitized. Full end-to-end reproduction requires external third-party tools,
databases, and model weights obtained separately under their upstream licences.
See `SOURCE_PROVENANCE.tsv` for original and exported hashes and `SHA256SUMS`
for the repository payload.

## 中文简介

本仓库提供论文《*Inference-time information and reference selection in protein structure recovery*》的推理入口、评估代码、配对统计、图注与出图脚本、机器可读表格及冻结数据索引。完整研究数据包（`core_data`、`natural_reference_reproduction`、`archive_data` 三大压缩包）与 12 表汇总工作簿 `Supplementary_Tables.xlsx` 已在 Zenodo 永久公开归档：[https://doi.org/10.5281/zenodo.24857099](https://doi.org/10.5281/zenodo.24857099)。仓库不包含原始大体积 MSA、第三方模型权重或原始坐标文件；完整复现需按上游许可自行获取外部工具与数据库。

## Licence and attribution

- Project code: [MIT](LICENSE).
- Original data, tables, workbook and index: CC BY 4.0.
- Third-party resources (UniRef30, ColabFoldDB, CATH v4.4, SCOPe 2.08, DSSP, AlphaFold2, AlphaFold 3 non-commercial academic terms, Boltz-1, ESMFold): upstream terms retained; see [NOTICE](NOTICE) for full attribution.
