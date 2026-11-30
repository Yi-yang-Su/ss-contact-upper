# ss-contact-upper

Secondary-structure and contact upper-limit benchmarking across AF2, AF3,
Boltz-1 and ESMFold, with MSA versus single-sequence comparisons.
Paper: **forthcoming**. Zenodo DOI: **PENDING — to be filled after deposit**.
The paper link will be added after journal acceptance.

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

## Contents and reproduction scope

- `src/ss_upper_limit/`, `scripts/`: original pipeline and evaluation modules.
- `inference/`: explicit AF2 / AF3 / Boltz-1 / ESMFold launch entry point.
- `msa/`: frozen local-search recipe and source of filtering parameters.
- `evaluation/`: Q3/Q5/Q8, SOV'99, contact and TURN implementations.
- `analysis/`: paired bootstrap plus historical extension/TS115 code.
- `data_index/`: frozen evidence index and pending artifact download manifest.
- `tables/`: all current machine-readable main and supplementary TSVs.
- `figures/`: captions and original plotting scripts; no rendered large figures.

Original scripts preserve scientific logic but their server-specific paths have
been sanitized. Historical replay requires the original relative data tree and
external tools; it has not been run from a public Zenodo deposit. A source copy
is not evidence of successful full reproduction. Some original scripts use
historical defaults; use the frozen protocol for the intended cohort/condition.
See SOURCE_PROVENANCE.tsv for original and exported hashes. Frozen index hashes
refer to original artifacts, not rewritten public copies. SHA256SUMS covers the
release payload (excluding itself). Some evidence assets remain deposit_pending.

## 中文简介

本仓库提供蛋白质二级结构与接触上限比较的推理入口、评估代码、配对统计、
图注与出图脚本、机器可读表格及冻结数据索引。论文 forthcoming；Zenodo DOI
尚待存档后回填，期刊接受后补论文链接。源码保留原始来源哈希和公开副本哈希。
历史脚本的内部路径已脱敏；全流程复现还需要外部工具和待存档的数据树。
冻结索引列出的文件不等于已全部公开下载，空下载地址明确表示待存档。
不包含正文或附录全文、原始 MSA、模型权重、坐标文件及大图。

## Licence and attribution

Project code: [MIT](LICENSE). Original data/tables/index: CC BY 4.0.
See [NOTICE](NOTICE) for attribution and third-party resource terms.
Please cite this repository and the paper when available, and credit upstream
databases and tools. Model parameters must be obtained separately under their
upstream terms.
