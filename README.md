# ss-contact-upper

Secondary-structure and contact upper-limit benchmarking across AlphaFold2,
AlphaFold 3, Boltz-1 and ESMFold, with MSA versus single-sequence comparisons
and natural-reference transfer decoupling across 408 CATH H-level domains.

- **Manuscript**: *Inference-time information and reference selection in protein structure recovery* (Yiyang Su, School of Life Sciences, Tsinghua University; ORCID `0009-0002-5660-2126`).
- **Release** [v1.0.1](https://github.com/Yi-yang-Su/ss-contact-upper/releases/tag/v1.0.1) · [Zenodo 1.0.1](https://doi.org/10.5281/zenodo.25184397) · [All data versions](https://doi.org/10.5281/zenodo.24857098)
- **Earlier data** [Zenodo 1.0.0](https://doi.org/10.5281/zenodo.24857099)

## What changed in 1.0.1

The last 666 rows in Table S9 use the 7 December 2026 uniform local-MSA TS115 rerun. The preceding 1,608 historical records retain their measurements. S9 now has 59 columns instead of 46 so that all 19 fields of the comparison table are retained. The nine TS115 records in the full-precision Table 4 source use the same rerun. Displayed conclusions are unchanged.

Table S12 describes 27 sources for which names and checksums are available. The files themselves are not in the deposit. Their download links are blank. The data and workbook use portable source labels. For original and public hashes, see the [evidence index](data_index/README.md).

## Find the underlying results

| Result | Source and interpretation |
|---|---|
| Figures 1–6 and S1–S27 | [Main captions](figures/main_figure_captions.md) and [supplementary captions](figures/si_captions.md) |
| Table 4 | [Historical benchmarks with T5c](tables/csbj_v2/Table4_historical_benchmarks_t5c.tsv) |
| Figure 6C | Historical filtered contact comparison, 33 TS115 and 244 CATH408 targets |
| Table S9 | [Combined data](tables/csbj_v2_si/S9_csbj_v2.tsv) and [19-field comparison](tables/csbj_v2_si/US-XBENCH-B_csbj_v2.tsv). Updated TS115 contact comparison on 47 targets, unfiltered Q3 on 82 |
| Table S12 | [Source inventory](tables/csbj_v2_si/S12_csbj_v2.tsv) |
| Natural-reference analyses | Natural-reference ZIP, including the normalized member manifest |

## Archived files

Download the [four files on Zenodo](https://zenodo.org/records/25184397). Use [ZENODO_SHA256SUMS](ZENODO_SHA256SUMS) for the outer files and the [member list](data_index/PUBLIC_MEMBER_SHA256.tsv) for individual files.

| File | Bytes | MD5 |
|---|---:|---|
| `ss_upper_limit_core_data.zip` | 177,487,396 | `87ba877c89ac91aa0e29466167cef05d` |
| `ss_upper_limit_natural_reference_reproduction.zip` | 2,258,975,371 | `6f53d170dc90582029e071ae50049b07` |
| `ss_upper_limit_archive_data.zip` | 7,744,169,843 | `c4562799d8427d5250acf391785ae78b` |
| `Supplementary_Tables.xlsx` | 7,591,015 | `252447bf8005c6bf9b2f1f775387a30a` |

The workbook contains S1–S12. The core ZIP contains supporting tables and evidence guides. The archive ZIP contains additional results and offline readers. The natural-reference ZIP contains the CATH and SCOPe analysis materials. Historical display labels, logs and source hashes retain their original meaning. Some external software, data resources and model parameters require separate access under upstream terms. No model inference or end-to-end data replay was performed for this release.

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

## 中文简介

本版本与 [Zenodo 1.0.1](https://doi.org/10.5281/zenodo.25184397) 配套。S9 末 666 行和 Table 4 的 TS115 底表对齐 2026 年 12 月 7 日复跑。S12 的 27 项仅收录来源名称和校验值。核验解压文件请使用公开成员清单中的公开哈希，历史来源哈希保留原义。

## Licence and attribution

- Project code: [MIT](LICENSE).
- Original data, tables, workbook and index: CC BY 4.0.
- Third-party resources (UniRef30, ColabFoldDB, CATH v4.4, SCOPe 2.08, DSSP, AlphaFold2, AlphaFold 3 non-commercial academic terms, Boltz-1, ESMFold): upstream terms retained; see [NOTICE](NOTICE) for full attribution.
