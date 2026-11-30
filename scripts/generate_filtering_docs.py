from __future__ import annotations

import csv
import json
import math
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ss_upper_limit.phase5 import _load_dssp_table, build_masked_alignment


STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
SCHEMES = ("q3", "q5", "q8")


@dataclass(frozen=True)
class WorkspaceSpec:
    name: str
    root: Path
    title: str
    kind: str
    source_summary: str
    source_evidence: str | None = None
    source_count_mode: str | None = None
    source_count_path: Path | None = None
    extra_notes: tuple[str, ...] = ()


WORKSPACES: tuple[WorkspaceSpec, ...] = (
    WorkspaceSpec(
        name="main_outputs",
        root=REPO_ROOT,
        title="主数据集当前主流程输出",
        kind="main_current",
        source_summary=(
            "基于 RCSB 严格时间切分检索得到的主数据集候选链。"
            "该流程是全项目的主评测入口。"
        ),
        source_evidence="config.toml + outputs/phase1/candidate_targets.tsv",
    ),
    WorkspaceSpec(
        name="ready_run",
        root=REPO_ROOT / "ready_run",
        title="主数据集 ready_run 完整评测子集",
        kind="main_ready",
        source_summary=(
            "继承自主数据集中已经完成 PDB DSSP 的 ready 目标，"
            "用于完整跑通 Phase 2-5 并产出论文级 summary。"
        ),
        source_evidence="主工作区 outputs/phase3/dssp_pdb_manifest.tsv + ready_run 自身 outputs/",
    ),
    WorkspaceSpec(
        name="pilot_run",
        root=REPO_ROOT / "pilot_run",
        title="主流程单目标 pilot workspace",
        kind="pilot",
        source_summary="用于验证 Phase 2-5 能否在极小样本上跑通的单目标试运行工作区。",
        source_evidence="pilot_run/outputs/",
        extra_notes=(
            "该 workspace 只保留了旧版单一 Q5 汇总文件，没有分开的 Q3/Q5/Q8 子目录。",
        ),
    ),
    WorkspaceSpec(
        name="casp13_run",
        root=REPO_ROOT / "benchmarks" / "casp13_run",
        title="CASP13 public whole-target benchmark",
        kind="casp",
        source_summary="CASP13 官网 public whole-target bundle 的单链 truth 目标集。",
        source_evidence="external/casp13/targets_extracted/*.pdb",
        source_count_mode="glob_pdb",
        source_count_path=REPO_ROOT / "external" / "casp13" / "targets_extracted",
    ),
    WorkspaceSpec(
        name="casp13_full_run",
        root=REPO_ROOT / "benchmarks" / "casp13_full_run",
        title="CASP13 fuller whole-target benchmark",
        kind="casp",
        source_summary="CASP13 官网 `_4invitees` whole-target fuller bundle 的单链 truth 目标集。",
        source_evidence="external/casp13/full_from_official/targets_whole_extracted/*.pdb",
        source_count_mode="glob_pdb",
        source_count_path=REPO_ROOT / "external" / "casp13" / "full_from_official" / "targets_whole_extracted",
    ),
    WorkspaceSpec(
        name="casp14_run",
        root=REPO_ROOT / "benchmarks" / "casp14_run",
        title="CASP14 public whole-target benchmark",
        kind="casp",
        source_summary="CASP14 官网 public whole-target bundle 的单链 truth 目标集。",
        source_evidence="external/casp14/targets_extracted/*.pdb",
        source_count_mode="glob_pdb",
        source_count_path=REPO_ROOT / "external" / "casp14" / "targets_extracted",
    ),
    WorkspaceSpec(
        name="casp14_full_run",
        root=REPO_ROOT / "benchmarks" / "casp14_full_run",
        title="CASP14 fuller whole-target benchmark",
        kind="casp",
        source_summary="CASP14 官网 `_4invitees` whole-target fuller bundle 的单链 truth 目标集。",
        source_evidence="external/casp14/full_from_official/targets_whole_extracted/*.pdb",
        source_count_mode="glob_pdb",
        source_count_path=REPO_ROOT / "external" / "casp14" / "full_from_official" / "targets_whole_extracted",
    ),
    WorkspaceSpec(
        name="casp15_run",
        root=REPO_ROOT / "benchmarks" / "casp15_run",
        title="CASP15 public TS-domain benchmark",
        kind="casp",
        source_summary="CASP15 官网 public TS-domain bundle 的单链 truth 目标集。",
        source_evidence="external/casp15/targets_extracted/*.pdb",
        source_count_mode="glob_pdb",
        source_count_path=REPO_ROOT / "external" / "casp15" / "targets_extracted",
    ),
    WorkspaceSpec(
        name="cb513_run",
        root=REPO_ROOT / "benchmarks" / "cb513_run",
        title="CB513 repeat-containing benchmark",
        kind="netsurfp",
        source_summary=(
            "经典 CB513 benchmark；truth 标签来自 NetSurfP 发布的 `CB513_HHblits.npz`，"
            "workspace 内再补齐真实 PDB 与 AF2 预测以便统一 contact/structure 分析。"
        ),
        source_evidence="external/netsurfp/CB513_HHblits.npz",
        source_count_mode="npz_pdbids",
        source_count_path=REPO_ROOT / "external" / "netsurfp" / "CB513_HHblits.npz",
        extra_notes=(
            "该 workspace 保留 benchmark 中的重复 target，因而 phase1 目标数高于 unique 版本。",
        ),
    ),
    WorkspaceSpec(
        name="cb513_unique_run",
        root=REPO_ROOT / "benchmarks" / "cb513_unique_run",
        title="CB513 unique benchmark",
        kind="netsurfp_unique",
        source_summary=(
            "CB513 的去重 unique 版本。repo 中未保留独立的原始 unique 输入文件，"
            "因此本说明从当前 workspace 已落盘的 phase1 目标列表开始记账。"
        ),
        source_evidence="benchmarks/cb513_unique_run/outputs/phase1/nonredundant_targets.tsv",
        extra_notes=(
            "与 `cb513_run` 相比，这个 workspace 的 phase1 目标数从 471 降到 399，"
            "体现了上游 unique 化后的差异。",
        ),
    ),
    WorkspaceSpec(
        name="ts115_run",
        root=REPO_ROOT / "benchmarks" / "ts115_run",
        title="TS115 benchmark",
        kind="netsurfp",
        source_summary=(
            "经典 TS115 benchmark；truth 标签来自 NetSurfP 发布的 `TS115_HHblits.npz`，"
            "workspace 内再补齐真实 PDB 与 AF2 预测以便统一 contact/structure 分析。"
        ),
        source_evidence="external/netsurfp/TS115_HHblits.npz",
        source_count_mode="npz_pdbids",
        source_count_path=REPO_ROOT / "external" / "netsurfp" / "TS115_HHblits.npz",
    ),
)


def relpath(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_tsv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return list(reader)


def count_rows(path: Path) -> int | None:
    rows = read_tsv_rows(path)
    return len(rows) if rows else (0 if path.exists() else None)


def status_counts(path: Path) -> dict[str, Any]:
    rows = read_tsv_rows(path)
    if not rows:
        return {
            "exists": path.exists(),
            "total": 0 if path.exists() else None,
            "ok": 0 if path.exists() else None,
            "non_ok": 0 if path.exists() else None,
            "ok_ids": set(),
            "statuses": {},
        }
    statuses: dict[str, int] = {}
    ok_ids: set[str] = set()
    for row in rows:
        status = (row.get("status") or "ok").strip() or "ok"
        statuses[status] = statuses.get(status, 0) + 1
        if status == "ok":
            target_id = row.get("target_id") or row.get("entry_id")
            if target_id:
                ok_ids.add(target_id)
    ok = statuses.get("ok", len(rows) if "status" not in rows[0] else 0)
    return {
        "exists": True,
        "total": len(rows),
        "ok": ok,
        "non_ok": len(rows) - ok,
        "ok_ids": ok_ids,
        "statuses": statuses,
    }


def source_count(spec: WorkspaceSpec) -> int | None:
    if spec.source_count_mode is None or spec.source_count_path is None:
        return None
    if spec.source_count_mode == "glob_pdb":
        return len(list(spec.source_count_path.glob("*.pdb")))
    if spec.source_count_mode == "npz_pdbids":
        obj = np.load(spec.source_count_path, allow_pickle=True)
        return int(len(obj["pdbids"]))
    raise ValueError(f"Unsupported source_count_mode: {spec.source_count_mode}")


def config_summary(config: dict[str, Any]) -> tuple[str, str, str]:
    dataset = config.get("dataset", {})
    dedup = config.get("dedup", {})
    evaluation = config.get("evaluation", {})

    query_bits = []
    if dataset.get("release_date_start") or dataset.get("release_date_end"):
        query_bits.append(
            f"release_date={dataset.get('release_date_start', '?')}..{dataset.get('release_date_end', '?')}"
        )
    if dataset.get("experimental_method"):
        query_bits.append(f"method={dataset['experimental_method']}")
    if dataset.get("resolution_max") is not None:
        query_bits.append(f"resolution<={dataset['resolution_max']}")
    if dataset.get("protein_only"):
        query_bits.append("protein_only=true")
    if dataset.get("monomer_only"):
        query_bits.append("monomer_only=true")
    if dataset.get("protein_instance_count") is not None:
        query_bits.append(f"protein_instance_count={dataset['protein_instance_count']}")
    if dataset.get("min_sequence_length") is not None or dataset.get("max_sequence_length") is not None:
        query_bits.append(
            f"seq_len={dataset.get('min_sequence_length', '?')}..{dataset.get('max_sequence_length', '?')}"
        )

    dedup_summary = (
        f"tool={dedup.get('tool', '-')}, identity={dedup.get('identity', '-')}, "
        f"coverage={dedup.get('coverage', '-')}, cov_mode={dedup.get('cov_mode', '-')}, "
        f"cluster_mode={dedup.get('cluster_mode', '-')}"
    )
    eval_summary = (
        f"use_plddt_mask={evaluation.get('use_plddt_mask', '-')}, "
        f"plddt_threshold={evaluation.get('plddt_threshold', '-')}, "
        f"boundary_tolerance={evaluation.get('boundary_tolerance', '-')}"
    )
    return ", ".join(query_bits) if query_bits else "-", dedup_summary, eval_summary


def has_nonstandard_sequence(sequence: str) -> bool:
    return set(str(sequence)) - STANDARD_AA != set()


def nonstandard_sequence_count(path: Path) -> int | None:
    rows = read_tsv_rows(path)
    if not rows:
        return 0 if path.exists() else None
    return sum(1 for row in rows if has_nonstandard_sequence(row.get("sequence", "")))


def parse_scheme_metrics(report_dir: Path, scheme: str) -> dict[str, Any] | None:
    scheme_metrics_path = report_dir / scheme / "metrics.json"
    if scheme_metrics_path.exists():
        return load_json(scheme_metrics_path)

    root_metrics = load_json(report_dir / "metrics.json")
    if root_metrics is None:
        return None

    if scheme in root_metrics:
        return root_metrics[scheme]

    if scheme == "q5" and "exact_q5_accuracy" in root_metrics:
        return {
            "scheme": "q5",
            "states": ["H", "G", "E", "T", "C"],
            "total_targets_evaluated": root_metrics.get("total_targets_evaluated"),
            "total_valid_residues": root_metrics.get("total_valid_residues"),
            "exact_q5_accuracy": root_metrics.get("exact_q5_accuracy"),
            "fuzzy_boundary_q5_accuracy": root_metrics.get("fuzzy_boundary_accuracy"),
            "masked_missing_truth_residues": root_metrics.get("masked_missing_truth_residues"),
            "masked_low_plddt_residues": root_metrics.get("masked_low_plddt_residues"),
            "global_sov_q5": root_metrics.get("global_sov_q5"),
            "sov_per_state": root_metrics.get("sov_per_state"),
        }
    return None


def pairwise_target_ids(report_dir: Path, scheme: str) -> set[str]:
    return set(pairwise_target_rows(report_dir, scheme))


def pairwise_target_rows(report_dir: Path, scheme: str) -> list[str]:
    candidates = [
        report_dir / scheme / "pairwise_metrics.tsv",
        report_dir / "pairwise_metrics.tsv" if scheme == "q5" else report_dir / f"pairwise_metrics_{scheme}.tsv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        rows = read_tsv_rows(path)
        return [row["target_id"] for row in rows if row.get("target_id")]
    return []


def phase1_target_rows(workspace_root: Path) -> list[str]:
    rows = read_tsv_rows(workspace_root / "outputs" / "phase1" / "nonredundant_targets.tsv")
    return [row["target_id"] for row in rows if row.get("target_id")]


def shared_dssp_targets(workspace_root: Path) -> list[str]:
    outputs = workspace_root / "outputs"
    pdb_ok = status_counts(outputs / "phase3" / "dssp_pdb_manifest.tsv")["ok_ids"]
    af2_ok = status_counts(outputs / "phase3" / "dssp_af2_manifest.tsv")["ok_ids"]
    if not pdb_ok or not af2_ok:
        return []
    valid_ids = set(pdb_ok) & set(af2_ok)
    return [target_id for target_id in phase1_target_rows(workspace_root) if target_id in valid_ids]


def analyze_zero_valid_targets(workspace_root: Path, target_counts: Counter[str], threshold: float) -> dict[str, Any]:
    outputs = workspace_root / "outputs"
    dssp_pdb_dir = outputs / "phase3" / "dssp_pdb"
    dssp_af2_dir = outputs / "phase3" / "dssp_af2"
    stats = {
        "count": int(sum(target_counts.values())),
        "with_any_low_plddt": 0,
        "with_any_missing_truth": 0,
        "all_residues_low_plddt": 0,
        "all_residues_missing_truth": 0,
        "low_only": 0,
        "missing_only": 0,
        "both_low_and_missing": 0,
        "examples": [],
    }
    example_budget = 10
    for target_id, multiplicity in sorted(target_counts.items()):
        truth_df = _load_dssp_table(dssp_pdb_dir, target_id)
        pred_df = _load_dssp_table(dssp_af2_dir, target_id)
        aligned = build_masked_alignment(
            truth_df,
            pred_df,
            label_column="q5",
            use_plddt_mask=True,
            plddt_threshold=threshold,
        )
        missing_truth = int(aligned["masked_missing_truth"].sum())
        low_plddt = int(aligned["masked_low_plddt"].sum())
        length = int(len(aligned))

        if low_plddt > 0:
            stats["with_any_low_plddt"] += multiplicity
        if missing_truth > 0:
            stats["with_any_missing_truth"] += multiplicity
        if low_plddt == length:
            stats["all_residues_low_plddt"] += multiplicity
        if missing_truth == length:
            stats["all_residues_missing_truth"] += multiplicity
        if low_plddt > 0 and missing_truth == 0:
            stats["low_only"] += multiplicity
        elif low_plddt == 0 and missing_truth > 0:
            stats["missing_only"] += multiplicity
        elif low_plddt > 0 and missing_truth > 0:
            stats["both_low_and_missing"] += multiplicity

        if example_budget > 0:
            stats["examples"].append(
                {
                    "target_id": target_id,
                    "occurrences": multiplicity,
                    "aligned_length": length,
                    "masked_missing_truth": missing_truth,
                    "masked_low_plddt": low_plddt,
                }
            )
            example_budget -= 1
    return stats


def metric_value(metrics: dict[str, Any] | None, key: str) -> str:
    if metrics is None:
        return "-"
    value = metrics.get(key)
    if value is None:
        return "-"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        return f"{value:.4f}"
    return str(value)


def format_delta(current: int | None, previous: int | None) -> str:
    if current is None or previous is None:
        return "-"
    delta = current - previous
    return f"{delta:+d}"


def make_row(stage: str, output_file: str, count: str, delta: str, rule: str, note: str) -> str:
    return f"| {stage} | `{output_file}` | {count} | {delta} | {rule} | {note} |"


def q_scheme_summary(report_dir: Path) -> dict[str, Any]:
    scheme_metrics = {scheme: parse_scheme_metrics(report_dir, scheme) for scheme in SCHEMES}
    scheme_rows = {scheme: pairwise_target_rows(report_dir, scheme) for scheme in SCHEMES}
    scheme_ids = {scheme: set(rows) for scheme, rows in scheme_rows.items()}
    available_rows = [rows for rows in scheme_rows.values() if rows]
    same_row_order = bool(available_rows) and all(rows == available_rows[0] for rows in available_rows[1:])
    available_counters = [Counter(rows) for rows in scheme_rows.values() if rows]
    same_ids = bool(available_counters) and all(counter == available_counters[0] for counter in available_counters[1:])
    return {
        "metrics": scheme_metrics,
        "rows": scheme_rows,
        "ids": scheme_ids,
        "same_ids": same_ids,
        "same_row_order": same_row_order,
    }


def build_main_current_stages(spec: WorkspaceSpec, config: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    outputs = spec.root / "outputs"
    report_dir = outputs / "phase5" / "reports"
    query_summary, dedup_summary, eval_summary = config_summary(config)
    candidate_count = count_rows(outputs / "phase1" / "candidate_targets.tsv")
    nonredundant_count = count_rows(outputs / "phase1" / "nonredundant_targets.tsv")
    pdb_manifest = status_counts(outputs / "phase2" / "pdb_manifest.tsv")
    dssp_pdb = status_counts(outputs / "phase3" / "dssp_pdb_manifest.tsv")
    prediction = status_counts(outputs / "phase2" / "prediction_manifest.tsv")
    dssp_af2 = status_counts(outputs / "phase3" / "dssp_af2_manifest.tsv")
    schemes = q_scheme_summary(report_dir)
    shared_targets = shared_dssp_targets(spec.root)
    shared_counter = Counter(shared_targets)
    eval_counter = Counter(schemes["rows"]["q5"])
    zero_valid_counts = shared_counter - eval_counter
    threshold = float(config.get("evaluation", {}).get("plddt_threshold", 50.0))
    zero_stats = analyze_zero_valid_targets(spec.root, zero_valid_counts, threshold) if zero_valid_counts else None

    prediction_note = (
        "主工作区 AF2 全量预测已完成，覆盖整个 1079 目标非冗余集。"
        if prediction["ok"] is not None
        else "当前主流程尚未重新发起全量主跑；manifest 缺失意味着这一段未完成。"
    )
    dssp_af2_note = (
        f"AF2 DSSP 已完成，成功 {dssp_af2['ok']} 个。"
        if dssp_af2["ok"] is not None
        else "当前主流程该步骤未产出可用目标。"
    )
    phase5_note = (
        f"主工作区 metrics 已更新，Q3/Q5/Q8 的 total_targets_evaluated 分别为 "
        f"{schemes['metrics']['q3'].get('total_targets_evaluated') if schemes['metrics']['q3'] else '-'} / "
        f"{schemes['metrics']['q5'].get('total_targets_evaluated') if schemes['metrics']['q5'] else '-'} / "
        f"{schemes['metrics']['q8'].get('total_targets_evaluated') if schemes['metrics']['q8'] else '-'}。"
        if schemes["metrics"]["q5"] and schemes["metrics"]["q5"].get("total_targets_evaluated") is not None
        else "主工作区 metrics 中尚未写出最终评估结果。"
    )

    stages = [
        make_row(
            "Phase 1 候选链检索",
            "outputs/phase1/candidate_targets.tsv",
            str(candidate_count) if candidate_count is not None else "-",
            "-",
            "RCSB 严格检索",
            query_summary,
        ),
        make_row(
            "Phase 1 去冗余",
            "outputs/phase1/nonredundant_targets.tsv",
            str(nonredundant_count) if nonredundant_count is not None else "-",
            format_delta(nonredundant_count, candidate_count),
            "MMseqs/CD-HIT 聚类",
            dedup_summary,
        ),
        make_row(
            "Phase 2 truth 结构下载",
            "outputs/phase2/pdb_manifest.tsv",
            str(pdb_manifest["total"]) if pdb_manifest["total"] is not None else "-",
            format_delta(pdb_manifest["total"], nonredundant_count),
            "为每个保留 target 下载真实结构",
            "主工作区当前下载数与去冗余目标数一致。",
        ),
        make_row(
            "Phase 3 PDB DSSP 成功",
            "outputs/phase3/dssp_pdb_manifest.tsv",
            str(dssp_pdb["ok"]) if dssp_pdb["ok"] is not None else "-",
            format_delta(dssp_pdb["ok"], pdb_manifest["total"]),
            "只保留成功生成 truth DSSP 的 target",
            f"失败 {dssp_pdb['non_ok'] if dssp_pdb['non_ok'] is not None else '-'} 个。",
        ),
        make_row(
            "Phase 2 AF2 预测",
            "outputs/phase2/prediction_manifest.tsv",
            str(prediction["ok"]) if prediction["ok"] is not None else "-",
            format_delta(prediction["ok"], dssp_pdb["ok"]),
            "对主工作区 nonredundant target 运行 ColabFold/AF2",
            prediction_note,
        ),
        make_row(
            "Phase 3 AF2 DSSP",
            "outputs/phase3/dssp_af2_manifest.tsv",
            str(dssp_af2["ok"]) if dssp_af2["ok"] is not None else "-",
            format_delta(dssp_af2["ok"], prediction["ok"]),
            "为 AF2 预测结构生成 DSSP 标签",
            dssp_af2_note,
        ),
    ]

    final_q = schemes["metrics"]["q5"]
    final_count = final_q.get("total_targets_evaluated") if final_q else None
    stages.append(
        make_row(
            "Phase 5 最终二级结构评估",
            "outputs/phase5/reports/q3|q5|q8/metrics.json",
            str(final_count) if final_count is not None else "-",
            format_delta(final_count, dssp_af2["ok"]),
            "truth 缺失残基 mask + pLDDT mask 后仍需至少保留 1 个有效残基",
            phase5_note,
        )
    )
    return stages, {
        "candidate_count": candidate_count,
        "nonredundant_count": nonredundant_count,
        "dssp_pdb_ok": dssp_pdb["ok"],
        "dssp_pdb_fail": dssp_pdb["non_ok"],
        "prediction_ok": prediction["ok"],
        "dssp_af2_ok": dssp_af2["ok"],
        "shared_targets": shared_targets,
        "zero_valid_ids": set(zero_valid_counts.keys()),
        "zero_stats": zero_stats,
        "schemes": schemes,
    }


def build_main_ready_stages(spec: WorkspaceSpec, config: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    outputs = spec.root / "outputs"
    report_dir = outputs / "phase5" / "reports"
    _, dedup_summary, eval_summary = config_summary(config)
    main_nonredundant = count_rows(REPO_ROOT / "outputs" / "phase1" / "nonredundant_targets.tsv")
    parent_dssp_pdb = status_counts(REPO_ROOT / "outputs" / "phase3" / "dssp_pdb_manifest.tsv")
    nonredundant_count = count_rows(outputs / "phase1" / "nonredundant_targets.tsv")
    prediction = status_counts(outputs / "phase2" / "prediction_manifest.tsv")
    dssp_af2 = status_counts(outputs / "phase3" / "dssp_af2_manifest.tsv")
    x_excluded = count_rows(report_dir / "x_sequence_recovery_analysis.tsv")
    schemes = q_scheme_summary(report_dir)
    shared_targets = shared_dssp_targets(spec.root)
    shared_counter = Counter(shared_targets)
    eval_counter = Counter(schemes["rows"]["q5"])
    zero_valid_counts = shared_counter - eval_counter
    threshold = float(config.get("evaluation", {}).get("plddt_threshold", 50.0))
    zero_stats = analyze_zero_valid_targets(spec.root, zero_valid_counts, threshold) if zero_valid_counts else None

    stages = [
        make_row(
            "主工作区去冗余全集",
            "outputs/phase1/nonredundant_targets.tsv",
            str(main_nonredundant) if main_nonredundant is not None else "-",
            "-",
            "RCSB 主数据集去冗余后的完整 target 列表",
            dedup_summary,
        ),
        make_row(
            "继承主工作区 PDB DSSP-ready 集",
            "../outputs/phase3/dssp_pdb_manifest.tsv",
            str(parent_dssp_pdb["ok"]) if parent_dssp_pdb["ok"] is not None else "-",
            format_delta(parent_dssp_pdb["ok"], main_nonredundant),
            "只有 truth DSSP 成功的 target 才会进入 ready_run",
            f"主工作区此处失败 {parent_dssp_pdb['non_ok'] if parent_dssp_pdb['non_ok'] is not None else '-'} 个。",
        ),
        make_row(
            "ready_run 本地标准-AA 列表",
            "ready_run/outputs/phase1/nonredundant_targets.tsv",
            str(nonredundant_count) if nonredundant_count is not None else "-",
            format_delta((parent_dssp_pdb["ok"] or 0) - (x_excluded or 0), parent_dssp_pdb["ok"]),
            "将含非标准 `X` 的 ready target 剔除后，得到 ready_run 自己的 phase1 列表",
            "这个 phase1 文件已经是标准-AA 子集，不再代表主工作区的 1079 去冗余全集。",
        ),
        make_row(
            "非标准 `X` 排除明细",
            "ready_run/outputs/phase5/reports/x_sequence_recovery_analysis.tsv",
            str(x_excluded) if x_excluded is not None else "-",
            "-",
            "审计被严格 benchmarking 排除的含 `X` target",
            "这里记录的是被排除的 target 数，不是新的保留集合。",
        ),
        make_row(
            "Phase 2 AF2 预测成功",
            "ready_run/outputs/phase2/prediction_manifest.tsv",
            str(prediction["ok"]) if prediction["ok"] is not None else "-",
            format_delta(prediction["ok"], (parent_dssp_pdb["ok"] or 0) - (x_excluded or 0) if parent_dssp_pdb["ok"] is not None and x_excluded is not None else None),
            "对标准 AA 子集发起 ColabFold/AF2",
            "prediction manifest 中记录了成功落盘的预测结构。",
        ),
        make_row(
            "Phase 3 AF2 DSSP 成功",
            "ready_run/outputs/phase3/dssp_af2_manifest.tsv",
            str(dssp_af2["ok"]) if dssp_af2["ok"] is not None else "-",
            format_delta(dssp_af2["ok"], prediction["ok"]),
            "仅保留成功生成 AF2 DSSP 的 target",
            "ready_run 中预测成功与 AF2 DSSP 成功数一致。",
        ),
        make_row(
            "Phase 5 二级结构最终评估",
            "ready_run/outputs/phase5/reports/q3|q5|q8/metrics.json",
            str(schemes["metrics"]["q5"].get("total_targets_evaluated")) if schemes["metrics"]["q5"] else "-",
            format_delta(
                schemes["metrics"]["q5"].get("total_targets_evaluated") if schemes["metrics"]["q5"] else None,
                len(shared_targets),
            ),
            "truth 缺失残基 mask + pLDDT mask 后仍需至少保留 1 个有效残基",
            eval_summary,
        ),
    ]
    return stages, {
        "main_nonredundant": main_nonredundant,
        "nonredundant_count": nonredundant_count,
        "inherited_ready_count": parent_dssp_pdb["ok"],
        "x_excluded": x_excluded,
        "prediction_ok": prediction["ok"],
        "dssp_af2_ok": dssp_af2["ok"],
        "shared_targets": shared_targets,
        "zero_valid_ids": set(zero_valid_counts.keys()),
        "zero_stats": zero_stats,
        "schemes": schemes,
    }


def build_generic_workspace_stages(spec: WorkspaceSpec, config: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    outputs = spec.root / "outputs"
    report_dir = outputs / "phase5" / "reports"
    query_summary, dedup_summary, eval_summary = config_summary(config)
    nonredundant_count = count_rows(outputs / "phase1" / "nonredundant_targets.tsv")
    nonstandard_count = nonstandard_sequence_count(outputs / "phase1" / "nonredundant_targets.tsv")
    pdb_manifest = status_counts(outputs / "phase2" / "pdb_manifest.tsv")
    prediction = status_counts(outputs / "phase2" / "prediction_manifest.tsv")
    dssp_pdb = status_counts(outputs / "phase3" / "dssp_pdb_manifest.tsv")
    dssp_af2 = status_counts(outputs / "phase3" / "dssp_af2_manifest.tsv")
    schemes = q_scheme_summary(report_dir)
    shared_targets = shared_dssp_targets(spec.root)
    shared_counter = Counter(shared_targets)
    eval_counter = Counter(schemes["rows"]["q5"])
    zero_valid_counts = shared_counter - eval_counter
    threshold = float(config.get("evaluation", {}).get("plddt_threshold", 50.0))
    zero_stats = analyze_zero_valid_targets(spec.root, zero_valid_counts, threshold) if zero_valid_counts and dssp_af2["ok"] else None
    raw_source_count = source_count(spec)

    if spec.kind == "casp":
        stage_one_rule = "官方 truth PDB 提取后，通过 prepare_casp_benchmark_from_pdbs.py 整理为 workspace"
        stage_one_note = (
            "脚本要求每个 truth PDB 恰好只有 1 条蛋白链；若遇到多链或解析失败会在 phase1 被跳过。"
        )
    elif spec.kind == "netsurfp":
        stage_one_rule = "从 NetSurfP `.npz` 解码序列与 Q8 truth，并仅保留标准 20-AA 序列"
        excluded = raw_source_count - nonredundant_count if raw_source_count is not None and nonredundant_count is not None else None
        excluded_text = f"原始样本 {raw_source_count} 个，phase1 保留 {nonredundant_count} 个，前置排除 {excluded} 个。" if excluded is not None else "原始样本计数不可得。"
        stage_one_note = (
            "prepare_netsurfp_benchmark.py 会直接把 benchmark truth 写成 phase3/dssp_pdb 表；"
            + excluded_text
        )
    elif spec.kind == "netsurfp_unique":
        stage_one_rule = "使用已经 unique 化后的 curated target 列表作为 phase1 起点"
        stage_one_note = (
            "repo 中没有额外保存 unique 版的上游原始输入清单，因此这里从 workspace 已落盘的 phase1 列表开始记账。"
        )
    else:
        stage_one_rule = "使用 workspace 自带 target 列表作为 phase1 起点"
        stage_one_note = "该 workspace 没有单独的 candidate 检索阶段。"

    truth_phase2_note = (
        "真实 structure 文件会用于后续 contact 与结构对齐步骤。"
        if spec.kind == "casp"
        else "真实 structure 文件会用于后续 contact 与结构对齐；但二级结构 truth 仍来自 benchmark 自带标签。"
    )

    stages = []
    if raw_source_count is not None:
        stages.append(
            make_row(
                "上游原始输入",
                spec.source_evidence or "-",
                str(raw_source_count),
                "-",
                "workspace 外部原始 benchmark 样本数",
                spec.source_summary,
            )
        )

    stages.append(
        make_row(
            "Phase 1 workspace target 列表",
            f"{relpath(outputs / 'phase1' / 'nonredundant_targets.tsv')}",
            str(nonredundant_count) if nonredundant_count is not None else "-",
            format_delta(nonredundant_count, raw_source_count),
            stage_one_rule,
            stage_one_note,
        )
    )
    stages.append(
        make_row(
            "Phase 2 truth 结构就绪",
            f"{relpath(outputs / 'phase2' / 'pdb_manifest.tsv')}",
            str(pdb_manifest["total"]) if pdb_manifest["total"] is not None else "-",
            format_delta(pdb_manifest["total"], nonredundant_count),
            "下载或整理用于后续 contact/对齐的真实结构文件",
            truth_phase2_note,
        )
    )
    stages.append(
        make_row(
            "Phase 3 truth DSSP/benchmark truth",
            f"{relpath(outputs / 'phase3' / 'dssp_pdb_manifest.tsv')}",
            str(dssp_pdb["ok"]) if dssp_pdb["ok"] is not None else "-",
            format_delta(dssp_pdb["ok"], pdb_manifest["total"]),
            "truth 侧标签可用于与 AF2 预测逐残基对齐",
            f"失败 {dssp_pdb['non_ok'] if dssp_pdb['non_ok'] is not None else '-'} 个。",
        )
    )
    stages.append(
        make_row(
            "Phase 2 AF2 预测成功",
            f"{relpath(outputs / 'phase2' / 'prediction_manifest.tsv')}",
            str(prediction["ok"]) if prediction["ok"] is not None else "-",
            format_delta(prediction["ok"], dssp_pdb["ok"]),
            "对 phase1 target 运行 ColabFold/AF2",
            f"失败 {prediction['non_ok'] if prediction['non_ok'] is not None else '-'} 个。",
        )
    )
    stages.append(
        make_row(
            "Phase 3 AF2 DSSP 成功",
            f"{relpath(outputs / 'phase3' / 'dssp_af2_manifest.tsv')}",
            str(dssp_af2["ok"]) if dssp_af2["ok"] is not None else "-",
            format_delta(dssp_af2["ok"], prediction["ok"]),
            "预测结构成功落盘后，再统一生成 AF2 DSSP",
            f"失败 {dssp_af2['non_ok'] if dssp_af2['non_ok'] is not None else '-'} 个。",
        )
    )
    stages.append(
        make_row(
            "Phase 5 二级结构最终评估",
            f"{relpath(report_dir / 'q3')} / {relpath(report_dir / 'q5')} / {relpath(report_dir / 'q8')}",
            str(schemes["metrics"]["q5"].get("total_targets_evaluated")) if schemes["metrics"]["q5"] else "-",
            format_delta(
                schemes["metrics"]["q5"].get("total_targets_evaluated") if schemes["metrics"]["q5"] else None,
                len(shared_targets) if shared_targets else dssp_af2["ok"],
            ),
            "truth 缺失残基 mask + pLDDT mask 后仍需至少保留 1 个有效残基",
            eval_summary,
        )
    )
    return stages, {
        "raw_source_count": raw_source_count,
        "nonredundant_count": nonredundant_count,
        "nonstandard_count": nonstandard_count,
        "pdb_total": pdb_manifest["total"],
        "dssp_pdb_ok": dssp_pdb["ok"],
        "prediction_ok": prediction["ok"],
        "dssp_af2_ok": dssp_af2["ok"],
        "shared_targets": shared_targets,
        "zero_valid_ids": set(zero_valid_counts.keys()),
        "zero_stats": zero_stats,
        "schemes": schemes,
    }


def contact_metrics(report_dir: Path) -> dict[str, Any] | None:
    contact_path = report_dir / "contact" / "metrics.json"
    if contact_path.exists():
        return load_json(contact_path)
    root_metrics = load_json(report_dir / "metrics.json")
    if root_metrics and "contact" in root_metrics:
        return root_metrics["contact"]
    return None


def scheme_lines(schemes: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    metrics = schemes["metrics"]
    available = [scheme for scheme in SCHEMES if metrics.get(scheme)]
    if not available:
        lines.append("- 当前结果目录里没有可用的 Q3/Q5/Q8 评估结果。")
        return lines

    if len(available) > 1:
        lines.append(
            f"- Q3/Q5/Q8 是否使用同一批 target：{'是' if schemes['same_ids'] else '否'}。"
        )
        if not schemes["same_row_order"]:
            lines.append("- Q3/Q5/Q8 的 row 级顺序不完全一致，但按 target 多重集合计数是一致的。")
    for scheme in available:
        block = metrics[scheme]
        if block is None:
            continue
        exact_key = f"exact_{scheme}_accuracy"
        fuzzy_key = f"fuzzy_boundary_{scheme}_accuracy"
        sov_key = f"global_sov_{scheme}"
        lines.append(
            "- "
            f"{scheme.upper()}: "
            f"targets={block.get('total_targets_evaluated', '-')}, "
            f"valid_residues={block.get('total_valid_residues', '-')}, "
            f"exact={metric_value(block, exact_key)}, "
            f"fuzzy={metric_value(block, fuzzy_key)}, "
            f"SOV={metric_value(block, sov_key)}."
        )
    return lines


def zero_valid_lines(zero_stats: dict[str, Any] | None, shared_count: int | None, eval_count: int | None) -> list[str]:
    if zero_stats is None or shared_count is None or eval_count is None:
        return ["- 没有足够的 AF2/PDB 双侧 DSSP 数据来分解 zero-valid 原因。"]
    lines = [
        f"- 进入双侧 DSSP 对齐的 target 数：{shared_count}。",
        f"- 真正进入最终二级结构评估的 target 数：{eval_count}。",
        f"- 因 `valid_residues == 0` 被跳过的 target 数：{zero_stats['count']}。",
        f"- 这些 zero-valid target 中，存在任意低 pLDDT 残基的有 {zero_stats['with_any_low_plddt']} 个。",
        f"- 这些 zero-valid target 中，存在 truth 缺失残基的有 {zero_stats['with_any_missing_truth']} 个。",
        f"- 全序列都被 `pLDDT < 50` 掩掉的有 {zero_stats['all_residues_low_plddt']} 个。",
        f"- 仅由低 pLDDT 导致 zero-valid 的有 {zero_stats['low_only']} 个。",
        f"- 仅由 truth 缺失导致 zero-valid 的有 {zero_stats['missing_only']} 个。",
        f"- 同时受低 pLDDT 与 truth 缺失影响的有 {zero_stats['both_low_and_missing']} 个。",
    ]
    if zero_stats["examples"]:
        examples = ", ".join(
            f"{item['target_id']} x{item['occurrences']} (len={item['aligned_length']}, miss={item['masked_missing_truth']}, low={item['masked_low_plddt']})"
            for item in zero_stats["examples"]
        )
        lines.append(f"- zero-valid 示例前 10 个：{examples}。")
    return lines


def contact_lines(metrics: dict[str, Any] | None) -> list[str]:
    if metrics is None:
        return ["- 当前结果目录中没有单独的 contact 评估输出。"]
    return [
        "- "
        f"contact 评估 target 数={metrics.get('total_targets_evaluated', '-')}, "
        f"valid_residues={metrics.get('total_contact_valid_residues', '-')}, "
        f"true_recall={metric_value(metrics, 'true_contact_recall')}, "
        f"pred_precision={metric_value(metrics, 'predicted_contact_precision')}, "
        f"Top-L/10={metric_value(metrics, 'top_l10_precision')}, "
        f"Top-L/5={metric_value(metrics, 'top_l5_precision')}, "
        f"Top-L/2={metric_value(metrics, 'top_l2_precision')}, "
        f"Top-L={metric_value(metrics, 'top_l_precision')}."
    ]


def render_document(spec: WorkspaceSpec) -> str:
    outputs = spec.root / "outputs"
    report_dir = outputs / "phase5" / "reports"
    config = load_toml(spec.root / "config.toml")
    query_summary, dedup_summary, eval_summary = config_summary(config)

    if spec.kind == "main_current":
        stages, context = build_main_current_stages(spec, config)
    elif spec.kind == "main_ready":
        stages, context = build_main_ready_stages(spec, config)
    else:
        stages, context = build_generic_workspace_stages(spec, config)

    schemes = context["schemes"]
    q5_metrics = schemes["metrics"].get("q5")
    q5_eval_count = q5_metrics.get("total_targets_evaluated") if q5_metrics else None
    shared_count = len(context.get("shared_targets", [])) if context.get("shared_targets") is not None else None
    contact = contact_metrics(report_dir)

    lines: list[str] = []
    lines.append(f"# {spec.title} 筛选流程详细说明")
    lines.append("")
    lines.append("## 工作区定位")
    lines.append("")
    lines.append(f"- Workspace: `{relpath(spec.root)}`")
    lines.append(f"- 结果目录: `{relpath(report_dir)}`")
    lines.append(f"- 来源概述: {spec.source_summary}")
    if spec.source_evidence:
        lines.append(f"- 来源证据: `{spec.source_evidence}`")
    lines.append(f"- 配置文件: `{relpath(spec.root / 'config.toml')}`")
    lines.append(f"- 查询/数据集参数: {query_summary}")
    lines.append(f"- 去冗余参数: {dedup_summary}")
    lines.append(f"- 最终评估参数: {eval_summary}")
    for note in spec.extra_notes:
        lines.append(f"- 额外说明: {note}")
    lines.append("")
    lines.append("## 逐阶段筛选台账")
    lines.append("")
    lines.append("| 阶段 | 证据文件 | 保留目标数 | 相对上一步变化 | 筛选/构建规则 | 备注 |")
    lines.append("|---|---|---:|---:|---|---|")
    lines.extend(stages)
    lines.append("")
    lines.append("## 最终进入分析的目标与残基")
    lines.append("")
    lines.extend(scheme_lines(schemes))
    if context.get("x_excluded") is not None:
        lines.append(f"- ready_run 额外排除了 {context['x_excluded']} 个含非标准 `X` 的 target。")
    nonstandard_count = context.get("nonstandard_count")
    if nonstandard_count:
        lines.append(f"- 当前 phase1 目标列表中仍含非标准字符序列的 target 数：{nonstandard_count}。")
    lines.append("")
    lines.append("## Zero-valid 原因拆解")
    lines.append("")
    lines.extend(zero_valid_lines(context.get("zero_stats"), shared_count, q5_eval_count))
    lines.append("")
    lines.append("## Contact 评估补充")
    lines.append("")
    lines.extend(contact_lines(contact))
    lines.append("")
    lines.append("## 读这份文档时需要注意的口径")
    lines.append("")
    lines.append(
        "- `保留目标数` 统计的是 target 条目数，而不是残基数；真正参与准确率计算的残基数请看上面的 `valid_residues`。"
    )
    lines.append(
        "- `Phase 5 二级结构最终评估` 的 target 数小于 `AF2 DSSP` 数时，最常见原因是某些 target 在 truth 缺失残基 mask 与 `pLDDT < 50` mask 之后已经没有任何有效残基。"
    )
    if spec.kind in {"netsurfp", "netsurfp_unique"}:
        lines.append(
            "- 对于 CB513/TS115，`phase3/dssp_pdb` 中的 truth 标签来自 benchmark 自带的 Q8 注释，不是重新对下载的真实结构运行 DSSP 得到的。"
        )
    if spec.kind == "main_current" and (
        context.get("prediction_ok") is None
        or context.get("dssp_af2_ok") is None
        or (
            context.get("schemes", {})
            .get("metrics", {})
            .get("q5", {})
            .get("total_targets_evaluated")
            in {None, 0}
        )
    ):
        lines.append(
            "- 当前主工作区还没有完成 AF2 全量主跑，所以这里的说明文档会明确指出哪个阶段尚未完成；完整的已跑通子集结果见 `ready_run/outputs/phase5/reports/`。"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    written: list[Path] = []
    for spec in WORKSPACES:
        report_dir = spec.root / "outputs" / "phase5" / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        output_path = report_dir / "target_filtering_details.md"
        output_path.write_text(render_document(spec), encoding="utf-8")
        written.append(output_path)

    print("Wrote filtering docs:")
    for path in written:
        print(f"- {relpath(path)}")


if __name__ == "__main__":
    main()
