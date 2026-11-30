from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


WORKSPACE_ORDER = (
    "casp13_run",
    "casp13_full_run",
    "casp14_run",
    "casp14_full_run",
    "casp15_run",
    "casp16_run",
    "caths35_run",
    "cb513_run",
    "cb513_unique_run",
    "pdb_timesplit_nr25_run",
    "ts115_run",
)

CASP_PAIRS = (
    ("CASP13", "casp13_run", "casp13_full_run"),
    ("CASP14", "casp14_run", "casp14_full_run"),
    ("CASP15", "casp15_run", "casp15_run"),
)
CONTACT_RANGES = ("all", "short", "medium", "long")


def _count_tsv_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader, None)
        return sum(1 for _ in reader)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_number(value: Any) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return value
    return value


def _format_int(value: int | None) -> str:
    return "-" if value is None else str(value)


def _format_float(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _has_truth_coordinates(workspace: Path) -> bool:
    pdb_structures = workspace / "outputs" / "phase2" / "pdb_structures"
    return pdb_structures.exists() and any(path.is_file() for path in pdb_structures.iterdir())


def _workspace_note(metrics: dict[str, Any] | None, has_truth_coordinates: bool) -> str:
    if metrics is None:
        return "missing contact metrics"
    evaluated_targets = int(metrics.get("total_targets_evaluated", 0) or 0)
    if evaluated_targets > 0:
        return ""
    if has_truth_coordinates:
        return "0 contact-evaluable targets after masking"
    return "missing truth coordinate files for contact evaluation"


def _contact_metrics_unavailable(entry: dict[str, Any]) -> bool:
    return entry.get("note") == "missing truth coordinate files for contact evaluation"


def _build_workspace_summary(workspace: Path) -> dict[str, Any]:
    metrics = _load_json(workspace / "outputs" / "phase5" / "reports" / "contact" / "metrics.json")
    prepared_targets = _count_tsv_rows(workspace / "outputs" / "phase1" / "nonredundant_targets.tsv")
    has_truth_coordinates = _has_truth_coordinates(workspace)

    summary = {
        "workspace": workspace.name,
        "prepared_targets": prepared_targets,
        "has_truth_coordinates": has_truth_coordinates,
        "note": _workspace_note(metrics, has_truth_coordinates),
    }
    if metrics is None:
        summary["contact_metrics"] = None
        return summary

    summary["contact_metrics"] = {
        "distance_cutoff_angstrom": _clean_number(metrics.get("distance_cutoff_angstrom")),
        "min_sequence_separation": _clean_number(metrics.get("min_sequence_separation")),
        "total_targets_evaluated": _clean_number(metrics.get("total_targets_evaluated")),
        "total_contact_valid_residues": _clean_number(metrics.get("total_contact_valid_residues")),
        "total_candidate_pairs": _clean_number(metrics.get("total_candidate_pairs")),
        "total_true_contacts": _clean_number(metrics.get("total_true_contacts")),
        "total_predicted_contacts": _clean_number(metrics.get("total_predicted_contacts")),
        "total_shared_contacts": _clean_number(metrics.get("total_shared_contacts")),
        "actual_accuracy": _clean_number(metrics.get("actual_accuracy")),
        "true_contact_recall": _clean_number(metrics.get("true_contact_recall")),
        "predicted_contact_precision": _clean_number(metrics.get("predicted_contact_precision")),
        "top_l10_precision": _clean_number(metrics.get("top_l10_precision")),
        "top_l5_precision": _clean_number(metrics.get("top_l5_precision")),
        "top_l2_precision": _clean_number(metrics.get("top_l2_precision")),
        "top_l_precision": _clean_number(metrics.get("top_l_precision")),
        "top_l10_evaluated": _clean_number(metrics.get("top_l10_evaluated")),
        "top_l5_evaluated": _clean_number(metrics.get("top_l5_evaluated")),
        "top_l2_evaluated": _clean_number(metrics.get("top_l2_evaluated")),
        "top_l_evaluated": _clean_number(metrics.get("top_l_evaluated")),
        "range_metrics": {
            range_name: {
                key: _clean_number(value)
                for key, value in (metrics.get("range_metrics", {}).get(range_name, {}) or {}).items()
            }
            for range_name in CONTACT_RANGES
        },
    }
    return summary


def _summary_by_name(workspaces: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {entry["workspace"]: entry for entry in workspaces}


def _build_casp_pair_summaries(workspaces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = _summary_by_name(workspaces)
    rows: list[dict[str, Any]] = []
    for label, baseline_name, fuller_name in CASP_PAIRS:
        baseline = summaries[baseline_name]
        fuller = summaries[fuller_name]
        baseline_metrics = baseline.get("contact_metrics") or {}
        fuller_metrics = fuller.get("contact_metrics") or {}
        rows.append(
            {
                "label": label,
                "baseline_workspace": baseline_name,
                "fuller_workspace": fuller_name,
                "baseline_true_contact_recall": baseline_metrics.get("true_contact_recall"),
                "fuller_true_contact_recall": fuller_metrics.get("true_contact_recall"),
                "baseline_predicted_contact_precision": baseline_metrics.get("predicted_contact_precision"),
                "fuller_predicted_contact_precision": fuller_metrics.get("predicted_contact_precision"),
                "baseline_top_l10_precision": baseline_metrics.get("top_l10_precision"),
                "fuller_top_l10_precision": fuller_metrics.get("top_l10_precision"),
                "baseline_top_l5_precision": baseline_metrics.get("top_l5_precision"),
                "fuller_top_l5_precision": fuller_metrics.get("top_l5_precision"),
                "baseline_top_l2_precision": baseline_metrics.get("top_l2_precision"),
                "fuller_top_l2_precision": fuller_metrics.get("top_l2_precision"),
                "baseline_top_l_precision": baseline_metrics.get("top_l_precision"),
                "fuller_top_l_precision": fuller_metrics.get("top_l_precision"),
            }
        )
    return rows


def _render_markdown(workspaces: list[dict[str, Any]], casp_pairs: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# Benchmark Contact Comparison")
    lines.append("")
    lines.append(
        "指标定义：`true_contact_recall = shared_contact_count / true_contact_count`；"
        "`predicted_contact_precision = shared_contact_count / predicted_contact_count`。"
    )
    lines.append("`Actual Accuracy` 为 contact/non-contact 二分类的 `(TP + TN) / candidate_pair_count`。")
    lines.append(
        "`Top-L/10`、`Top-L/5`、`Top-L/2`、`Top-L` precision 均按预测结构中的残基对距离从近到远排序后统计。"
    )
    lines.append("")
    lines.append("## All Benchmarks")
    lines.append("")
    lines.append(
        "| Workspace | Prepared Targets | Contact Eval Targets | Actual Accuracy | True Contact Recall | Predicted Contact Precision | Top-L/10 | Top-L/5 | Top-L/2 | Top-L |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in workspaces:
        metrics = entry.get("contact_metrics") or {}
        unavailable = _contact_metrics_unavailable(entry)
        lines.append(
            "| "
            f"`{entry['workspace']}` | "
            f"{_format_int(entry.get('prepared_targets'))} | "
            f"{'-' if unavailable else _format_int(metrics.get('total_targets_evaluated'))} | "
            f"{'-' if unavailable else _format_float(metrics.get('actual_accuracy'))} | "
            f"{'-' if unavailable else _format_float(metrics.get('true_contact_recall'))} | "
            f"{'-' if unavailable else _format_float(metrics.get('predicted_contact_precision'))} | "
            f"{'-' if unavailable else _format_float(metrics.get('top_l10_precision'))} | "
            f"{'-' if unavailable else _format_float(metrics.get('top_l5_precision'))} | "
            f"{'-' if unavailable else _format_float(metrics.get('top_l2_precision'))} | "
            f"{'-' if unavailable else _format_float(metrics.get('top_l_precision'))} |"
        )
    lines.append("")
    lines.append("## Contact Range Metrics")
    lines.append("")
    lines.append(
        "| Workspace | Range | Eval Targets | Candidate Pairs | Actual Accuracy | Recall | Precision | Top-L | Top-L/2 | Top-L/5 | Top-L/10 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in workspaces:
        unavailable = _contact_metrics_unavailable(entry)
        ranges = (entry.get("contact_metrics") or {}).get("range_metrics", {})
        for range_name in CONTACT_RANGES:
            metrics = ranges.get(range_name, {})
            lines.append(
                "| "
                f"`{entry['workspace']}` | "
                f"{range_name} | "
                f"{'-' if unavailable else _format_int(metrics.get('total_targets_evaluated'))} | "
                f"{'-' if unavailable else _format_int(metrics.get('total_candidate_pairs'))} | "
                f"{'-' if unavailable else _format_float(metrics.get('actual_accuracy'))} | "
                f"{'-' if unavailable else _format_float(metrics.get('true_contact_recall'))} | "
                f"{'-' if unavailable else _format_float(metrics.get('predicted_contact_precision'))} | "
                f"{'-' if unavailable else _format_float(metrics.get('top_l_precision'))} | "
                f"{'-' if unavailable else _format_float(metrics.get('top_l2_precision'))} | "
                f"{'-' if unavailable else _format_float(metrics.get('top_l5_precision'))} | "
                f"{'-' if unavailable else _format_float(metrics.get('top_l10_precision'))} |"
            )
    lines.append("")
    lines.append("## Contact Counts")
    lines.append("")
    lines.append(
        "| Workspace | Valid Residues | Candidate Pairs | True Contacts | Predicted Contacts | Shared Contacts |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for entry in workspaces:
        metrics = entry.get("contact_metrics") or {}
        unavailable = _contact_metrics_unavailable(entry)
        lines.append(
            "| "
            f"`{entry['workspace']}` | "
            f"{'-' if unavailable else _format_int(metrics.get('total_contact_valid_residues'))} | "
            f"{'-' if unavailable else _format_int(metrics.get('total_candidate_pairs'))} | "
            f"{'-' if unavailable else _format_int(metrics.get('total_true_contacts'))} | "
            f"{'-' if unavailable else _format_int(metrics.get('total_predicted_contacts'))} | "
            f"{'-' if unavailable else _format_int(metrics.get('total_shared_contacts'))} |"
        )
    lines.append("")
    lines.append("## CASP Baseline vs Fuller")
    lines.append("")
    lines.append(
        "| CASP | Baseline Workspace | Fuller Workspace | Baseline Recall | Fuller Recall | Baseline Precision | Fuller Precision |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for entry in casp_pairs:
        lines.append(
            "| "
            f"{entry['label']} | "
            f"`{entry['baseline_workspace']}` | "
            f"`{entry['fuller_workspace']}` | "
            f"{_format_float(entry.get('baseline_true_contact_recall'))} | "
            f"{_format_float(entry.get('fuller_true_contact_recall'))} | "
            f"{_format_float(entry.get('baseline_predicted_contact_precision'))} | "
            f"{_format_float(entry.get('fuller_predicted_contact_precision'))} |"
        )
    lines.append("")
    lines.append("## CASP Top-L Precision")
    lines.append("")
    lines.append(
        "| CASP | Baseline L/10 | Fuller L/10 | Baseline L/5 | Fuller L/5 | Baseline L/2 | Fuller L/2 | Baseline L | Fuller L |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in casp_pairs:
        lines.append(
            "| "
            f"{entry['label']} | "
            f"{_format_float(entry.get('baseline_top_l10_precision'))} | "
            f"{_format_float(entry.get('fuller_top_l10_precision'))} | "
            f"{_format_float(entry.get('baseline_top_l5_precision'))} | "
            f"{_format_float(entry.get('fuller_top_l5_precision'))} | "
            f"{_format_float(entry.get('baseline_top_l2_precision'))} | "
            f"{_format_float(entry.get('fuller_top_l2_precision'))} | "
            f"{_format_float(entry.get('baseline_top_l_precision'))} | "
            f"{_format_float(entry.get('fuller_top_l_precision'))} |"
        )
    unavailable = [entry for entry in workspaces if entry.get("note")]
    if unavailable:
        lines.append("")
        lines.append("## Availability Notes")
        lines.append("")
        for entry in unavailable:
            lines.append(f"- `{entry['workspace']}`: {entry['note']}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--benchmarks-root", default="benchmarks")
    parser.add_argument(
        "--md-out",
        default="outputs/reports/contact_benchmark_summary.md",
    )
    parser.add_argument(
        "--json-out",
        default="outputs/reports/contact_benchmark_summary.json",
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    benchmarks_root = root / args.benchmarks_root

    workspaces = [
        _build_workspace_summary(benchmarks_root / workspace_name)
        for workspace_name in WORKSPACE_ORDER
        if (benchmarks_root / workspace_name).exists()
    ]
    casp_pairs = _build_casp_pair_summaries(workspaces)

    payload = {
        "metric_definitions": {
            "actual_accuracy": "(shared_contact_count + true_negative_count) / candidate_pair_count",
            "true_contact_recall": "shared_contact_count / true_contact_count",
            "predicted_contact_precision": "shared_contact_count / predicted_contact_count",
            "top_k_precision_rank_basis": "predicted_residue_pair_distance_ascending",
            "contact_ranges": {
                "all": "sequence_separation >= configured min_sequence_separation",
                "short": "6 <= sequence_separation < 12",
                "medium": "12 <= sequence_separation < 24",
                "long": "sequence_separation >= 24",
            },
        },
        "workspaces": workspaces,
        "casp_pairs": casp_pairs,
    }

    md_path = root / args.md_out
    json_path = root / args.json_out
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_render_markdown(workspaces, casp_pairs), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
