from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


WORKSPACES = (
    ("main_run", "."),
    ("ready_run", "ready_run"),
    ("casp13_run", "benchmarks/casp13_run"),
    ("casp13_full_run", "benchmarks/casp13_full_run"),
    ("casp14_run", "benchmarks/casp14_run"),
    ("casp14_full_run", "benchmarks/casp14_full_run"),
    ("casp15_run", "benchmarks/casp15_run"),
    ("casp16_run", "benchmarks/casp16_run"),
    ("caths35_run", "benchmarks/caths35_run"),
    ("cb513_run", "benchmarks/cb513_run"),
    ("cb513_unique_run", "benchmarks/cb513_unique_run"),
    ("pdb_timesplit_nr25_run", "benchmarks/pdb_timesplit_nr25_run"),
    ("ts115_run", "benchmarks/ts115_run"),
)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _count_tsv_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader, None)
        return sum(1 for _ in reader)


def _fmt_int(value: Any) -> str:
    return "-" if value is None else str(value)


def _fmt_float(value: Any) -> str:
    return "-" if value is None else f"{float(value):.4f}"


def _fmt_delta(value: Any) -> str:
    return "-" if value is None else f"{float(value):+.4f}"


def _scheme_metrics(metrics: dict[str, Any] | None, scheme: str) -> dict[str, Any] | None:
    if not metrics or scheme not in metrics:
        return None
    block = metrics[scheme]
    return {
        "eval_targets": block.get("total_targets_evaluated"),
        "valid_residues": block.get("total_valid_residues"),
        "exact": block.get(f"exact_{scheme}_accuracy"),
        "fuzzy": block.get(f"fuzzy_boundary_{scheme}_accuracy"),
        "sov": block.get(f"global_sov_{scheme}"),
        "mcc": block.get("mcc_weighted_by_support"),
        "qinf": block.get("information_index"),
        "qseg": block.get(f"global_qseg_{scheme}"),
    }


def _contact_metrics(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    if not metrics:
        return None
    return {
        "eval_targets": metrics.get("total_targets_evaluated"),
        "actual_accuracy": metrics.get("actual_accuracy"),
        "recall": metrics.get("true_contact_recall"),
        "precision": metrics.get("predicted_contact_precision"),
        "mcc": metrics.get("contact_mcc_all"),
        "qinf": metrics.get("contact_qinf_all"),
        "top_l10": metrics.get("top_l10_precision"),
        "top_l10_mcc": metrics.get("top_l10_mcc"),
        "top_l10_qinf": metrics.get("top_l10_qinf"),
        "top_l5": metrics.get("top_l5_precision"),
        "top_l2": metrics.get("top_l2_precision"),
        "top_l": metrics.get("top_l_precision"),
    }


def _delta(new: Any, old: Any) -> float | None:
    if new is None or old is None:
        return None
    return float(new) - float(old)


def _workspace_summary(project_root: Path, msa_root: Path, label: str, source_rel: str) -> dict[str, Any]:
    source = project_root if source_rel == "." else project_root / source_rel
    msa = msa_root / label
    source_metrics = _load_json(source / "outputs" / "phase5" / "reports" / "metrics.json")
    msa_metrics = _load_json(msa / "outputs" / "phase5" / "reports" / "metrics.json")
    source_contact = _load_json(source / "outputs" / "phase5" / "reports" / "contact" / "metrics.json")
    msa_contact = _load_json(msa / "outputs" / "phase5" / "reports" / "contact" / "metrics.json")

    return {
        "workspace": label,
        "source_workspace": str(source),
        "msa_workspace": str(msa),
        "prepared_targets": _count_tsv_rows(source / "outputs" / "phase1" / "nonredundant_targets.tsv"),
        "single_sequence": {
            "secondary": {scheme: _scheme_metrics(source_metrics, scheme) for scheme in ("q3", "q5", "q8")},
            "contact": _contact_metrics(source_contact),
        },
        "msa": {
            "secondary": {scheme: _scheme_metrics(msa_metrics, scheme) for scheme in ("q3", "q5", "q8")},
            "contact": _contact_metrics(msa_contact),
        },
    }


def _render_secondary(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Secondary Structure",
        "",
        "| Workspace | Scheme | Prepared | SS Eval | MSA Eval | SS Exact | MSA Exact | Delta | SS Fuzzy | MSA Fuzzy | SS SOV | MSA SOV | SS MCC | MSA MCC | SS Qinf | MSA Qinf | SS Qseg | MSA Qseg |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        for scheme in ("q3", "q5", "q8"):
            ss = row["single_sequence"]["secondary"].get(scheme) or {}
            msa = row["msa"]["secondary"].get(scheme) or {}
            lines.append(
                "| "
                f"`{row['workspace']}` | {scheme.upper()} | "
                f"{_fmt_int(row['prepared_targets'])} | "
                f"{_fmt_int(ss.get('eval_targets'))} | "
                f"{_fmt_int(msa.get('eval_targets'))} | "
                f"{_fmt_float(ss.get('exact'))} | "
                f"{_fmt_float(msa.get('exact'))} | "
                f"{_fmt_delta(_delta(msa.get('exact'), ss.get('exact')))} | "
                f"{_fmt_float(ss.get('fuzzy'))} | "
                f"{_fmt_float(msa.get('fuzzy'))} | "
                f"{_fmt_float(ss.get('sov'))} | "
                f"{_fmt_float(msa.get('sov'))} | "
                f"{_fmt_float(ss.get('mcc'))} | "
                f"{_fmt_float(msa.get('mcc'))} | "
                f"{_fmt_float(ss.get('qinf'))} | "
                f"{_fmt_float(msa.get('qinf'))} | "
                f"{_fmt_float(ss.get('qseg'))} | "
                f"{_fmt_float(msa.get('qseg'))} |"
            )
    return lines


def _render_contact(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Contact Metrics",
        "",
        "| Workspace | Prepared | SS Eval | MSA Eval | SS Recall | MSA Recall | Delta | SS Precision | MSA Precision | Delta | SS MCC | MSA MCC | SS Qinf | MSA Qinf | SS Top-L/10 | MSA Top-L/10 | SS Top-L/10 MCC | MSA Top-L/10 MCC | SS Top-L/10 Qinf | MSA Top-L/10 Qinf |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        ss = row["single_sequence"]["contact"] or {}
        msa = row["msa"]["contact"] or {}
        lines.append(
            "| "
            f"`{row['workspace']}` | "
            f"{_fmt_int(row['prepared_targets'])} | "
            f"{_fmt_int(ss.get('eval_targets'))} | "
            f"{_fmt_int(msa.get('eval_targets'))} | "
            f"{_fmt_float(ss.get('recall'))} | "
            f"{_fmt_float(msa.get('recall'))} | "
            f"{_fmt_delta(_delta(msa.get('recall'), ss.get('recall')))} | "
            f"{_fmt_float(ss.get('precision'))} | "
            f"{_fmt_float(msa.get('precision'))} | "
            f"{_fmt_delta(_delta(msa.get('precision'), ss.get('precision')))} | "
            f"{_fmt_float(ss.get('mcc'))} | "
            f"{_fmt_float(msa.get('mcc'))} | "
            f"{_fmt_float(ss.get('qinf'))} | "
            f"{_fmt_float(msa.get('qinf'))} | "
            f"{_fmt_float(ss.get('top_l10'))} | "
            f"{_fmt_float(msa.get('top_l10'))} | "
            f"{_fmt_float(ss.get('top_l10_mcc'))} | "
            f"{_fmt_float(msa.get('top_l10_mcc'))} | "
            f"{_fmt_float(ss.get('top_l10_qinf'))} | "
            f"{_fmt_float(msa.get('top_l10_qinf'))} |"
        )
    return lines


def _render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# MSA vs Single-Sequence ColabFold Summary",
        "",
        "MSA workspaces are compared against the current single-sequence workspaces in place.",
        "Missing MSA values mean that the corresponding MSA workspace has not finished yet.",
        "",
    ]
    lines.extend(_render_secondary(rows))
    lines.append("")
    lines.extend(_render_contact(rows))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="./research")
    parser.add_argument("--msa-root", default="./research/msa_runs")
    parser.add_argument("--md-out", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    msa_root = Path(args.msa_root).resolve()
    md_out = Path(args.md_out).resolve() if args.md_out else msa_root / "reports" / "msa_vs_single_sequence_summary.md"
    json_out = Path(args.json_out).resolve() if args.json_out else msa_root / "reports" / "msa_vs_single_sequence_summary.json"

    rows = [_workspace_summary(project_root, msa_root, label, source_rel) for label, source_rel in WORKSPACES]

    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(_render_markdown(rows), encoding="utf-8")
    json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {md_out}")
    print(f"Wrote {json_out}")


if __name__ == "__main__":
    main()
