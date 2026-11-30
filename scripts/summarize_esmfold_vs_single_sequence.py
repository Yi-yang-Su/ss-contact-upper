from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_WORKSPACES = (
    ("main_run", "."),
    ("ready_run", "ready_run"),
)
REQUIRED_SOURCE_FILES = (
    Path("outputs/phase1/nonredundant_targets.tsv"),
    Path("outputs/phase1/nonredundant_targets.fasta"),
    Path("outputs/phase3/dssp_pdb_manifest.tsv"),
)
STATUS_FILES = (
    Path("outputs/phase2/prediction_manifest.tsv"),
    Path("outputs/phase3/dssp_af2_manifest.tsv"),
    Path("outputs/phase5/reports/metrics.json"),
    Path("outputs/phase5/reports/contact/metrics.json"),
)
SCHEMES = ("q3", "q5", "q8")
CONTACT_FIELDS = (
    ("actual_accuracy", "Actual Acc."),
    ("recall", "Recall"),
    ("precision", "Precision"),
    ("top_l10", "Top-L/10"),
    ("top_l5", "Top-L/5"),
    ("top_l2", "Top-L/2"),
    ("top_l", "Top-L"),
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


def _manifest_counts(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "rows": None, "ok": None}
    rows = 0
    ok = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            rows += 1
            if str(row.get("status", "")).lower() == "ok":
                ok += 1
    return {"exists": True, "rows": rows, "ok": ok}


def _fmt_int(value: Any) -> str:
    return "-" if value is None else str(value)


def _fmt_float(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "-"


def _fmt_delta(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):+.4f}"
    except (TypeError, ValueError):
        return "-"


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
    try:
        return float(new) - float(old)
    except (TypeError, ValueError):
        return None


def _is_source_workspace(path: Path) -> bool:
    return all((path / required).exists() for required in REQUIRED_SOURCE_FILES)


def _discover_workspaces(project_root: Path, include_fixcheck: bool) -> list[tuple[str, str]]:
    discovered: list[tuple[str, str]] = []
    for label, rel in DEFAULT_WORKSPACES:
        source = project_root if rel == "." else project_root / rel
        if _is_source_workspace(source):
            discovered.append((label, rel))

    benchmarks_root = project_root / "benchmarks"
    if benchmarks_root.exists():
        for child in sorted(benchmarks_root.iterdir(), key=lambda item: item.name):
            if not child.is_dir() or not _is_source_workspace(child):
                continue
            if child.name.endswith("_fixcheck") and not include_fixcheck:
                continue
            discovered.append((child.name, str(child.relative_to(project_root))))

    return discovered


def _workspace_status(workspace: Path) -> dict[str, Any]:
    checks = {
        "workspace_exists": workspace.exists(),
        "prediction_manifest": (workspace / "outputs" / "phase2" / "prediction_manifest.tsv").exists(),
        "dssp_manifest": (workspace / "outputs" / "phase3" / "dssp_af2_manifest.tsv").exists(),
        "secondary_metrics": (workspace / "outputs" / "phase5" / "reports" / "metrics.json").exists(),
        "contact_metrics": (workspace / "outputs" / "phase5" / "reports" / "contact" / "metrics.json").exists(),
        "done_marker": (workspace / "logs" / "esmfold_workspace.done").exists()
        or (workspace / "logs" / "msa_workspace.done").exists(),
    }
    complete = all(checks[key] for key in ("prediction_manifest", "dssp_manifest", "secondary_metrics", "contact_metrics"))
    prediction = _manifest_counts(workspace / "outputs" / "phase2" / "prediction_manifest.tsv")
    dssp = _manifest_counts(workspace / "outputs" / "phase3" / "dssp_af2_manifest.tsv")
    return {
        "complete": complete,
        "checks": checks,
        "prediction_manifest": prediction,
        "dssp_manifest": dssp,
    }


def _workspace_summary(
    project_root: Path,
    msa_root: Path,
    esmfold_root: Path,
    label: str,
    source_rel: str,
) -> dict[str, Any]:
    source = project_root if source_rel == "." else project_root / source_rel
    msa = msa_root / label
    esmfold = esmfold_root / label
    source_metrics = _load_json(source / "outputs" / "phase5" / "reports" / "metrics.json")
    msa_metrics = _load_json(msa / "outputs" / "phase5" / "reports" / "metrics.json")
    esmfold_metrics = _load_json(esmfold / "outputs" / "phase5" / "reports" / "metrics.json")
    source_contact = _load_json(source / "outputs" / "phase5" / "reports" / "contact" / "metrics.json")
    msa_contact = _load_json(msa / "outputs" / "phase5" / "reports" / "contact" / "metrics.json")
    esmfold_contact = _load_json(esmfold / "outputs" / "phase5" / "reports" / "contact" / "metrics.json")

    return {
        "workspace": label,
        "source_workspace": str(source),
        "msa_workspace": str(msa),
        "esmfold_workspace": str(esmfold),
        "prepared_targets": _count_tsv_rows(source / "outputs" / "phase1" / "nonredundant_targets.tsv"),
        "status": {
            "single_sequence": _workspace_status(source),
            "msa": _workspace_status(msa),
            "esmfold": _workspace_status(esmfold),
        },
        "single_sequence": {
            "secondary": {scheme: _scheme_metrics(source_metrics, scheme) for scheme in SCHEMES},
            "contact": _contact_metrics(source_contact),
        },
        "msa": {
            "secondary": {scheme: _scheme_metrics(msa_metrics, scheme) for scheme in SCHEMES},
            "contact": _contact_metrics(msa_contact),
        },
        "esmfold": {
            "secondary": {scheme: _scheme_metrics(esmfold_metrics, scheme) for scheme in SCHEMES},
            "contact": _contact_metrics(esmfold_contact),
        },
    }


def _status_text(status: dict[str, Any]) -> str:
    if status["complete"]:
        return "complete"
    checks = status["checks"]
    missing = [
        key
        for key in ("prediction_manifest", "dssp_manifest", "secondary_metrics", "contact_metrics")
        if not checks.get(key)
    ]
    if not checks.get("workspace_exists"):
        return "missing workspace"
    return "missing " + ",".join(missing)


def _render_status(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Workspace Status",
        "",
        "| Workspace | Prepared | AF2/SS Status | MSA Status | ESMFold Status | MSA Pred OK | MSA DSSP OK | ESMFold Pred OK | ESMFold DSSP OK |",
        "|---|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        msa_status = row["status"]["msa"]
        esm_status = row["status"]["esmfold"]
        lines.append(
            "| "
            f"`{row['workspace']}` | "
            f"{_fmt_int(row['prepared_targets'])} | "
            f"{_status_text(row['status']['single_sequence'])} | "
            f"{_status_text(msa_status)} | "
            f"{_status_text(esm_status)} | "
            f"{_fmt_int(msa_status['prediction_manifest'].get('ok'))} | "
            f"{_fmt_int(msa_status['dssp_manifest'].get('ok'))} | "
            f"{_fmt_int(esm_status['prediction_manifest'].get('ok'))} | "
            f"{_fmt_int(esm_status['dssp_manifest'].get('ok'))} |"
        )
    return lines


def _render_secondary(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Secondary Structure",
        "",
        "| Workspace | Scheme | Prepared | AF2 Eval | MSA Eval | ESMFold Eval | AF2 Exact | MSA Exact | ESMFold Exact | ESM-AF2 Exact | ESM-MSA Exact | AF2 Fuzzy | MSA Fuzzy | ESMFold Fuzzy | ESM-MSA Fuzzy | AF2 SOV | MSA SOV | ESMFold SOV | ESM-MSA SOV | AF2 MCC | MSA MCC | ESMFold MCC | AF2 Qinf | MSA Qinf | ESMFold Qinf | AF2 Qseg | MSA Qseg | ESMFold Qseg |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        for scheme in SCHEMES:
            af2 = row["single_sequence"]["secondary"].get(scheme) or {}
            msa = row["msa"]["secondary"].get(scheme) or {}
            esmfold = row["esmfold"]["secondary"].get(scheme) or {}
            lines.append(
                "| "
                f"`{row['workspace']}` | {scheme.upper()} | "
                f"{_fmt_int(row['prepared_targets'])} | "
                f"{_fmt_int(af2.get('eval_targets'))} | "
                f"{_fmt_int(msa.get('eval_targets'))} | "
                f"{_fmt_int(esmfold.get('eval_targets'))} | "
                f"{_fmt_float(af2.get('exact'))} | "
                f"{_fmt_float(msa.get('exact'))} | "
                f"{_fmt_float(esmfold.get('exact'))} | "
                f"{_fmt_delta(_delta(esmfold.get('exact'), af2.get('exact')))} | "
                f"{_fmt_delta(_delta(esmfold.get('exact'), msa.get('exact')))} | "
                f"{_fmt_float(af2.get('fuzzy'))} | "
                f"{_fmt_float(msa.get('fuzzy'))} | "
                f"{_fmt_float(esmfold.get('fuzzy'))} | "
                f"{_fmt_delta(_delta(esmfold.get('fuzzy'), msa.get('fuzzy')))} | "
                f"{_fmt_float(af2.get('sov'))} | "
                f"{_fmt_float(msa.get('sov'))} | "
                f"{_fmt_float(esmfold.get('sov'))} | "
                f"{_fmt_delta(_delta(esmfold.get('sov'), msa.get('sov')))} | "
                f"{_fmt_float(af2.get('mcc'))} | "
                f"{_fmt_float(msa.get('mcc'))} | "
                f"{_fmt_float(esmfold.get('mcc'))} | "
                f"{_fmt_float(af2.get('qinf'))} | "
                f"{_fmt_float(msa.get('qinf'))} | "
                f"{_fmt_float(esmfold.get('qinf'))} | "
                f"{_fmt_float(af2.get('qseg'))} | "
                f"{_fmt_float(msa.get('qseg'))} | "
                f"{_fmt_float(esmfold.get('qseg'))} |"
            )
    return lines


def _render_contact(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## Contact Metrics",
        "",
        "| Workspace | Metric | Prepared | AF2 Eval | MSA Eval | ESMFold Eval | AF2 | MSA | ESMFold | ESM-AF2 | ESM-MSA |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        af2 = row["single_sequence"]["contact"] or {}
        msa = row["msa"]["contact"] or {}
        esmfold = row["esmfold"]["contact"] or {}
        for field, label in CONTACT_FIELDS:
            lines.append(
                "| "
                f"`{row['workspace']}` | {label} | "
                f"{_fmt_int(row['prepared_targets'])} | "
                f"{_fmt_int(af2.get('eval_targets'))} | "
                f"{_fmt_int(msa.get('eval_targets'))} | "
                f"{_fmt_int(esmfold.get('eval_targets'))} | "
                f"{_fmt_float(af2.get(field))} | "
                f"{_fmt_float(msa.get(field))} | "
                f"{_fmt_float(esmfold.get(field))} | "
                f"{_fmt_delta(_delta(esmfold.get(field), af2.get(field)))} | "
                f"{_fmt_delta(_delta(esmfold.get(field), msa.get(field)))} |"
            )
        for field, label in (("mcc", "MCC"), ("qinf", "Qinf"), ("top_l10_mcc", "Top-L/10 MCC"), ("top_l10_qinf", "Top-L/10 Qinf")):
            lines.append(
                "| "
                f"`{row['workspace']}` | {label} | "
                f"{_fmt_int(row['prepared_targets'])} | "
                f"{_fmt_int(af2.get('eval_targets'))} | "
                f"{_fmt_int(msa.get('eval_targets'))} | "
                f"{_fmt_int(esmfold.get('eval_targets'))} | "
                f"{_fmt_float(af2.get(field))} | "
                f"{_fmt_float(msa.get(field))} | "
                f"{_fmt_float(esmfold.get(field))} | "
                f"{_fmt_delta(_delta(esmfold.get(field), af2.get(field)))} | "
                f"{_fmt_delta(_delta(esmfold.get(field), msa.get(field)))} |"
            )
    return lines


def _render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# ESMFold vs AF2/MSA Summary",
        "",
        "ESMFold workspaces are compared against the current single-sequence AF2/ColabFold workspaces and `msa_runs` workspaces in place.",
        "Missing MSA or ESMFold values mean that the corresponding workspace has not finished yet.",
        "",
    ]
    lines.extend(_render_status(rows))
    lines.append("")
    lines.extend(_render_secondary(rows))
    lines.append("")
    lines.extend(_render_contact(rows))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="./research")
    parser.add_argument("--msa-root", default="./research/msa_runs")
    parser.add_argument("--esmfold-root", default="./research/esmfold_runs")
    parser.add_argument("--md-out", default=None)
    parser.add_argument("--json-out", default=None)
    parser.add_argument(
        "--include-fixcheck",
        action="store_true",
        help="Also include internal *_fixcheck workspaces when present.",
    )
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    msa_root = Path(args.msa_root).resolve()
    esmfold_root = Path(args.esmfold_root).resolve()
    md_out = Path(args.md_out).resolve() if args.md_out else esmfold_root / "reports" / "esmfold_vs_single_sequence_summary.md"
    json_out = Path(args.json_out).resolve() if args.json_out else esmfold_root / "reports" / "esmfold_vs_single_sequence_summary.json"

    rows = [
        _workspace_summary(project_root, msa_root, esmfold_root, label, source_rel)
        for label, source_rel in _discover_workspaces(project_root, args.include_fixcheck)
    ]

    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(_render_markdown(rows), encoding="utf-8")
    json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {md_out}")
    print(f"Wrote {json_out}")


if __name__ == "__main__":
    main()
