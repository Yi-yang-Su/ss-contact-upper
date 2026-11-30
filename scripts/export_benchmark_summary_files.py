from __future__ import annotations

import argparse
import csv
import json
import math
import re
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape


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

SCHEMES = ("q3", "q5", "q8")
CONTACT_RANGES = ("all", "short", "medium", "long")
CONTACT_TOP_COLUMNS = ("top_l", "top_l2", "top_l5", "top_l10")
METHODS = ("single_sequence", "msa", "esmfold")
METHOD_LABELS = {
    "single_sequence": "AF2/SS",
    "msa": "MSA",
    "esmfold": "ESMFold",
}
SECONDARY_COMPARISON_METRICS = (
    ("exact", "Exact"),
    ("fuzzy", "Fuzzy"),
    ("sov", "SOV"),
    ("mcc", "MCC"),
    ("qinf", "Qinf"),
    ("qseg", "Qseg"),
)
CONTACT_COMPARISON_FIELDS = (
    ("actual_accuracy", "Actual Accuracy"),
    ("recall", "Recall"),
    ("precision", "Precision"),
    ("mcc", "MCC"),
    ("qinf", "Qinf"),
    ("top_l10", "Top-L/10"),
    ("top_l10_mcc", "Top-L/10 MCC"),
    ("top_l10_qinf", "Top-L/10 Qinf"),
    ("top_l5", "Top-L/5"),
    ("top_l2", "Top-L/2"),
    ("top_l", "Top-L"),
)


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


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def _load_tsv_dicts(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return [
            {key: _clean_number(value) for key, value in row.items()}
            for row in reader
        ]


def _clean_number(value: Any) -> int | float | None:
    if value is None:
        return None
    if value == "":
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return value
    if isinstance(value, str):
        try:
            numeric = float(value)
        except ValueError:
            return value
        if math.isnan(numeric):
            return None
        if numeric.is_integer():
            return int(numeric)
        return numeric
    return value


def _format_int(value: int | None) -> str:
    return "-" if value is None else str(value)


def _format_float(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _format_delta(value: float | None) -> str:
    return "-" if value is None else f"{value:+.4f}"


def _markdown_tables(markdown: str) -> list[tuple[str, list[list[str]]]]:
    """Extract Markdown tables, naming each sheet from its nearest heading."""
    lines = markdown.splitlines()
    tables: list[tuple[str, list[list[str]]]] = []
    heading = "Table"
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("#"):
            heading = re.sub(r"^#+\s*", "", line).strip() or "Table"
        if (
            line.startswith("|")
            and index + 1 < len(lines)
            and re.match(r"^\|\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$", lines[index + 1])
        ):
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].startswith("|"):
                cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                if cells and not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                    rows.append([re.sub(r"`", "", cell) for cell in cells])
                index += 1
            tables.append((heading, rows))
            continue
        index += 1
    return tables


def _xlsx_cell(value: str, row: int, column: int) -> str:
    ref = ""
    number = column
    while number:
        number, remainder = divmod(number - 1, 26)
        ref = chr(65 + remainder) + ref
    ref += str(row)
    numeric = re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value)
    if numeric:
        return f'<c r="{ref}"><v>{escape(value)}</v></c>'
    return f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'


def _write_xlsx(path: Path, markdown: str) -> None:
    tables = _markdown_tables(markdown)
    used_names: set[str] = set()
    sheets: list[tuple[str, str]] = []
    for table_index, (heading, rows) in enumerate(tables, 1):
        base = re.sub(r"[^A-Za-z0-9 _-]", "", heading).strip() or "Table"
        base = base[:25]
        name = base
        suffix = 2
        while name in used_names:
            name = f"{base[:25-len(str(suffix))-1]}_{suffix}"
            suffix += 1
        used_names.add(name)
        row_xml = []
        for row_index, values in enumerate(rows, 1):
            cells = "".join(_xlsx_cell(value, row_index, col_index) for col_index, value in enumerate(values, 1))
            row_xml.append(f'<row r="{row_index}">{cells}</row>')
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="htt./external/workspace">'
            f'<sheetData>{"".join(row_xml)}</sheetData></worksheet>'
        )
        sheets.append((name, sheet_xml))

    workbook_sheets = "".join(
        f'<sheet name="{escape(name)}" sheetId="{index}" r:id="rId{index}"/>'
        for index, (name, _xml) in enumerate(sheets, 1)
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="htt./external/workspace" '
        'xmlns:r="htt./external/workspace">'
        f'<sheets>{workbook_sheets}</sheets></workbook>'
    )
    rels = "".join(
        f'<Relationship Id="rId{index}" Type="htt./external/workspace" Target="worksheets/sheet{index}.xml"/>'
        for index in range(1, len(sheets) + 1)
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="htt./external/workspace">'
        f'{rels}</Relationships>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="htt./external/workspace">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        + "".join(
            f'<Override PartName="/xl/worksheets/sheet{index}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for index in range(1, len(sheets) + 1)
        )
        + '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="htt./external/workspace">'
        '<Relationship Id="rId1" Type="htt./external/workspace" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", root_rels)
        archive.writestr("xl/workbook.xml", workbook_xml)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        for index, (_name, sheet_xml) in enumerate(sheets, 1):
            archive.writestr(f"xl/worksheets/sheet{index}.xml", sheet_xml)


def _sub(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    return value - baseline


def _status_label(status: dict[str, Any], key: str) -> str:
    block = status.get(key, {})
    if not block:
        return "missing"
    return "complete" if block.get("complete") else "missing"


def _manifest_ok(status: dict[str, Any], key: str, manifest: str) -> int | None:
    block = status.get(key, {}).get(manifest, {})
    return _clean_number(block.get("ok"))


def _secondary_block(row: dict[str, Any], source: str, scheme: str) -> dict[str, Any]:
    return row.get(source, {}).get("secondary", {}).get(scheme, {}) or {}


def _contact_block(row: dict[str, Any], source: str) -> dict[str, Any]:
    return row.get(source, {}).get("contact", {}) or {}


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric):
        return None
    return numeric


def _average(values: list[Any]) -> float | None:
    numeric = [_as_float(value) for value in values]
    present = [value for value in numeric if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _secondary_value(row: dict[str, Any], source: str, scheme: str, metric: str) -> float | None:
    return _as_float(_secondary_block(row, source, scheme).get(metric))


def _contact_value(row: dict[str, Any], source: str, field: str) -> float | None:
    return _as_float(_contact_block(row, source).get(field))


def _all_secondary_comparable(row: dict[str, Any]) -> bool:
    return all(
        _secondary_value(row, source, scheme, metric) is not None
        for source in METHODS
        for scheme in SCHEMES
        for metric, _label in SECONDARY_COMPARISON_METRICS
    )


def _all_contact_comparable(row: dict[str, Any]) -> bool:
    return all(
        _contact_value(row, source, field) is not None
        for source in METHODS
        for field, _label in CONTACT_COMPARISON_FIELDS
    )


def _has_esmfold_secondary_only(row: dict[str, Any]) -> bool:
    has_esmfold = any(
        _secondary_value(row, "esmfold", scheme, "exact") is not None
        for scheme in SCHEMES
    )
    has_single_or_msa = any(
        _secondary_value(row, source, scheme, "exact") is not None
        for source in ("single_sequence", "msa")
        for scheme in SCHEMES
    )
    return has_esmfold and not has_single_or_msa


def _has_esmfold_contact_only(row: dict[str, Any]) -> bool:
    has_esmfold = _contact_value(row, "esmfold", "recall") is not None
    has_single_or_msa = any(
        _contact_value(row, source, "recall") is not None
        for source in ("single_sequence", "msa")
    )
    return has_esmfold and not has_single_or_msa


def _best_method_label(values: dict[str, Any]) -> str:
    numeric = {
        method: _as_float(value)
        for method, value in values.items()
        if _as_float(value) is not None
    }
    if not numeric:
        return "-"
    best = max(numeric.values())
    winners = [
        METHOD_LABELS[method]
        for method in METHODS
        if method in numeric and abs(numeric[method] - best) <= 1e-12
    ]
    return "/".join(winners)


def _winner_counts(
    rows: list[dict[str, Any]],
    value_fn: Any,
) -> dict[str, int]:
    counts = {method: 0 for method in METHODS}
    counts["ties"] = 0
    for row in rows:
        values = {method: _as_float(value_fn(row, method)) for method in METHODS}
        if any(value is None for value in values.values()):
            continue
        best = max(value for value in values.values() if value is not None)
        winners = [
            method
            for method, value in values.items()
            if value is not None and abs(value - best) <= 1e-12
        ]
        if len(winners) == 1:
            counts[winners[0]] += 1
        elif winners:
            counts["ties"] += 1
    return counts


def _winner_count_text(counts: dict[str, int]) -> str:
    parts = [
        f"{METHOD_LABELS[method]} {counts[method]}"
        for method in METHODS
        if counts.get(method)
    ]
    if counts.get("ties"):
        parts.append(f"Tie {counts['ties']}")
    return ", ".join(parts) if parts else "-"


def _workspace_summary(workspace: Path) -> dict[str, Any]:
    metrics = _load_json(workspace / "outputs" / "phase5" / "reports" / "metrics.json")
    prepared_targets = _count_tsv_rows(workspace / "outputs" / "phase1" / "nonredundant_targets.tsv")

    summary: dict[str, Any] = {
        "workspace": workspace.name,
        "prepared_targets": prepared_targets,
        "secondary_structure": {},
        "contact": None,
    }
    if metrics is None:
        return summary

    for scheme in SCHEMES:
        block = metrics.get(scheme, {})
        summary["secondary_structure"][scheme] = {
            "total_targets_evaluated": _clean_number(block.get("total_targets_evaluated")),
            "total_valid_residues": _clean_number(block.get("total_valid_residues")),
            "exact_accuracy": _clean_number(block.get(f"exact_{scheme}_accuracy")),
            "fuzzy_accuracy": _clean_number(block.get(f"fuzzy_boundary_{scheme}_accuracy")),
            "global_sov": _clean_number(block.get(f"global_sov_{scheme}")),
            "mcc": _clean_number(block.get("mcc_weighted_by_support")),
            "qinf": _clean_number(block.get("information_index")),
            "qseg": _clean_number(block.get(f"global_qseg_{scheme}")),
            "masked_missing_truth_residues": _clean_number(block.get("masked_missing_truth_residues")),
            "masked_low_plddt_residues": _clean_number(block.get("masked_low_plddt_residues")),
            "class_metrics": _load_tsv_dicts(
                workspace / "outputs" / "phase5" / "reports" / scheme / "class_metrics.tsv"
            ),
        }

    contact = metrics.get("contact", {})
    summary["contact"] = {
        "total_targets_evaluated": _clean_number(contact.get("total_targets_evaluated")),
        "total_contact_valid_residues": _clean_number(contact.get("total_contact_valid_residues")),
        "total_candidate_pairs": _clean_number(contact.get("total_candidate_pairs")),
        "total_true_contacts": _clean_number(contact.get("total_true_contacts")),
        "total_predicted_contacts": _clean_number(contact.get("total_predicted_contacts")),
        "total_shared_contacts": _clean_number(contact.get("total_shared_contacts")),
        "actual_accuracy": _clean_number(contact.get("actual_accuracy")),
        "true_contact_recall": _clean_number(contact.get("true_contact_recall")),
        "predicted_contact_precision": _clean_number(contact.get("predicted_contact_precision")),
        "contact_mcc": _clean_number(contact.get("contact_mcc_all")),
        "contact_qinf": _clean_number(contact.get("contact_qinf_all")),
        "top_l10_precision": _clean_number(contact.get("top_l10_precision")),
        "top_l10_mcc": _clean_number(contact.get("top_l10_mcc")),
        "top_l10_qinf": _clean_number(contact.get("top_l10_qinf")),
        "top_l5_precision": _clean_number(contact.get("top_l5_precision")),
        "top_l2_precision": _clean_number(contact.get("top_l2_precision")),
        "top_l_precision": _clean_number(contact.get("top_l_precision")),
        "range_metrics": {
            range_name: {
                key: _clean_number(value)
                for key, value in (contact.get("range_metrics", {}).get(range_name, {}) or {}).items()
            }
            for range_name in CONTACT_RANGES
        },
    }
    return summary


def _summaries_by_name(workspaces: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {entry["workspace"]: entry for entry in workspaces}


def _render_msa_contact_comparison(msa_rows: list[dict[str, Any]]) -> list[str]:
    if not msa_rows:
        return []

    lines: list[str] = []
    lines.append("## MSA ColabFold Contact Comparison")
    lines.append("")
    lines.append(
        "该表来自 `msa_runs/reports/msa_vs_single_sequence_summary.json`，用于对比当前 single-sequence AF2 / ColabFold 基线与 MSA ColabFold 结果。"
    )
    lines.append("")
    lines.append(
        "| Workspace | Prepared | SS Eval | MSA Eval | SS Recall | MSA Recall | Delta | SS Precision | MSA Precision | Delta | SS MCC | MSA MCC | SS Qinf | MSA Qinf | SS Top-L/10 | MSA Top-L/10 | SS Top-L/10 MCC | MSA Top-L/10 MCC | SS Top-L/10 Qinf | MSA Top-L/10 Qinf |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in msa_rows:
        ss = _contact_block(row, "single_sequence")
        msa = _contact_block(row, "msa")
        lines.append(
            "| "
            f"`{row['workspace']}` | "
            f"{_format_int(row.get('prepared_targets'))} | "
            f"{_format_int(ss.get('eval_targets'))} | "
            f"{_format_int(msa.get('eval_targets'))} | "
            f"{_format_float(ss.get('recall'))} | "
            f"{_format_float(msa.get('recall'))} | "
            f"{_format_delta(_sub(msa.get('recall'), ss.get('recall')))} | "
            f"{_format_float(ss.get('precision'))} | "
            f"{_format_float(msa.get('precision'))} | "
            f"{_format_delta(_sub(msa.get('precision'), ss.get('precision')))} | "
            f"{_format_float(ss.get('mcc'))} | "
            f"{_format_float(msa.get('mcc'))} | "
            f"{_format_float(ss.get('qinf'))} | "
            f"{_format_float(msa.get('qinf'))} | "
            f"{_format_float(ss.get('top_l10'))} | "
            f"{_format_float(msa.get('top_l10'))} | "
            f"{_format_float(ss.get('top_l10_mcc'))} | "
            f"{_format_float(msa.get('top_l10_mcc'))} | "
            f"{_format_float(ss.get('top_l10_qinf'))} | "
            f"{_format_float(msa.get('top_l10_qinf'))} |"
        )
    lines.append("")
    return lines


def _render_esmfold_contact_comparison(esmfold_rows: list[dict[str, Any]]) -> list[str]:
    if not esmfold_rows:
        return []

    lines: list[str] = []
    lines.append("## ESMFold Contact Comparison and Added Workspaces")
    lines.append("")
    lines.append(
        "该表来自 `esmfold_runs/reports/esmfold_vs_single_sequence_summary.json`。"
        "三方状态按当前 workspace 中实际存在的 manifest 和 Phase 5 报告生成。"
    )
    lines.append("")
    lines.append(
        "| Workspace | Prepared | AF2/SS | MSA | ESMFold | MSA Pred OK | ESMFold Pred OK |"
    )
    lines.append("|---|---:|---|---|---|---:|---:|")
    for row in esmfold_rows:
        status = row.get("status", {})
        lines.append(
            "| "
            f"`{row['workspace']}` | "
            f"{_format_int(row.get('prepared_targets'))} | "
            f"{_status_label(status, 'single_sequence')} | "
            f"{_status_label(status, 'msa')} | "
            f"{_status_label(status, 'esmfold')} | "
            f"{_format_int(_manifest_ok(status, 'msa', 'prediction_manifest'))} | "
            f"{_format_int(_manifest_ok(status, 'esmfold', 'prediction_manifest'))} |"
        )
    lines.append("")
    lines.append(
        "| Workspace | Prepared | AF2 Eval | MSA Eval | ESMFold Eval | AF2 Recall | MSA Recall | ESMFold Recall | ESM-AF2 Recall | ESM-MSA Recall | AF2 Precision | MSA Precision | ESMFold Precision | AF2 MCC | MSA MCC | ESMFold MCC | AF2 Qinf | MSA Qinf | ESMFold Qinf | ESMFold Top-L/10 | ESMFold Top-L/10 MCC | ESMFold Top-L/10 Qinf |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in esmfold_rows:
        ss = _contact_block(row, "single_sequence")
        msa = _contact_block(row, "msa")
        esm = _contact_block(row, "esmfold")
        lines.append(
            "| "
            f"`{row['workspace']}` | "
            f"{_format_int(row.get('prepared_targets'))} | "
            f"{_format_int(ss.get('eval_targets'))} | "
            f"{_format_int(msa.get('eval_targets'))} | "
            f"{_format_int(esm.get('eval_targets'))} | "
            f"{_format_float(ss.get('recall'))} | "
            f"{_format_float(msa.get('recall'))} | "
            f"{_format_float(esm.get('recall'))} | "
            f"{_format_delta(_sub(esm.get('recall'), ss.get('recall')))} | "
            f"{_format_delta(_sub(esm.get('recall'), msa.get('recall')))} | "
            f"{_format_float(ss.get('precision'))} | "
            f"{_format_float(msa.get('precision'))} | "
            f"{_format_float(esm.get('precision'))} | "
            f"{_format_float(ss.get('mcc'))} | "
            f"{_format_float(msa.get('mcc'))} | "
            f"{_format_float(esm.get('mcc'))} | "
            f"{_format_float(ss.get('qinf'))} | "
            f"{_format_float(msa.get('qinf'))} | "
            f"{_format_float(esm.get('qinf'))} | "
            f"{_format_float(esm.get('top_l10'))} | "
            f"{_format_float(esm.get('top_l10_mcc'))} | "
            f"{_format_float(esm.get('top_l10_qinf'))} |"
        )
    lines.append("")
    return lines


def _render_three_way_contact_analysis(esmfold_rows: list[dict[str, Any]]) -> list[str]:
    comparable = [row for row in esmfold_rows if _all_contact_comparable(row)]
    esmfold_only = [row for row in esmfold_rows if _has_esmfold_contact_only(row)]
    if not comparable and not esmfold_only:
        return []

    lines: list[str] = []
    lines.append("## Detailed Three-Way Contact Comparison")
    lines.append("")
    lines.append(
        "公平三方比较仅使用 AF2/SS、MSA ColabFold、ESMFold 三侧都有 contact metrics 的 workspace；"
        "当前共有 "
        f"{len(comparable)} 个："
        + ", ".join(f"`{row['workspace']}`" for row in comparable)
        + "。"
    )
    lines.append("")

    if comparable:
        lines.append("### Macro Averages on Shared Workspaces")
        lines.append("")
        lines.append(
            "| Metric | AF2/SS | MSA | ESMFold | MSA-AF2 | ESM-AF2 | ESM-MSA | Workspace Winners |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for field, label in CONTACT_COMPARISON_FIELDS:
            af2_mean = _average([_contact_value(row, "single_sequence", field) for row in comparable])
            msa_mean = _average([_contact_value(row, "msa", field) for row in comparable])
            esm_mean = _average([_contact_value(row, "esmfold", field) for row in comparable])
            counts = _winner_counts(comparable, lambda row, method, f=field: _contact_value(row, method, f))
            lines.append(
                "| "
                f"{label} | "
                f"{_format_float(af2_mean)} | "
                f"{_format_float(msa_mean)} | "
                f"{_format_float(esm_mean)} | "
                f"{_format_delta(_sub(msa_mean, af2_mean))} | "
                f"{_format_delta(_sub(esm_mean, af2_mean))} | "
                f"{_format_delta(_sub(esm_mean, msa_mean))} | "
                f"{_winner_count_text(counts)} |"
            )
        lines.append("")
        lines.append("### Shared Workspace Detail")
        lines.append("")
        lines.append(
            "| Workspace | AF2 Recall | MSA Recall | ESM Recall | Best Recall | AF2 Precision | MSA Precision | ESM Precision | Best Precision | AF2 Top-L/10 | MSA Top-L/10 | ESM Top-L/10 | Best Top-L/10 |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|")
        for row in comparable:
            recall_values = {
                method: _contact_value(row, method, "recall")
                for method in METHODS
            }
            precision_values = {
                method: _contact_value(row, method, "precision")
                for method in METHODS
            }
            top_l10_values = {
                method: _contact_value(row, method, "top_l10")
                for method in METHODS
            }
            lines.append(
                "| "
                f"`{row['workspace']}` | "
                f"{_format_float(recall_values['single_sequence'])} | "
                f"{_format_float(recall_values['msa'])} | "
                f"{_format_float(recall_values['esmfold'])} | "
                f"{_best_method_label(recall_values)} | "
                f"{_format_float(precision_values['single_sequence'])} | "
                f"{_format_float(precision_values['msa'])} | "
                f"{_format_float(precision_values['esmfold'])} | "
                f"{_best_method_label(precision_values)} | "
                f"{_format_float(top_l10_values['single_sequence'])} | "
                f"{_format_float(top_l10_values['msa'])} | "
                f"{_format_float(top_l10_values['esmfold'])} | "
                f"{_best_method_label(top_l10_values)} |"
            )
        lines.append("")

    if esmfold_only:
        lines.append("### ESMFold-Only Contact Workspaces")
        lines.append("")
        lines.append(
            "这些 workspace 当前没有可用的 AF2/SS 或 MSA 对照，因此只作为 ESMFold 覆盖范围扩展结果列出。"
        )
        lines.append("")
        lines.append(
            "| Workspace | Prepared | ESMFold Eval | Recall | Precision | MCC | Qinf | Top-L/10 | Top-L/10 MCC | Top-L/10 Qinf | Top-L |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in esmfold_only:
            contact = _contact_block(row, "esmfold")
            lines.append(
                "| "
                f"`{row['workspace']}` | "
                f"{_format_int(row.get('prepared_targets'))} | "
                f"{_format_int(contact.get('eval_targets'))} | "
                f"{_format_float(contact.get('recall'))} | "
                f"{_format_float(contact.get('precision'))} | "
                f"{_format_float(contact.get('mcc'))} | "
                f"{_format_float(contact.get('qinf'))} | "
                f"{_format_float(contact.get('top_l10'))} | "
                f"{_format_float(contact.get('top_l10_mcc'))} | "
                f"{_format_float(contact.get('top_l10_qinf'))} | "
                f"{_format_float(contact.get('top_l'))} |"
            )
        lines.append("")
    return lines


def _render_contact_summary(
    workspaces: list[dict[str, Any]],
    msa_rows: list[dict[str, Any]],
    esmfold_rows: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("# Contact Prediction Summary")
    lines.append("")
    lines.append("## Metric Formulas")
    lines.append("")
    lines.append(
        "令 `TP`、`FP`、`FN`、`TN` 分别为接触二分类的真阳性、假阳性、假阴性、真阴性，"
        "`M = TP + FP + FN + TN` 为候选残基对数。候选对满足序列间隔 `|i-j| >= 6`；"
        "真实与预测残基对距离不大于 `8 A` 时分别标为接触；范围表中 short 为 `[6, 12)`、"
        "medium 为 `[12, 24)`、long 为 `>= 24`。"
    )
    lines.append("- `Actual Accuracy = (TP + TN) / M`。")
    lines.append("- `True Contact Recall = TP / (TP + FN)`；`Predicted Contact Precision = TP / (TP + FP)`。")
    lines.append(
        "- `MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))`；分母为 0 时记为缺失值。"
    )
    lines.append(
        "- `Qinf = I(Y;Yhat) / H(Y)`，其中 `I(Y;Yhat) = H(Y) + H(Yhat) - H(Y,Yhat)`，"
        "`H(Z) = -sum_z p(z) ln p(z)`；结果裁剪到 `[0, 1]`。"
    )
    lines.append(
        "- `Top-L/10`、`Top-L/5`、`Top-L/2`、`Top-L`：先按预测残基对距离从小到大排序，"
        "分别取 `K = max(1, floor(L/10))`、`max(1, floor(L/5))`、`max(1, floor(L/2))`、`max(1, L)`，"
        "实际取数为 `K_eval = min(K, M)`；`Top-K precision = hits / K_eval`。相应的 Top-K MCC 和 Qinf 使用"
        "“入选 Top-K”作为预测正类，并套用上述 MCC 和 Qinf 公式。"
    )
    lines.append("- 表中 `Delta` 一律为对应方法指标减去 AF2/SS 指标。")
    lines.append("")
    lines.append(
        "口径说明：`All Benchmarks` 到 `CASP Top-L Precision` 为 AF2 / single-sequence benchmark 基线；"
        "后续 MSA 和 ESMFold 段落来自对应 runs 目录下的已完成汇总。"
    )
    lines.append("")
    lines.append("## All Benchmarks")
    lines.append("")
    lines.append(
        "| Workspace | Prepared Targets | Contact Eval Targets | Actual Accuracy | True Contact Recall | Predicted Contact Precision | MCC | Qinf | Top-L/10 | Top-L/10 MCC | Top-L/10 Qinf | Top-L/5 | Top-L/2 | Top-L |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in workspaces:
        metrics = entry["contact"] or {}
        lines.append(
            "| "
            f"`{entry['workspace']}` | "
            f"{_format_int(entry['prepared_targets'])} | "
            f"{_format_int(metrics.get('total_targets_evaluated'))} | "
            f"{_format_float(metrics.get('actual_accuracy'))} | "
            f"{_format_float(metrics.get('true_contact_recall'))} | "
            f"{_format_float(metrics.get('predicted_contact_precision'))} | "
            f"{_format_float(metrics.get('contact_mcc'))} | "
            f"{_format_float(metrics.get('contact_qinf'))} | "
            f"{_format_float(metrics.get('top_l10_precision'))} | "
            f"{_format_float(metrics.get('top_l10_mcc'))} | "
            f"{_format_float(metrics.get('top_l10_qinf'))} | "
            f"{_format_float(metrics.get('top_l5_precision'))} | "
            f"{_format_float(metrics.get('top_l2_precision'))} | "
            f"{_format_float(metrics.get('top_l_precision'))} |"
        )
    lines.append("")
    lines.append("## Contact Range Metrics")
    lines.append("")
    lines.append(
        "| Workspace | Range | Eval Targets | Candidate Pairs | Actual Accuracy | Recall | Precision | MCC | Qinf | Top-L | Top-L MCC | Top-L Qinf | Top-L/10 | Top-L/10 MCC | Top-L/10 Qinf |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for entry in workspaces:
        ranges = (entry["contact"] or {}).get("range_metrics", {})
        for range_name in CONTACT_RANGES:
            metrics = ranges.get(range_name, {})
            lines.append(
                "| "
                f"`{entry['workspace']}` | "
                f"{range_name} | "
                f"{_format_int(metrics.get('total_targets_evaluated'))} | "
                f"{_format_int(metrics.get('total_candidate_pairs'))} | "
                f"{_format_float(metrics.get('actual_accuracy'))} | "
                f"{_format_float(metrics.get('true_contact_recall'))} | "
                f"{_format_float(metrics.get('predicted_contact_precision'))} | "
                f"{_format_float(metrics.get('contact_mcc'))} | "
                f"{_format_float(metrics.get('contact_qinf'))} | "
                f"{_format_float(metrics.get('top_l_precision'))} | "
                f"{_format_float(metrics.get('top_l_mcc'))} | "
                f"{_format_float(metrics.get('top_l_qinf'))} | "
                f"{_format_float(metrics.get('top_l10_precision'))} | "
                f"{_format_float(metrics.get('top_l10_mcc'))} | "
                f"{_format_float(metrics.get('top_l10_qinf'))} |"
            )
    lines.append("")
    lines.append("## Contact Counts")
    lines.append("")
    lines.append(
        "| Workspace | Valid Residues | Candidate Pairs | True Contacts | Predicted Contacts | Shared Contacts |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for entry in workspaces:
        metrics = entry["contact"] or {}
        lines.append(
            "| "
            f"`{entry['workspace']}` | "
            f"{_format_int(metrics.get('total_contact_valid_residues'))} | "
            f"{_format_int(metrics.get('total_candidate_pairs'))} | "
            f"{_format_int(metrics.get('total_true_contacts'))} | "
            f"{_format_int(metrics.get('total_predicted_contacts'))} | "
            f"{_format_int(metrics.get('total_shared_contacts'))} |"
        )
    lines.append("")
    lines.append("## CASP Baseline vs Fuller")
    lines.append("")
    lines.append(
        "| CASP | Baseline Workspace | Fuller Workspace | Baseline Recall | Fuller Recall | Baseline Precision | Fuller Precision | Baseline MCC | Fuller MCC | Baseline Qinf | Fuller Qinf |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    by_name = _summaries_by_name(workspaces)
    for label, baseline_name, fuller_name in CASP_PAIRS:
        baseline = by_name[baseline_name]["contact"] or {}
        fuller = by_name[fuller_name]["contact"] or {}
        lines.append(
            "| "
            f"{label} | "
            f"`{baseline_name}` | "
            f"`{fuller_name}` | "
            f"{_format_float(baseline.get('true_contact_recall'))} | "
            f"{_format_float(fuller.get('true_contact_recall'))} | "
            f"{_format_float(baseline.get('predicted_contact_precision'))} | "
            f"{_format_float(fuller.get('predicted_contact_precision'))} | "
            f"{_format_float(baseline.get('contact_mcc'))} | "
            f"{_format_float(fuller.get('contact_mcc'))} | "
            f"{_format_float(baseline.get('contact_qinf'))} | "
            f"{_format_float(fuller.get('contact_qinf'))} |"
        )
    lines.append("")
    lines.append("## CASP Top-L Precision")
    lines.append("")
    lines.append(
        "| CASP | Baseline L/10 | Fuller L/10 | Baseline L/5 | Fuller L/5 | Baseline L/2 | Fuller L/2 | Baseline L | Fuller L |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, baseline_name, fuller_name in CASP_PAIRS:
        baseline = by_name[baseline_name]["contact"] or {}
        fuller = by_name[fuller_name]["contact"] or {}
        lines.append(
            "| "
            f"{label} | "
            f"{_format_float(baseline.get('top_l10_precision'))} | "
            f"{_format_float(fuller.get('top_l10_precision'))} | "
            f"{_format_float(baseline.get('top_l5_precision'))} | "
            f"{_format_float(fuller.get('top_l5_precision'))} | "
            f"{_format_float(baseline.get('top_l2_precision'))} | "
            f"{_format_float(fuller.get('top_l2_precision'))} | "
            f"{_format_float(baseline.get('top_l_precision'))} | "
            f"{_format_float(fuller.get('top_l_precision'))} |"
        )
    lines.append("")
    lines.extend(_render_three_way_contact_analysis(esmfold_rows))
    lines.extend(_render_msa_contact_comparison(msa_rows))
    lines.extend(_render_esmfold_contact_comparison(esmfold_rows))
    return "\n".join(lines)


def _render_msa_secondary_comparison(msa_rows: list[dict[str, Any]]) -> list[str]:
    if not msa_rows:
        return []

    lines: list[str] = []
    lines.append("## MSA ColabFold Secondary Structure Comparison")
    lines.append("")
    lines.append(
        "该表来自 `msa_runs/reports/msa_vs_single_sequence_summary.json`，用于对比当前 single-sequence AF2 / ColabFold 基线与 MSA ColabFold 结果。"
    )
    lines.append("")
    lines.append(
        "| Workspace | Scheme | Prepared | SS Eval | MSA Eval | SS Exact | MSA Exact | Delta | SS Fuzzy | MSA Fuzzy | SS SOV | MSA SOV | SS MCC | MSA MCC | SS Qinf | MSA Qinf | SS Qseg | MSA Qseg |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in msa_rows:
        for scheme in SCHEMES:
            ss = _secondary_block(row, "single_sequence", scheme)
            msa = _secondary_block(row, "msa", scheme)
            lines.append(
                "| "
                f"`{row['workspace']}` | "
                f"{scheme.upper()} | "
                f"{_format_int(row.get('prepared_targets'))} | "
                f"{_format_int(ss.get('eval_targets'))} | "
                f"{_format_int(msa.get('eval_targets'))} | "
                f"{_format_float(ss.get('exact'))} | "
                f"{_format_float(msa.get('exact'))} | "
                f"{_format_delta(_sub(msa.get('exact'), ss.get('exact')))} | "
                f"{_format_float(ss.get('fuzzy'))} | "
                f"{_format_float(msa.get('fuzzy'))} | "
                f"{_format_float(ss.get('sov'))} | "
                f"{_format_float(msa.get('sov'))} | "
                f"{_format_float(ss.get('mcc'))} | "
                f"{_format_float(msa.get('mcc'))} | "
                f"{_format_float(ss.get('qinf'))} | "
                f"{_format_float(msa.get('qinf'))} | "
                f"{_format_float(ss.get('qseg'))} | "
                f"{_format_float(msa.get('qseg'))} |"
            )
    lines.append("")
    return lines


def _render_esmfold_secondary_comparison(esmfold_rows: list[dict[str, Any]]) -> list[str]:
    if not esmfold_rows:
        return []

    lines: list[str] = []
    lines.append("## ESMFold Secondary Structure Comparison and Added Workspaces")
    lines.append("")
    lines.append(
        "该表来自 `esmfold_runs/reports/esmfold_vs_single_sequence_summary.json`。"
        "三方状态按当前 workspace 中实际存在的 manifest 和 Phase 5 报告生成。"
    )
    lines.append("")
    lines.append(
        "| Workspace | Prepared | AF2/SS | MSA | ESMFold | MSA Pred OK | ESMFold Pred OK |"
    )
    lines.append("|---|---:|---|---|---|---:|---:|")
    for row in esmfold_rows:
        status = row.get("status", {})
        lines.append(
            "| "
            f"`{row['workspace']}` | "
            f"{_format_int(row.get('prepared_targets'))} | "
            f"{_status_label(status, 'single_sequence')} | "
            f"{_status_label(status, 'msa')} | "
            f"{_status_label(status, 'esmfold')} | "
            f"{_format_int(_manifest_ok(status, 'msa', 'prediction_manifest'))} | "
            f"{_format_int(_manifest_ok(status, 'esmfold', 'prediction_manifest'))} |"
        )
    lines.append("")
    lines.append(
        "| Workspace | Scheme | Prepared | AF2 Eval | MSA Eval | ESMFold Eval | AF2 Exact | MSA Exact | ESMFold Exact | ESM-AF2 Exact | ESM-MSA Exact | AF2 Fuzzy | MSA Fuzzy | ESMFold Fuzzy | AF2 SOV | MSA SOV | ESMFold SOV | AF2 MCC | MSA MCC | ESMFold MCC | AF2 Qinf | MSA Qinf | ESMFold Qinf | AF2 Qseg | MSA Qseg | ESMFold Qseg |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in esmfold_rows:
        for scheme in SCHEMES:
            ss = _secondary_block(row, "single_sequence", scheme)
            msa = _secondary_block(row, "msa", scheme)
            esm = _secondary_block(row, "esmfold", scheme)
            lines.append(
                "| "
                f"`{row['workspace']}` | "
                f"{scheme.upper()} | "
                f"{_format_int(row.get('prepared_targets'))} | "
                f"{_format_int(ss.get('eval_targets'))} | "
                f"{_format_int(msa.get('eval_targets'))} | "
                f"{_format_int(esm.get('eval_targets'))} | "
                f"{_format_float(ss.get('exact'))} | "
                f"{_format_float(msa.get('exact'))} | "
                f"{_format_float(esm.get('exact'))} | "
                f"{_format_delta(_sub(esm.get('exact'), ss.get('exact')))} | "
                f"{_format_delta(_sub(esm.get('exact'), msa.get('exact')))} | "
                f"{_format_float(ss.get('fuzzy'))} | "
                f"{_format_float(msa.get('fuzzy'))} | "
                f"{_format_float(esm.get('fuzzy'))} | "
                f"{_format_float(ss.get('sov'))} | "
                f"{_format_float(msa.get('sov'))} | "
                f"{_format_float(esm.get('sov'))} | "
                f"{_format_float(ss.get('mcc'))} | "
                f"{_format_float(msa.get('mcc'))} | "
                f"{_format_float(esm.get('mcc'))} | "
                f"{_format_float(ss.get('qinf'))} | "
                f"{_format_float(msa.get('qinf'))} | "
                f"{_format_float(esm.get('qinf'))} | "
                f"{_format_float(ss.get('qseg'))} | "
                f"{_format_float(msa.get('qseg'))} | "
                f"{_format_float(esm.get('qseg'))} |"
            )
    lines.append("")
    return lines


def _render_three_way_secondary_analysis(esmfold_rows: list[dict[str, Any]]) -> list[str]:
    comparable = [row for row in esmfold_rows if _all_secondary_comparable(row)]
    esmfold_only = [row for row in esmfold_rows if _has_esmfold_secondary_only(row)]
    if not comparable and not esmfold_only:
        return []

    lines: list[str] = []
    lines.append("## Detailed Three-Way Secondary Structure Comparison")
    lines.append("")
    lines.append(
        "公平三方比较仅使用 AF2/SS、MSA ColabFold、ESMFold 三侧都有 secondary-structure metrics 的 workspace；"
        "当前共有 "
        f"{len(comparable)} 个："
        + ", ".join(f"`{row['workspace']}`" for row in comparable)
        + "。"
    )
    lines.append("")

    if comparable:
        lines.append("### Macro Averages on Shared Workspaces")
        lines.append("")
        lines.append(
            "| Scheme | Metric | AF2/SS | MSA | ESMFold | MSA-AF2 | ESM-AF2 | ESM-MSA | Workspace Winners |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for scheme in SCHEMES:
            for metric, label in SECONDARY_COMPARISON_METRICS:
                af2_mean = _average(
                    [_secondary_value(row, "single_sequence", scheme, metric) for row in comparable]
                )
                msa_mean = _average(
                    [_secondary_value(row, "msa", scheme, metric) for row in comparable]
                )
                esm_mean = _average(
                    [_secondary_value(row, "esmfold", scheme, metric) for row in comparable]
                )
                counts = _winner_counts(
                    comparable,
                    lambda row, method, s=scheme, m=metric: _secondary_value(row, method, s, m),
                )
                lines.append(
                    "| "
                    f"{scheme.upper()} | "
                    f"{label} | "
                    f"{_format_float(af2_mean)} | "
                    f"{_format_float(msa_mean)} | "
                    f"{_format_float(esm_mean)} | "
                    f"{_format_delta(_sub(msa_mean, af2_mean))} | "
                    f"{_format_delta(_sub(esm_mean, af2_mean))} | "
                    f"{_format_delta(_sub(esm_mean, msa_mean))} | "
                    f"{_winner_count_text(counts)} |"
                )
        lines.append("")
        lines.append("### Shared Workspace Q8 Detail")
        lines.append("")
        lines.append(
            "| Workspace | AF2 Exact | MSA Exact | ESM Exact | Best Exact | AF2 Fuzzy | MSA Fuzzy | ESM Fuzzy | Best Fuzzy | AF2 SOV | MSA SOV | ESM SOV | Best SOV | AF2 MCC | MSA MCC | ESM MCC | Best MCC | AF2 Qinf | MSA Qinf | ESM Qinf | Best Qinf | AF2 Qseg | MSA Qseg | ESM Qseg | Best Qseg |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|")
        for row in comparable:
            exact_values = {
                method: _secondary_value(row, method, "q8", "exact")
                for method in METHODS
            }
            fuzzy_values = {
                method: _secondary_value(row, method, "q8", "fuzzy")
                for method in METHODS
            }
            sov_values = {
                method: _secondary_value(row, method, "q8", "sov")
                for method in METHODS
            }
            mcc_values = {
                method: _secondary_value(row, method, "q8", "mcc")
                for method in METHODS
            }
            qinf_values = {
                method: _secondary_value(row, method, "q8", "qinf")
                for method in METHODS
            }
            qseg_values = {
                method: _secondary_value(row, method, "q8", "qseg")
                for method in METHODS
            }
            lines.append(
                "| "
                f"`{row['workspace']}` | "
                f"{_format_float(exact_values['single_sequence'])} | "
                f"{_format_float(exact_values['msa'])} | "
                f"{_format_float(exact_values['esmfold'])} | "
                f"{_best_method_label(exact_values)} | "
                f"{_format_float(fuzzy_values['single_sequence'])} | "
                f"{_format_float(fuzzy_values['msa'])} | "
                f"{_format_float(fuzzy_values['esmfold'])} | "
                f"{_best_method_label(fuzzy_values)} | "
                f"{_format_float(sov_values['single_sequence'])} | "
                f"{_format_float(sov_values['msa'])} | "
                f"{_format_float(sov_values['esmfold'])} | "
                f"{_best_method_label(sov_values)} | "
                f"{_format_float(mcc_values['single_sequence'])} | "
                f"{_format_float(mcc_values['msa'])} | "
                f"{_format_float(mcc_values['esmfold'])} | "
                f"{_best_method_label(mcc_values)} | "
                f"{_format_float(qinf_values['single_sequence'])} | "
                f"{_format_float(qinf_values['msa'])} | "
                f"{_format_float(qinf_values['esmfold'])} | "
                f"{_best_method_label(qinf_values)} | "
                f"{_format_float(qseg_values['single_sequence'])} | "
                f"{_format_float(qseg_values['msa'])} | "
                f"{_format_float(qseg_values['esmfold'])} | "
                f"{_best_method_label(qseg_values)} |"
            )
        lines.append("")

    if esmfold_only:
        lines.append("### ESMFold-Only Secondary Structure Workspaces")
        lines.append("")
        lines.append(
            "这些 workspace 当前没有可用的 AF2/SS 或 MSA 对照，因此只作为 ESMFold 覆盖范围扩展结果列出。"
        )
        lines.append("")
        lines.append(
            "| Workspace | Prepared | ESMFold Eval | Q3 Exact | Q5 Exact | Q8 Exact | Q8 Fuzzy | Q8 SOV | Q8 MCC | Q8 Qinf | Q8 Qseg |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in esmfold_only:
            q3 = _secondary_block(row, "esmfold", "q3")
            q5 = _secondary_block(row, "esmfold", "q5")
            q8 = _secondary_block(row, "esmfold", "q8")
            lines.append(
                "| "
                f"`{row['workspace']}` | "
                f"{_format_int(row.get('prepared_targets'))} | "
                f"{_format_int(q8.get('eval_targets'))} | "
                f"{_format_float(q3.get('exact'))} | "
                f"{_format_float(q5.get('exact'))} | "
                f"{_format_float(q8.get('exact'))} | "
                f"{_format_float(q8.get('fuzzy'))} | "
                f"{_format_float(q8.get('sov'))} | "
                f"{_format_float(q8.get('mcc'))} | "
                f"{_format_float(q8.get('qinf'))} | "
                f"{_format_float(q8.get('qseg'))} |"
            )
        lines.append("")
    return lines


def _render_secondary_structure_summary(
    workspaces: list[dict[str, Any]],
    msa_rows: list[dict[str, Any]],
    esmfold_rows: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("# Secondary Structure Prediction Summary")
    lines.append("")
    lines.append("## Metric Formulas")
    lines.append("")
    lines.append("以下公式仅在有效残基上计算；`N` 为有效残基数，真实标签为 `Y`，预测标签为 `Yhat`。")
    lines.append(
        "`Eval Targets` 是同时具有可比 DSSP 标注和预测标注的条目数；`Masked Low pLDDT = "
        "sum_i 1[pLDDT_i < tau]`，当前 `tau = 50`。"
    )
    lines.append("- `Exact = sum_i 1[Y_i = Yhat_i] / N`。")
    lines.append(
        "- `Fuzzy = (exact_count + boundary_shift_count) / N`。对于非严格匹配的残基，若在其有效的"
        "`+/-1` 窗口内真实状态出现在预测窗口中，或预测状态出现在真实窗口中，则计为 boundary shift。"
    )
    lines.append(
        "- `SOV = sum_s ((minov_s + delta_s) / maxov_s) * |s| / sum_s |s|`，`s` 为真实二级结构片段，"
        "配对预测片段取最大重叠者，`delta_s = min(maxov_s-minov_s, minov_s, floor(|s|/2), floor(|p_s|/2))`。"
    )
    lines.append(
        "- 对每个状态作 one-vs-rest，`MCC_c = (TP_c*TN_c-FP_c*FN_c) / "
        "sqrt((TP_c+FP_c)(TP_c+FN_c)(TN_c+FP_c)(TN_c+FN_c))`；汇总 `MCC = sum_c support_c*MCC_c / sum_c support_c`。"
    )
    lines.append(
        "- `Qinf = I(Y;Yhat) / H(Y)`，其中 `I(Y;Yhat) = H(Y) + H(Yhat) - H(Y,Yhat)`，"
        "`H(Z) = -sum_z p(z) ln p(z)`；结果裁剪到 `[0, 1]`。"
    )
    lines.append(
        "- `Qseg = 1 - sum_(a,b) C_ab*D_ab / N`，其中 `C_ab` 是上下文状态 `a` 被预测为 `b` 的计数。"
        "`D_ab=0` 表示状态一致；若真实和预测跨二级结构组且各自上下文均指向对方，则记为边界错位 `0.25`；"
        "其余错配记为 `1`。"
    )
    lines.append(
        "- 类级指标：`Accuracy_c=(TP_c+TN_c)/N`，`Precision_c=TP_c/(TP_c+FP_c)`，"
        "`Recall_c=TP_c/(TP_c+FN_c)`，`F1_c=2*Precision_c*Recall_c/(Precision_c+Recall_c)`。"
    )
    lines.append("- 表中 `Delta` 一律为对应方法指标减去 AF2/SS 指标。")
    lines.append("")
    lines.append(
        "口径说明：`Snapshot` 到 `CASP Baseline vs Fuller` 为 AF2 / single-sequence benchmark 基线；"
        "后续 MSA 和 ESMFold 段落来自对应 runs 目录下的已完成汇总。"
    )
    lines.append("")
    lines.append("## Snapshot")
    lines.append("")
    lines.append(
        "| Workspace | Prepared Targets | Q3 Exact | Q5 Exact | Q8 Exact | Q3 MCC | Q3 Qinf | Q3 Qseg |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for entry in workspaces:
        lines.append(
            "| "
            f"`{entry['workspace']}` | "
            f"{_format_int(entry['prepared_targets'])} | "
            f"{_format_float(entry['secondary_structure']['q3'].get('exact_accuracy'))} | "
            f"{_format_float(entry['secondary_structure']['q5'].get('exact_accuracy'))} | "
            f"{_format_float(entry['secondary_structure']['q8'].get('exact_accuracy'))} | "
            f"{_format_float(entry['secondary_structure']['q3'].get('mcc'))} | "
            f"{_format_float(entry['secondary_structure']['q3'].get('qinf'))} | "
            f"{_format_float(entry['secondary_structure']['q3'].get('qseg'))} |"
        )

    for scheme in SCHEMES:
        lines.append("")
        lines.append(f"## {scheme.upper()} Across Benchmarks")
        lines.append("")
        lines.append(
            "| Workspace | Eval Targets | Valid Residues | Exact | Fuzzy | SOV | MCC | Qinf | Qseg | Masked Low pLDDT |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for entry in workspaces:
            block = entry["secondary_structure"][scheme]
            lines.append(
                "| "
                f"`{entry['workspace']}` | "
                f"{_format_int(block.get('total_targets_evaluated'))} | "
                f"{_format_int(block.get('total_valid_residues'))} | "
                f"{_format_float(block.get('exact_accuracy'))} | "
                f"{_format_float(block.get('fuzzy_accuracy'))} | "
                f"{_format_float(block.get('global_sov'))} | "
                f"{_format_float(block.get('mcc'))} | "
                f"{_format_float(block.get('qinf'))} | "
                f"{_format_float(block.get('qseg'))} | "
                f"{_format_int(block.get('masked_low_plddt_residues'))} |"
            )

    lines.append("")
    lines.append("## Per-Class Metrics Across Benchmarks")
    for scheme in SCHEMES:
        lines.append("")
        lines.append(f"### {scheme.upper()} Class Metrics")
        lines.append("")
        lines.append(
            "| Workspace | State | Support | Predicted | Accuracy | Precision | Recall | F1 | MCC |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for entry in workspaces:
            for row in entry["secondary_structure"][scheme].get("class_metrics", []):
                lines.append(
                    "| "
                    f"`{entry['workspace']}` | "
                    f"{row.get('state')} | "
                    f"{_format_int(row.get('support'))} | "
                    f"{_format_int(row.get('predicted_count'))} | "
                    f"{_format_float(row.get('accuracy'))} | "
                    f"{_format_float(row.get('precision'))} | "
                    f"{_format_float(row.get('recall'))} | "
                    f"{_format_float(row.get('f1'))} | "
                    f"{_format_float(row.get('mcc'))} |"
                )

    lines.append("")
    lines.append("## CASP Baseline vs Fuller")
    lines.append("")
    lines.append(
        "| CASP | Scheme | Baseline Eval | Fuller Eval | Baseline Exact | Fuller Exact | Baseline Fuzzy | Fuller Fuzzy | Baseline SOV | Fuller SOV | Baseline MCC | Fuller MCC | Baseline Qinf | Fuller Qinf | Baseline Qseg | Fuller Qseg |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    by_name = _summaries_by_name(workspaces)
    for label, baseline_name, fuller_name in CASP_PAIRS:
        for scheme in SCHEMES:
            baseline = by_name[baseline_name]["secondary_structure"][scheme]
            fuller = by_name[fuller_name]["secondary_structure"][scheme]
            lines.append(
                "| "
                f"{label} | {scheme.upper()} | "
                f"{_format_int(baseline.get('total_targets_evaluated'))} | "
                f"{_format_int(fuller.get('total_targets_evaluated'))} | "
                f"{_format_float(baseline.get('exact_accuracy'))} | "
                f"{_format_float(fuller.get('exact_accuracy'))} | "
                f"{_format_float(baseline.get('fuzzy_accuracy'))} | "
                f"{_format_float(fuller.get('fuzzy_accuracy'))} | "
                f"{_format_float(baseline.get('global_sov'))} | "
                f"{_format_float(fuller.get('global_sov'))} | "
                f"{_format_float(baseline.get('mcc'))} | "
                f"{_format_float(fuller.get('mcc'))} | "
                f"{_format_float(baseline.get('qinf'))} | "
                f"{_format_float(fuller.get('qinf'))} | "
                f"{_format_float(baseline.get('qseg'))} | "
                f"{_format_float(fuller.get('qseg'))} |"
            )
    lines.append("")
    lines.extend(_render_three_way_secondary_analysis(esmfold_rows))
    lines.extend(_render_msa_secondary_comparison(msa_rows))
    lines.extend(_render_esmfold_secondary_comparison(esmfold_rows))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--benchmarks-root", default="benchmarks")
    parser.add_argument("--output-dir", default="benchmark_summary_files")
    parser.add_argument("--contact-file", default="contact_prediction_summary.md")
    parser.add_argument("--ss-file", default="secondary_structure_prediction_summary.md")
    parser.add_argument("--contact-xlsx", default="contact_prediction_summary.xlsx")
    parser.add_argument("--ss-xlsx", default="secondary_structure_prediction_summary.xlsx")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    benchmarks_root = root / args.benchmarks_root
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    workspaces = [
        _workspace_summary(benchmarks_root / workspace_name)
        for workspace_name in WORKSPACE_ORDER
        if (benchmarks_root / workspace_name).exists()
    ]
    msa_rows = _load_json_list(root / "msa_runs" / "reports" / "msa_vs_single_sequence_summary.json")
    esmfold_rows = _load_json_list(
        root / "esmfold_runs" / "reports" / "esmfold_vs_single_sequence_summary.json"
    )

    contact_path = output_dir / args.contact_file
    ss_path = output_dir / args.ss_file
    contact_path.write_text(
        _render_contact_summary(workspaces, msa_rows, esmfold_rows),
        encoding="utf-8",
    )
    ss_path.write_text(
        _render_secondary_structure_summary(workspaces, msa_rows, esmfold_rows),
        encoding="utf-8",
    )
    contact_xlsx_path = output_dir / args.contact_xlsx
    ss_xlsx_path = output_dir / args.ss_xlsx
    _write_xlsx(contact_xlsx_path, contact_path.read_text(encoding="utf-8"))
    _write_xlsx(ss_xlsx_path, ss_path.read_text(encoding="utf-8"))
    print(f"Wrote {contact_path}")
    print(f"Wrote {ss_path}")
    print(f"Wrote {contact_xlsx_path}")
    print(f"Wrote {ss_xlsx_path}")


if __name__ == "__main__":
    main()
