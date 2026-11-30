from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


SCHEMES = ("q3", "q5", "q8")
SECONDARY_METRICS = (
    ("exact", "Exact"),
    ("fuzzy", "Fuzzy"),
    ("sov", "SOV"),
    ("mcc", "MCC"),
    ("qinf", "Qinf"),
    ("qseg", "Qseg"),
)
CONTACT_METRICS = (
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


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def _average(values: list[Any]) -> float | None:
    present = [_as_float(value) for value in values]
    present = [value for value in present if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _fmt_int(value: Any) -> str:
    return "-" if value is None else str(value)


def _fmt_float(value: Any) -> str:
    number = _as_float(value)
    return "-" if number is None else f"{number:.4f}"


def _fmt_delta(value: Any) -> str:
    number = _as_float(value)
    return "-" if number is None else f"{number:+.4f}"


def _delta(new: Any, old: Any) -> float | None:
    new_value = _as_float(new)
    old_value = _as_float(old)
    if new_value is None or old_value is None:
        return None
    return new_value - old_value


def _secondary(row: dict[str, Any], method: str, scheme: str) -> dict[str, Any]:
    return row.get(method, {}).get("secondary", {}).get(scheme, {}) or {}


def _contact(row: dict[str, Any], method: str) -> dict[str, Any]:
    return row.get(method, {}).get("contact", {}) or {}


def _secondary_value(row: dict[str, Any], method: str, scheme: str, metric: str) -> float | None:
    return _as_float(_secondary(row, method, scheme).get(metric))


def _contact_value(row: dict[str, Any], method: str, metric: str) -> float | None:
    return _as_float(_contact(row, method).get(metric))


def _has_secondary_pair(row: dict[str, Any]) -> bool:
    return any(
        _secondary_value(row, method, scheme, "exact") is not None
        for method in ("msa", "esmfold")
        for scheme in SCHEMES
    ) and all(
        any(_secondary_value(row, method, scheme, "exact") is not None for scheme in SCHEMES)
        for method in ("msa", "esmfold")
    )


def _has_contact_pair(row: dict[str, Any]) -> bool:
    return _contact_value(row, "msa", "recall") is not None and _contact_value(row, "esmfold", "recall") is not None


def _winner(msa_value: Any, esm_value: Any) -> str:
    msa = _as_float(msa_value)
    esm = _as_float(esm_value)
    if msa is None or esm is None:
        return "-"
    if abs(msa - esm) <= 1e-12:
        return "Tie"
    return "MSA" if msa > esm else "ESMFold"


def _winner_counts(rows: list[dict[str, Any]], value_fn: Any) -> dict[str, int]:
    counts = {"msa": 0, "esmfold": 0, "ties": 0}
    for row in rows:
        msa_value = _as_float(value_fn(row, "msa"))
        esm_value = _as_float(value_fn(row, "esmfold"))
        if msa_value is None or esm_value is None:
            continue
        if abs(msa_value - esm_value) <= 1e-12:
            counts["ties"] += 1
        elif msa_value > esm_value:
            counts["msa"] += 1
        else:
            counts["esmfold"] += 1
    return counts


def _winner_text(counts: dict[str, int]) -> str:
    parts: list[str] = []
    if counts.get("msa"):
        parts.append(f"MSA {counts['msa']}")
    if counts.get("esmfold"):
        parts.append(f"ESMFold {counts['esmfold']}")
    if counts.get("ties"):
        parts.append(f"Tie {counts['ties']}")
    return ", ".join(parts) if parts else "-"


def _secondary_macro(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for scheme in SCHEMES:
        for metric, label in SECONDARY_METRICS:
            msa_mean = _average([_secondary_value(row, "msa", scheme, metric) for row in rows])
            esm_mean = _average([_secondary_value(row, "esmfold", scheme, metric) for row in rows])
            counts = _winner_counts(rows, lambda row, method, s=scheme, m=metric: _secondary_value(row, method, s, m))
            output.append(
                {
                    "scheme": scheme,
                    "metric": metric,
                    "metric_label": label,
                    "msa": msa_mean,
                    "esmfold": esm_mean,
                    "esmfold_minus_msa": _delta(esm_mean, msa_mean),
                    "workspace_winners": counts,
                }
            )
    return output


def _contact_macro(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for metric, label in CONTACT_METRICS:
        msa_mean = _average([_contact_value(row, "msa", metric) for row in rows])
        esm_mean = _average([_contact_value(row, "esmfold", metric) for row in rows])
        counts = _winner_counts(rows, lambda row, method, m=metric: _contact_value(row, method, m))
        output.append(
            {
                "metric": metric,
                "metric_label": label,
                "msa": msa_mean,
                "esmfold": esm_mean,
                "esmfold_minus_msa": _delta(esm_mean, msa_mean),
                "workspace_winners": counts,
            }
        )
    return output


def _render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# MSA vs ESMFold Summary",
        "",
        "该文件专门比较 MSA ColabFold 与 ESMFold；只纳入两侧都有对应 metrics 的 workspace。",
        "",
        "## Coverage",
        "",
        "| Metric Family | Shared Workspaces |",
        "|---|---:|",
        f"| Secondary Structure | {len(summary['secondary_shared_workspaces'])} |",
        f"| Contact | {len(summary['contact_shared_workspaces'])} |",
        "",
        "## Secondary Macro Averages",
        "",
        "| Scheme | Metric | MSA | ESMFold | ESM-MSA | Workspace Winners |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in summary["secondary_macro"]:
        lines.append(
            "| "
            f"{row['scheme'].upper()} | "
            f"{row['metric_label']} | "
            f"{_fmt_float(row['msa'])} | "
            f"{_fmt_float(row['esmfold'])} | "
            f"{_fmt_delta(row['esmfold_minus_msa'])} | "
            f"{_winner_text(row['workspace_winners'])} |"
        )

    lines.extend(
        [
            "",
            "## Secondary Workspace Detail",
            "",
            "| Workspace | Scheme | MSA Exact | ESM Exact | Best Exact | MSA SOV | ESM SOV | Best SOV | MSA MCC | ESM MCC | Best MCC | MSA Qinf | ESM Qinf | Best Qinf | MSA Qseg | ESM Qseg | Best Qseg |",
            "|---|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---|",
        ]
    )
    for row in summary["secondary_rows"]:
        for scheme in SCHEMES:
            msa = _secondary(row, "msa", scheme)
            esm = _secondary(row, "esmfold", scheme)
            lines.append(
                "| "
                f"`{row['workspace']}` | {scheme.upper()} | "
                f"{_fmt_float(msa.get('exact'))} | "
                f"{_fmt_float(esm.get('exact'))} | "
                f"{_winner(msa.get('exact'), esm.get('exact'))} | "
                f"{_fmt_float(msa.get('sov'))} | "
                f"{_fmt_float(esm.get('sov'))} | "
                f"{_winner(msa.get('sov'), esm.get('sov'))} | "
                f"{_fmt_float(msa.get('mcc'))} | "
                f"{_fmt_float(esm.get('mcc'))} | "
                f"{_winner(msa.get('mcc'), esm.get('mcc'))} | "
                f"{_fmt_float(msa.get('qinf'))} | "
                f"{_fmt_float(esm.get('qinf'))} | "
                f"{_winner(msa.get('qinf'), esm.get('qinf'))} | "
                f"{_fmt_float(msa.get('qseg'))} | "
                f"{_fmt_float(esm.get('qseg'))} | "
                f"{_winner(msa.get('qseg'), esm.get('qseg'))} |"
            )

    lines.extend(
        [
            "",
            "## Contact Macro Averages",
            "",
            "| Metric | MSA | ESMFold | ESM-MSA | Workspace Winners |",
            "|---|---:|---:|---:|---|",
        ]
    )
    for row in summary["contact_macro"]:
        lines.append(
            "| "
            f"{row['metric_label']} | "
            f"{_fmt_float(row['msa'])} | "
            f"{_fmt_float(row['esmfold'])} | "
            f"{_fmt_delta(row['esmfold_minus_msa'])} | "
            f"{_winner_text(row['workspace_winners'])} |"
        )

    lines.extend(
        [
            "",
            "## Contact Workspace Detail",
            "",
            "| Workspace | MSA Recall | ESM Recall | Best Recall | MSA Precision | ESM Precision | Best Precision | MSA MCC | ESM MCC | Best MCC | MSA Qinf | ESM Qinf | Best Qinf | MSA Top-L/10 | ESM Top-L/10 | Best Top-L/10 |",
            "|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---|",
        ]
    )
    for row in summary["contact_rows"]:
        msa = _contact(row, "msa")
        esm = _contact(row, "esmfold")
        lines.append(
            "| "
            f"`{row['workspace']}` | "
            f"{_fmt_float(msa.get('recall'))} | "
            f"{_fmt_float(esm.get('recall'))} | "
            f"{_winner(msa.get('recall'), esm.get('recall'))} | "
            f"{_fmt_float(msa.get('precision'))} | "
            f"{_fmt_float(esm.get('precision'))} | "
            f"{_winner(msa.get('precision'), esm.get('precision'))} | "
            f"{_fmt_float(msa.get('mcc'))} | "
            f"{_fmt_float(esm.get('mcc'))} | "
            f"{_winner(msa.get('mcc'), esm.get('mcc'))} | "
            f"{_fmt_float(msa.get('qinf'))} | "
            f"{_fmt_float(esm.get('qinf'))} | "
            f"{_winner(msa.get('qinf'), esm.get('qinf'))} | "
            f"{_fmt_float(msa.get('top_l10'))} | "
            f"{_fmt_float(esm.get('top_l10'))} | "
            f"{_winner(msa.get('top_l10'), esm.get('top_l10'))} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    secondary_rows = [row for row in rows if _has_secondary_pair(row)]
    contact_rows = [row for row in rows if _has_contact_pair(row)]
    return {
        "source": "esmfold_vs_single_sequence_summary.json",
        "secondary_shared_workspaces": [row["workspace"] for row in secondary_rows],
        "contact_shared_workspaces": [row["workspace"] for row in contact_rows],
        "secondary_macro": _secondary_macro(secondary_rows),
        "contact_macro": _contact_macro(contact_rows),
        "secondary_rows": secondary_rows,
        "contact_rows": contact_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default="./research")
    parser.add_argument("--esmfold-summary-json", default=None)
    parser.add_argument("--md-out", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    source_json = (
        Path(args.esmfold_summary_json).resolve()
        if args.esmfold_summary_json
        else project_root / "esmfold_runs" / "reports" / "esmfold_vs_single_sequence_summary.json"
    )
    md_out = (
        Path(args.md_out).resolve()
        if args.md_out
        else project_root / "outputs" / "reports" / "msa_vs_esmfold_summary.md"
    )
    json_out = (
        Path(args.json_out).resolve()
        if args.json_out
        else project_root / "outputs" / "reports" / "msa_vs_esmfold_summary.json"
    )

    rows = _load_json_list(source_json)
    summary = build_summary(rows)
    summary["source_file"] = str(source_json)

    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(_render_markdown(summary), encoding="utf-8")
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {md_out}")
    print(f"Wrote {json_out}")


if __name__ == "__main__":
    main()
