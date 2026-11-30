from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _load_run_summary(workspace: Path) -> dict:
    metrics_path = workspace / "outputs" / "phase5" / "reports" / "metrics.json"
    targets_path = workspace / "outputs" / "phase1" / "nonredundant_targets.tsv"
    summary = {
        "workspace": str(workspace),
        "exists": workspace.exists(),
        "prepared_targets": None,
        "schemes": {},
    }
    if targets_path.exists():
        df = pd.read_csv(targets_path, sep="\t")
        summary["prepared_targets"] = int(len(df))
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        for scheme in ("q3", "q5", "q8"):
            block = metrics[scheme]
            summary["schemes"][scheme] = {
                "evaluated_targets": int(block["total_targets_evaluated"]),
                "valid_residues": int(block["total_valid_residues"]),
                "exact_accuracy": float(block[f"exact_{scheme}_accuracy"]),
                "fuzzy_accuracy": float(block[f"fuzzy_boundary_{scheme}_accuracy"]),
                "global_sov": float(block[f"global_sov_{scheme}"]),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=[
            "casp13_run:casp13_full_run:CASP13",
            "casp14_run:casp14_full_run:CASP14",
            "casp15_run:casp15_run:CASP15",
        ],
        help="Pairs in the form baseline:fuller:label",
    )
    parser.add_argument(
        "--md-out",
        default="outputs/reports/casp_run_comparison.md",
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    rows: list[str] = []
    rows.append("# CASP Run Comparison")
    rows.append("")

    for pair in args.pairs:
        baseline_name, fuller_name, label = pair.split(":", 2)
        baseline = _load_run_summary(root / "benchmarks" / baseline_name)
        fuller = _load_run_summary(root / "benchmarks" / fuller_name)

        rows.append(f"## {label}")
        rows.append("")
        rows.append(
            f"- Baseline workspace: `{baseline_name}`; prepared targets: `{baseline['prepared_targets']}`"
        )
        rows.append(
            f"- Fuller workspace: `{fuller_name}`; prepared targets: `{fuller['prepared_targets']}`"
        )
        rows.append("")
        rows.append("| Scheme | Baseline eval targets | Fuller eval targets | Baseline exact | Fuller exact | Baseline fuzzy | Fuller fuzzy | Baseline SOV | Fuller SOV |")
        rows.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for scheme in ("q3", "q5", "q8"):
            base = baseline["schemes"].get(scheme)
            full = fuller["schemes"].get(scheme)
            if base is None or full is None:
                rows.append(f"| {scheme} | - | - | - | - | - | - | - | - |")
                continue
            rows.append(
                f"| {scheme} | {base['evaluated_targets']} | {full['evaluated_targets']} | "
                f"{base['exact_accuracy']:.4f} | {full['exact_accuracy']:.4f} | "
                f"{base['fuzzy_accuracy']:.4f} | {full['fuzzy_accuracy']:.4f} | "
                f"{base['global_sov']:.4f} | {full['global_sov']:.4f} |"
            )
        rows.append("")

    out_path = root / args.md_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(rows), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
