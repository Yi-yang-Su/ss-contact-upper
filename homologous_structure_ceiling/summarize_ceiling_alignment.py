#!/usr/bin/env python3
"""Join model target metrics to homologous-structure ceiling identity bins."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def num(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def identity_bin(value: float) -> str:
    """Use the same percent identity bins as run_experiment.py."""
    if value != value:
        return "unknown"
    bins = (0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100.0001)
    for low, high in zip(bins[:-1], bins[1:]):
        if low <= value < high:
            return f"{int(low)}-{int(min(high, 100))}%"
    return "unknown"


def family_bootstrap(rows: list[dict[str, object]], metric: str, repetitions: int, seed: int) -> tuple[float, float, float, int, int]:
    by_family: dict[str, list[float]] = defaultdict(list)
    n_values = 0
    for row in rows:
        value = num(row.get(metric))
        if value != value:
            continue
        family = str(row.get("family_id", "unknown") or "unknown")
        by_family[family].append(value)
        n_values += 1
    family_values = np.asarray([np.mean(values) for values in by_family.values()], dtype=float)
    if family_values.size == 0:
        return float("nan"), float("nan"), float("nan"), n_values, 0
    digest = int(hashlib.sha1(metric.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed + digest)
    samples = rng.choice(family_values, size=(repetitions, family_values.size), replace=True).mean(axis=1)
    return float(family_values.mean()), float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975)), n_values, int(family_values.size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-target-metrics", type=Path, required=True)
    parser.add_argument("--subset-tsv", type=Path, required=True)
    parser.add_argument("--ceiling-pair-metrics", type=Path, required=True)
    parser.add_argument("--ceiling-bootstrap", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260912)
    args = parser.parse_args()
    subset = {row.get("target_id", ""): row for row in read(args.subset_tsv)}
    models = read(args.model_target_metrics)
    ceiling = read(args.ceiling_pair_metrics)
    # A target's nearest homolog identity is the maximum sequence identity of
    # any pair in which it occurs. This is descriptive, not a leakage proof.
    nearest: dict[str, float] = defaultdict(float)
    for row in ceiling:
        identity = num(row.get("sequence_identity"))
        if identity != identity:
            continue
        for key in (row.get("query_id", ""), row.get("reference_id", "")):
            nearest[key] = max(nearest[key], identity)
    joined: list[dict[str, object]] = []
    for row in models:
        target = row.get("target_id", "")
        meta = subset.get(target, {})
        identity = nearest.get(target, float("nan"))
        joined.append({**row, "family_id": meta.get("family_id", ""), "nearest_homolog_identity": identity, "identity_bin": identity_bin(identity)})
    write(args.output_dir / "model_ceiling_joined.tsv", joined)

    # Produce one tidy comparison table. Both model targets and ceiling pairs
    # are reduced to family means before resampling, so the CI unit and identity
    # bins are genuinely aligned. The raw target-level paired CIs remain in the
    # model-grid summary and are intentionally not substituted here.
    metric_map = {
        "q3_exact": "q3_exact",
        "q5_exact": "q5_exact",
        "q8_exact": "q8_exact",
        "contact_f1": "all_contact_f1",
        "contact_mcc": "all_contact_mcc",
        "long_contact_f1": "long_contact_f1",
        "long_contact_mcc": "long_contact_mcc",
        "top_l10_precision": "all_top_l10_precision",
        "long_top_l10_precision": "long_top_l10_precision",
    }
    rows: list[dict[str, object]] = []
    model_groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in joined:
        model_groups[(str(row.get("condition", "")), str(row.get("identity_bin", "unknown")))].append(row)
    for (condition, bin_name), members in sorted(model_groups.items()):
        for model_metric, canonical_metric in metric_map.items():
            mean, low, high, n_values, n_families = family_bootstrap(members, model_metric, args.bootstrap, args.seed)
            rows.append({"source": "model", "condition": condition, "pair_kind": "", "alignment_method": "", "identity_bin": bin_name, "metric": canonical_metric, "n_observations": n_values, "n_families": n_families, "mean": mean, "ci_low": low, "ci_high": high, "bootstrap_unit": "family"})

    ceiling_groups: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in ceiling:
        ceiling_groups[(str(row.get("pair_kind", "")), str(row.get("alignment_method", "")), str(row.get("identity_bin", "unknown")))].append(row)
    for (pair_kind, alignment_method, bin_name), members in sorted(ceiling_groups.items()):
        for canonical_metric in metric_map.values():
            mean, low, high, n_values, n_families = family_bootstrap(members, canonical_metric, args.bootstrap, args.seed)
            rows.append({"source": "ceiling", "condition": "", "pair_kind": pair_kind, "alignment_method": alignment_method, "identity_bin": bin_name, "metric": canonical_metric, "n_observations": n_values, "n_families": n_families, "mean": mean, "ci_low": low, "ci_high": high, "bootstrap_unit": "family"})
    write(args.output_dir / "model_vs_ceiling_by_identity.tsv", rows)
    write(args.output_dir / "ceiling_bootstrap_reference.tsv", read(args.ceiling_bootstrap))
    (args.output_dir / "alignment_metadata.json").write_text(json.dumps({"identity_definition": "maximum sequence identity in the sampled homologous pair table, in percent", "identity_bins": "0-10,10-15,15-20,20-25,25-30,30-35,35-40,40-45,45-50,50-60,60-70,70-80,80-90,90-100%", "contact_definition": "same Phase-5/ceiling convention: Cbeta (Calpha for Gly) <=8A, sequence separation >=6; short 6-11, medium 12-23, long >=24", "bootstrap_unit": "family for both model and ceiling rows", "bootstrap_repetitions": args.bootstrap, "caveat": "Model values are target observations whereas ceiling values are directional homolog-pair observations; both are first averaged within family before bootstrap."}, indent=2) + "\n", encoding="utf-8")


def _group(rows: list[dict[str, object]], key: str) -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        result[str(row.get(key, "unknown") or "unknown")].append(row)
    return result


if __name__ == "__main__":
    main()
