"""Round-2 homolog ceiling analysis.

The module consumes a canonical aligned-pair TSV.  It intentionally keeps
alignment generation outside the statistics layer so sequence- and
structure-alignment ceilings can be compared on exactly the same pairs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import Q3_STATES, Q5_STATES, Q8_STATES
from .secondary_metrics import qseg_score
from .sov import compute_sov

SCHEMES = ("q3", "q5", "q8")
IDENTITY_BINS = (0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100.0001)
IDENTITY_CUTOFFS = (30, 50, 70, 90)


def _text(value: Any) -> str:
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)


def _column(row: pd.Series, names: tuple[str, ...]) -> str:
    for name in names:
        if name in row and _text(row[name]):
            return _text(row[name])
    return ""


def _aligned_values(row: pd.Series, scheme: str) -> tuple[str, str, str, str]:
    query_seq = _column(row, ("query_sequence", "query_aligned"))
    reference_seq = _column(row, ("reference_sequence", "reference_aligned"))
    query_labels = _column(row, (f"query_{scheme}", "query_labels"))
    reference_labels = _column(row, (f"reference_{scheme}", "reference_labels"))
    if not (query_seq and reference_seq and query_labels and reference_labels):
        raise ValueError("pair row is missing aligned sequences or secondary-structure labels")
    lengths = {len(query_seq), len(reference_seq), len(query_labels), len(reference_labels)}
    if len(lengths) != 1:
        raise ValueError("aligned sequence and label columns must have the same length")
    keep = [i for i, (qa, ra, ql, rl) in enumerate(zip(query_seq, reference_seq, query_labels, reference_labels)) if qa != "-" and ra != "-" and ql != "-" and rl != "-"]
    return "".join(query_seq[i] for i in keep), "".join(reference_seq[i] for i in keep), "".join(query_labels[i] for i in keep), "".join(reference_labels[i] for i in keep)


def _identity(query: str, reference: str) -> float:
    return float(np.mean(np.asarray(list(query)) == np.asarray(list(reference)))) * 100.0 if query else float("nan")


def _metrics(query: str, reference: str, scheme: str) -> tuple[float, float, float]:
    states = {"q3": Q3_STATES, "q5": Q5_STATES, "q8": Q8_STATES}[scheme]
    exact = float(np.mean(np.asarray(list(query)) == np.asarray(list(reference)))) if query else float("nan")
    sov = float(compute_sov(list(query), list(reference), states=states)["overall"]) if query else float("nan")
    qseg = float(qseg_score(list(query), list(reference), [True] * len(query), states=states)["qseg"]) if query else float("nan")
    return exact, sov, qseg


def _bin(identity: float) -> str:
    if not math.isfinite(identity):
        return "unknown"
    for low, high in zip(IDENTITY_BINS[:-1], IDENTITY_BINS[1:]):
        if low <= identity < high:
            return f"{int(low)}-{int(min(high, 100))}%"
    return "unknown"


def load_pair_metrics(pair_path: Path) -> pd.DataFrame:
    pairs = pd.read_csv(pair_path, sep="\t", dtype=str).fillna("")
    required = {"pair_id", "query_id", "reference_id", "alignment_type", "query_sequence", "reference_sequence"}
    missing = sorted(required - set(pairs.columns))
    if missing:
        raise ValueError(f"pair TSV missing required columns: {', '.join(missing)}")
    records: list[dict[str, Any]] = []
    for _, row in pairs.iterrows():
        for scheme in SCHEMES:
            query, reference, query_labels, reference_labels = _aligned_values(row, scheme)
            exact, sov, qseg = _metrics(query_labels, reference_labels, scheme)
            raw_identity = _text(row.get("sequence_identity", ""))
            identity = float(raw_identity) if raw_identity else _identity(query, reference)
            raw_coverage = _text(row.get("alignment_coverage", ""))
            coverage = float(raw_coverage) if raw_coverage else (len(query) / max(1, min(len(query.replace("-", "")), len(reference.replace("-", "")))))
            raw_query = _column(row, ("query_sequence", "query_aligned"))
            raw_reference = _column(row, ("reference_sequence", "reference_aligned"))
            gap_fraction = float(sum(a == "-" or b == "-" for a, b in zip(raw_query, raw_reference)) / max(1, len(raw_query)))
            records.append({"pair_id": row["pair_id"], "dataset": _text(row.get("dataset", "unknown")), "family_id": _text(row.get("family_id", "unknown")) or "unknown", "superfamily_id": _text(row.get("superfamily_id", "unknown")) or "unknown", "fold_id": _text(row.get("fold_id", "unknown")) or "unknown", "class_id": _text(row.get("class_id", "unknown")) or "unknown", "query_id": row["query_id"], "reference_id": row["reference_id"], "alignment_type": row["alignment_type"], "scheme": scheme, "sequence_identity": identity, "alignment_coverage": coverage, "gap_fraction": gap_fraction, "aligned_residues": len(query_labels), "exact": exact, "sov": sov, "qseg": qseg})
    return pd.DataFrame(records)


def _weighted(group: pd.DataFrame, metric: str) -> float:
    values = pd.to_numeric(group[metric], errors="coerce")
    weights = pd.to_numeric(group["aligned_residues"], errors="coerce").fillna(0)
    valid = values.notna() & weights.gt(0)
    return float(np.average(values[valid], weights=weights[valid])) if valid.any() else float("nan")


def _bootstrap_family(group: pd.DataFrame, metric: str, repetitions: int, seed: int) -> tuple[float, float, float, str]:
    unit = "family" if group["family_id"].astype(str).ne("unknown").any() else "pair"
    key = "family_id" if unit == "family" else "pair_id"
    units = group[key].drop_duplicates().tolist()
    if not units:
        return float("nan"), float("nan"), float("nan"), unit
    rng = np.random.default_rng(seed)
    estimate = _weighted(group, metric)
    values = []
    for _ in range(repetitions):
        sampled = rng.choice(units, size=len(units), replace=True)
        sample = pd.concat([group[group[key] == unit] for unit in sampled], ignore_index=True)
        values.append(_weighted(sample, metric))
    return estimate, float(np.nanquantile(values, 0.025)), float(np.nanquantile(values, 0.975)), unit


def run_round2(pair_path: Path, output_dir: Path, bootstrap_repetitions: int = 1000, seed: int = 20260824) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = load_pair_metrics(pair_path)
    metrics_path = output_dir / "homolog_pair_metrics.tsv"
    metrics.to_csv(metrics_path, sep="\t", index=False)
    by_identity: list[dict[str, Any]] = []
    for (dataset, alignment_type, scheme, identity_bin), group in metrics.assign(identity_bin=metrics["sequence_identity"].map(_bin)).groupby(["dataset", "alignment_type", "scheme", "identity_bin"], dropna=False):
        by_identity.append({"dataset": dataset, "alignment_type": alignment_type, "scheme": scheme, "identity_bin": identity_bin, "n_pairs": int(group["pair_id"].nunique()), "n_families": int(group.loc[group["family_id"].ne("unknown"), "family_id"].nunique()), "aligned_residues": int(group["aligned_residues"].sum()), "target_macro_exact": float(group["exact"].mean()), "residue_weighted_exact": _weighted(group, "exact"), "target_macro_sov": float(group["sov"].mean()), "residue_weighted_sov": _weighted(group, "sov"), "target_macro_qseg": float(group["qseg"].mean()), "residue_weighted_qseg": _weighted(group, "qseg"), "mean_alignment_coverage": float(group["alignment_coverage"].mean()), "mean_gap_fraction": float(group["gap_fraction"].mean())})
    identity_path = output_dir / "ceiling_by_identity.tsv"
    pd.DataFrame(by_identity).to_csv(identity_path, sep="\t", index=False)
    cutoff_rows: list[dict[str, Any]] = []
    for (dataset, alignment_type, scheme), group in metrics.groupby(["dataset", "alignment_type", "scheme"], dropna=False):
        for cutoff in IDENTITY_CUTOFFS:
            subset = group[group["sequence_identity"] < cutoff]
            cutoff_rows.append({"dataset": dataset, "alignment_type": alignment_type, "scheme": scheme, "identity_cutoff": f"<{cutoff}%", "n_pairs": int(subset["pair_id"].nunique()), "n_families": int(subset.loc[subset["family_id"].ne("unknown"), "family_id"].nunique()), "residue_weighted_exact": _weighted(subset, "exact"), "residue_weighted_sov": _weighted(subset, "sov"), "residue_weighted_qseg": _weighted(subset, "qseg"), "mean_alignment_coverage": float(subset["alignment_coverage"].mean()) if not subset.empty else float("nan"), "mean_gap_fraction": float(subset["gap_fraction"].mean()) if not subset.empty else float("nan")})
    cutoff_path = output_dir / "ceiling_by_identity_cutoff.tsv"
    pd.DataFrame(cutoff_rows).to_csv(cutoff_path, sep="\t", index=False)
    by_family: list[dict[str, Any]] = []
    for (dataset, alignment_type, family_id, scheme), group in metrics.groupby(["dataset", "alignment_type", "family_id", "scheme"], dropna=False):
        by_family.append({"dataset": dataset, "alignment_type": alignment_type, "family_id": family_id, "scheme": scheme, "n_pairs": int(group["pair_id"].nunique()), "aligned_residues": int(group["aligned_residues"].sum()), "exact": _weighted(group, "exact"), "sov": _weighted(group, "sov")})
    family_path = output_dir / "ceiling_by_family.tsv"
    pd.DataFrame(by_family).to_csv(family_path, sep="\t", index=False)
    ci_rows: list[dict[str, Any]] = []
    for keys, group in metrics.groupby(["dataset", "alignment_type", "scheme"], dropna=False):
        dataset, alignment_type, scheme = keys
        for metric in ("exact", "sov"):
            estimate, low, high, unit = _bootstrap_family(group, metric, bootstrap_repetitions, seed)
            ci_rows.append({"dataset": dataset, "alignment_type": alignment_type, "scheme": scheme, "metric": metric, "estimate": estimate, "ci_low": low, "ci_high": high, "bootstrap_unit": unit, "n_pairs": int(group["pair_id"].nunique()), "n_families": int(group.loc[group["family_id"].ne("unknown"), "family_id"].nunique())})
    ci_path = output_dir / "ceiling_bootstrap_ci.tsv"
    pd.DataFrame(ci_rows).to_csv(ci_path, sep="\t", index=False)
    metadata_path = output_dir / "round2_run_metadata.json"
    metadata_path.write_text(json.dumps({"version": 2, "pair_input": str(pair_path), "seed": seed, "bootstrap_repetitions": bootstrap_repetitions, "schemes": list(SCHEMES), "identity_bins": [f"{IDENTITY_BINS[i]}-{IDENTITY_BINS[i + 1]}" for i in range(len(IDENTITY_BINS) - 1)], "identity_cutoffs": list(IDENTITY_CUTOFFS), "bootstrap_preference": "family_then_pair_fallback"}, indent=2) + "\n", encoding="utf-8")
    summary_path = output_dir / "round2_summary.md"
    summary_path.write_text("# Round-2 Homolog Ceiling Summary\n\nInput is a canonical aligned-pair TSV. Sequence- and structure-alignment ceilings are reported separately. Family bootstrap is used when `family_id` is available; otherwise the unit falls back to pair.\n\nOutputs: `homolog_pair_metrics.tsv`, `ceiling_by_identity.tsv`, `ceiling_by_identity_cutoff.tsv`, `ceiling_by_family.tsv`, `ceiling_bootstrap_ci.tsv`.\n", encoding="utf-8")
    return {"pair_metrics": str(metrics_path), "by_identity": str(identity_path), "by_family": str(family_path), "bootstrap": str(ci_path), "metadata": str(metadata_path), "summary": str(summary_path)}
