from __future__ import annotations

import heapq
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio.PDB.Polypeptide import is_aa

from .constants import DSSP_TO_Q8, Q8_TO_Q3, Q8_TO_Q5, STATE_SETS
from .paths import ProjectPaths
from .phase3 import _get_chain, _load_benchmark_truth_models, _normalize_chain_id, _parse_structure
from .secondary_metrics import (
    binary_information_index_from_counts,
    binary_mcc_from_counts,
    information_index_from_confusion,
    mcc_per_state_from_confusion,
    mcc_summary_from_confusion,
    qseg_context_state_labels,
    qseg_counts,
    qseg_distortion_matrix,
    qseg_from_counts,
    weighted_mean,
)
from .sov import compute_sov


CONTACT_RANGE_DEFINITIONS: tuple[tuple[str, int, int | None], ...] = (
    ("short", 6, 12),
    ("medium", 12, 24),
    ("long", 24, None),
)
CONTACT_RANGE_NAMES = ("all", *[name for name, _, _ in CONTACT_RANGE_DEFINITIONS])
CONTACT_TOP_METRIC_ORDER = ("top_l10", "top_l5", "top_l2", "top_l")
CONTACT_TOP_METRIC_REPORT_ORDER = ("top_l", "top_l2", "top_l5", "top_l10")


def compute_confusion_matrix(
    y_true: list[str],
    y_pred: list[str],
    states: tuple[str, ...],
) -> pd.DataFrame:
    matrix = pd.DataFrame(0, index=states, columns=states, dtype=int)
    for truth, prediction in zip(y_true, y_pred, strict=True):
        matrix.loc[truth, prediction] += 1
    return matrix


def class_metrics_from_confusion(confusion: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total = int(confusion.to_numpy().sum())
    mcc_by_state = mcc_per_state_from_confusion(confusion).set_index("state")
    for state in confusion.index:
        true_positive = int(confusion.loc[state, state])
        support = int(confusion.loc[state].sum())
        predicted = int(confusion[state].sum())
        false_positive = predicted - true_positive
        false_negative = support - true_positive
        true_negative = total - true_positive - false_positive - false_negative
        precision = true_positive / predicted if predicted else np.nan
        recall = true_positive / support if support else np.nan
        f1_score = (
            2 * precision * recall / (precision + recall)
            if not pd.isna(precision) and not pd.isna(recall) and (precision + recall) > 0
            else np.nan
        )
        rows.append(
            {
                "state": state,
                "support": support,
                "predicted_count": predicted,
                "accuracy": (true_positive + true_negative) / total if total else np.nan,
                "precision": precision,
                "recall": recall,
                "f1": f1_score,
                "mcc": float(mcc_by_state.loc[state, "mcc"]) if state in mcc_by_state.index else np.nan,
            }
        )
    return pd.DataFrame(rows)


def classify_boundary_shifts(
    truth: list[str],
    prediction: list[str],
    valid_mask: list[bool],
    radius: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    exact = np.zeros(len(truth), dtype=bool)
    boundary = np.zeros(len(truth), dtype=bool)
    for index, is_valid in enumerate(valid_mask):
        if not is_valid:
            continue
        if truth[index] == prediction[index]:
            exact[index] = True
            continue
        left = max(0, index - radius)
        right = min(len(truth), index + radius + 1)
        truth_window = [truth[pos] for pos in range(left, right) if valid_mask[pos]]
        prediction_window = [prediction[pos] for pos in range(left, right) if valid_mask[pos]]
        if truth[index] in prediction_window or prediction[index] in truth_window:
            boundary[index] = True
    return exact, boundary


def build_masked_alignment(
    truth_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    label_column: str,
    use_plddt_mask: bool,
    plddt_threshold: float,
) -> pd.DataFrame:
    merged = truth_df.merge(
        pred_df[["seq_index", "seqres_aa", label_column, "plddt", "modeled"]],
        on="seq_index",
        suffixes=("_truth", "_pred"),
        how="inner",
    )
    if not (merged["seqres_aa_truth"] == merged["seqres_aa_pred"]).all():
        raise ValueError("SEQRES mismatch between truth and prediction tables.")
    valid_truth = merged["modeled_truth"].astype(bool) & merged[f"{label_column}_truth"].notna()
    valid_pred = merged[f"{label_column}_pred"].notna()
    merged["masked_missing_truth"] = ~valid_truth
    merged["masked_low_plddt"] = False
    valid = valid_truth & valid_pred
    if use_plddt_mask and merged["plddt_pred"].notna().any():
        low_plddt = merged["plddt_pred"].fillna(plddt_threshold) < plddt_threshold
        merged["masked_low_plddt"] = low_plddt
        valid &= ~low_plddt
    merged["valid"] = valid
    return merged


def _contiguous_valid_chunks(mask: list[bool]) -> list[tuple[int, int]]:
    chunks: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            chunks.append((start, index))
            start = None
    if start is not None:
        chunks.append((start, len(mask)))
    return chunks


def masked_sov_score(truth: list[str], prediction: list[str], valid_mask: list[bool]) -> dict[str, Any]:
    return _masked_sov_score(truth, prediction, valid_mask, tuple(sorted(set(truth + prediction) - {""})))


def _masked_sov_score(
    truth: list[str],
    prediction: list[str],
    valid_mask: list[bool],
    states: tuple[str, ...],
) -> dict[str, Any]:
    numerator_total = 0.0
    denominator_total = 0.0
    per_state = {
        state: {"numerator": 0.0, "denominator": 0.0}
        for state in states
    }
    for start, end in _contiguous_valid_chunks(valid_mask):
        result = compute_sov(truth[start:end], prediction[start:end], states=states)
        numerator_total += float(result["numerator_total"])
        denominator_total += float(result["denominator_total"])
        for state, details in result["per_state"].items():
            per_state[state]["numerator"] += float(details["numerator"])
            per_state[state]["denominator"] += float(details["denominator"])
    for state in per_state:
        denominator = per_state[state]["denominator"]
        per_state[state]["score"] = per_state[state]["numerator"] / denominator if denominator else np.nan
    return {
        "overall": numerator_total / denominator_total if denominator_total else np.nan,
        "numerator_total": numerator_total,
        "denominator_total": denominator_total,
        "per_state": per_state,
    }


def _load_dssp_table(directory: Path, target_id: str) -> pd.DataFrame:
    path = directory / f"{target_id}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"Missing DSSP table for {target_id}: {path}")
    df = pd.read_csv(path, sep="\t")
    return _normalize_dssp_table(df)


def _dssp_table_exists(directory: Path, target_id: str) -> bool:
    return (directory / f"{target_id}.tsv").exists()


def _normalize_dssp_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    original_q8 = df["q8"].copy() if "q8" in df.columns else pd.Series(pd.NA, index=df.index)

    if "modeled" not in df.columns:
        df["modeled"] = pd.NA
    if "plddt" not in df.columns:
        df["plddt"] = pd.NA
    for column in ("raw_dssp", "q8", "q5", "q3"):
        if column not in df.columns:
            df[column] = pd.NA

    for column in ("raw_dssp", "q8", "q5", "q3"):
        df[column] = df[column].replace("", pd.NA)

    if df["raw_dssp"].isna().any():
        df.loc[df["raw_dssp"].isna() & original_q8.notna(), "raw_dssp"] = original_q8.loc[
            df["raw_dssp"].isna() & original_q8.notna()
        ]

    if df["raw_dssp"].notna().any():
        mapped_q8 = pd.Series(pd.NA, index=df.index, dtype="object")
        raw_present_mask = df["raw_dssp"].notna()
        raw_series = df.loc[raw_present_mask, "raw_dssp"]
        mapped_q8.loc[raw_present_mask] = raw_series.map(
            lambda value: DSSP_TO_Q8.get(str(value).strip() or " ", pd.NA)
        )
        df["q8"] = mapped_q8

    if df["raw_dssp"].isna().any() and df["q8"].notna().any():
        # Backward compatibility for earlier TSVs that only stored canonical q8.
        df.loc[df["raw_dssp"].isna(), "raw_dssp"] = df.loc[df["raw_dssp"].isna(), "q8"]

    if df["q5"].isna().any() and df["q8"].notna().any():
        df.loc[df["q5"].isna(), "q5"] = df.loc[df["q5"].isna(), "q8"].map(Q8_TO_Q5)

    if df["q3"].isna().any() and df["q8"].notna().any():
        df.loc[df["q3"].isna(), "q3"] = df.loc[df["q3"].isna(), "q8"].map(Q8_TO_Q3)

    if df["modeled"].isna().any():
        inferred_modeled = df[["raw_dssp", "q8", "q5", "q3"]].notna().any(axis=1)
        df.loc[df["modeled"].isna(), "modeled"] = inferred_modeled.loc[df["modeled"].isna()]
    df["modeled"] = df["modeled"].astype(bool)

    if "seq_index" in df.columns:
        df["seq_index"] = pd.to_numeric(df["seq_index"], errors="raise").astype(int)
        df = df.sort_values("seq_index").reset_index(drop=True)

    return df


def _plot_confusion_heatmap(confusion: pd.DataFrame, output_file: Path, dpi: int) -> None:
    if int(confusion.to_numpy().sum()) == 0:
        normalized = confusion.astype(float)
    else:
        normalized = confusion.div(confusion.sum(axis=1).replace(0, np.nan), axis=0)
    formatted = normalized.fillna(0).apply(lambda col: col.map(lambda value: f"{value:.1%}"))
    annotations = confusion.astype(str) + "\n" + formatted
    plt.figure(figsize=(6, 5))
    sns.heatmap(normalized, annot=annotations, fmt="", cmap="mako", cbar_kws={"label": "Row-normalized fraction"})
    plt.tight_layout()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=dpi)
    plt.close()


def audit_dssp_assignments(paths: ProjectPaths) -> dict[str, Any]:
    audit: dict[str, Any] = {"sources": {}}
    for source_name, directory in (("pdb", paths.dssp_pdb), ("af2", paths.dssp_af2)):
        files = sorted(directory.glob("*.tsv"))
        totals = {
            "tables": len(files),
            "rows": 0,
            "unmodeled_rows": 0,
            "unmodeled_with_labels": 0,
            "modeled_without_q8": 0,
            "modeled_without_q5": 0,
            "modeled_without_q3": 0,
            "raw_dssp_missing_but_q8_present": 0,
        }
        offenders: list[dict[str, Any]] = []
        for table in files:
            df = _normalize_dssp_table(pd.read_csv(table, sep="\t"))
            totals["rows"] += int(len(df))
            unmodeled = ~df["modeled"].astype(bool)
            raw_present = df["raw_dssp"].notna()
            q8_present = df["q8"].notna()
            q5_present = df["q5"].notna()
            q3_present = df["q3"].notna()

            unmodeled_with_labels = unmodeled & (q8_present | q5_present | q3_present | raw_present)
            modeled_without_q8 = df["modeled"].astype(bool) & ~q8_present
            modeled_without_q5 = df["modeled"].astype(bool) & ~q5_present
            modeled_without_q3 = df["modeled"].astype(bool) & ~q3_present
            raw_missing_but_q8_present = ~raw_present & q8_present

            totals["unmodeled_rows"] += int(unmodeled.sum())
            totals["unmodeled_with_labels"] += int(unmodeled_with_labels.sum())
            totals["modeled_without_q8"] += int(modeled_without_q8.sum())
            totals["modeled_without_q5"] += int(modeled_without_q5.sum())
            totals["modeled_without_q3"] += int(modeled_without_q3.sum())
            totals["raw_dssp_missing_but_q8_present"] += int(raw_missing_but_q8_present.sum())

            if (
                unmodeled_with_labels.any()
                or modeled_without_q8.any()
                or modeled_without_q5.any()
                or modeled_without_q3.any()
                or raw_missing_but_q8_present.any()
            ):
                offenders.append(
                    {
                        "target_id": str(df["target_id"].iloc[0]),
                        "unmodeled_with_labels": int(unmodeled_with_labels.sum()),
                        "modeled_without_q8": int(modeled_without_q8.sum()),
                        "modeled_without_q5": int(modeled_without_q5.sum()),
                        "modeled_without_q3": int(modeled_without_q3.sum()),
                        "raw_dssp_missing_but_q8_present": int(raw_missing_but_q8_present.sum()),
                    }
                )
        audit["sources"][source_name] = {
            **totals,
            "offenders": offenders[:50],
        }
    output_path = paths.reports / "dssp_assignment_audit.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def _contact_atom_coordinate(residue) -> np.ndarray | None:
    if "CB" in residue:
        return np.asarray(residue["CB"].coord, dtype=np.float32)
    if "CA" in residue:
        return np.asarray(residue["CA"].coord, dtype=np.float32)
    return None


def _extract_truth_contact_coordinates(
    structure_file: Path,
    label_chain_id: str | None,
    auth_chain_id: str | None,
) -> dict[int, np.ndarray]:
    model, numbering_chain_id, residue_index_map = _load_benchmark_truth_models(
        structure_file,
        label_chain_id,
        auth_chain_id,
    )
    chain = _get_chain(model, numbering_chain_id)
    coordinates: dict[int, np.ndarray] = {}
    for residue in chain:
        if residue.id[0] != " " or not is_aa(residue, standard=False):
            continue
        seq_index = residue_index_map.get((numbering_chain_id, residue.id))
        if seq_index is None:
            continue
        coordinate = _contact_atom_coordinate(residue)
        if coordinate is not None:
            coordinates[int(seq_index)] = coordinate
    return coordinates


def _extract_predicted_contact_coordinates(
    structure_file: Path,
    chain_id: str | None,
) -> dict[int, np.ndarray]:
    model = _parse_structure(structure_file)
    chain = _get_chain(model, chain_id)
    coordinates: dict[int, np.ndarray] = {}
    for residue in chain:
        if residue.id[0] != " " or not is_aa(residue, standard=False):
            continue
        coordinate = _contact_atom_coordinate(residue)
        if coordinate is not None:
            coordinates[int(residue.id[1])] = coordinate
    return coordinates


def _requested_top_contact_sizes(sequence_length: int) -> dict[str, int]:
    return {
        "top_l10": max(1, sequence_length // 10),
        "top_l5": max(1, sequence_length // 5),
        "top_l2": max(1, sequence_length // 2),
        "top_l": max(1, sequence_length),
    }


def _empty_contact_metric_bucket() -> dict[str, Any]:
    return {
        "candidate_pair_count": 0,
        "true_contact_count": 0,
        "predicted_contact_count": 0,
        "shared_contact_count": 0,
        "top_heap": [],
    }


def _empty_contact_range_buckets() -> dict[str, dict[str, Any]]:
    return {name: _empty_contact_metric_bucket() for name in CONTACT_RANGE_NAMES}


def _contact_classification_metrics(*, tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    information = binary_information_index_from_counts(tp=tp, fp=fp, fn=fn, tn=tn)
    return {
        "f1": (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) else np.nan,
        "mcc": binary_mcc_from_counts(tp=tp, fp=fp, fn=fn, tn=tn),
        "qinf": information["information_index"],
        "truth_entropy": information["truth_entropy"],
        "prediction_entropy": information["prediction_entropy"],
        "joint_entropy": information["joint_entropy"],
        "mutual_information": information["mutual_information"],
    }


def _update_contact_metric_bucket(
    bucket: dict[str, Any],
    *,
    truth_contacts: np.ndarray,
    pred_contacts: np.ndarray,
    pred_distance_sq: np.ndarray,
    max_top_k: int,
) -> None:
    bucket["candidate_pair_count"] += int(pred_distance_sq.size)
    bucket["true_contact_count"] += int(truth_contacts.sum())
    bucket["predicted_contact_count"] += int(pred_contacts.sum())
    bucket["shared_contact_count"] += int((truth_contacts & pred_contacts).sum())

    local_top_k = min(max_top_k, int(pred_distance_sq.size))
    if local_top_k == 0:
        return

    if int(pred_distance_sq.size) > local_top_k:
        local_indices = np.argpartition(pred_distance_sq, local_top_k - 1)[:local_top_k]
        local_pred_distance_sq = pred_distance_sq[local_indices]
        local_truth_contacts = truth_contacts[local_indices]
    else:
        local_pred_distance_sq = pred_distance_sq
        local_truth_contacts = truth_contacts

    top_heap = bucket["top_heap"]
    for pred_distance_sq_value, is_true_contact in zip(
        local_pred_distance_sq.tolist(),
        local_truth_contacts.tolist(),
        strict=True,
    ):
        heap_item = (-float(pred_distance_sq_value), bool(is_true_contact))
        if len(top_heap) < max_top_k:
            heapq.heappush(top_heap, heap_item)
            continue
        if pred_distance_sq_value < -top_heap[0][0]:
            heapq.heapreplace(top_heap, heap_item)


def _finalize_contact_metric_bucket(bucket: dict[str, Any], requested_top_k: dict[str, int]) -> dict[str, Any]:
    candidate_pair_count = int(bucket["candidate_pair_count"])
    true_contact_count = int(bucket["true_contact_count"])
    predicted_contact_count = int(bucket["predicted_contact_count"])
    shared_contact_count = int(bucket["shared_contact_count"])
    false_positive_count = predicted_contact_count - shared_contact_count
    false_negative_count = true_contact_count - shared_contact_count
    true_negative_count = candidate_pair_count - shared_contact_count - false_positive_count - false_negative_count
    contact_classification = _contact_classification_metrics(
        tp=shared_contact_count,
        fp=false_positive_count,
        fn=false_negative_count,
        tn=true_negative_count,
    )

    top_predictions = sorted(
        ((-distance_sq, is_true) for distance_sq, is_true in bucket["top_heap"]),
        key=lambda item: item[0],
    )
    top_hits_prefix = np.cumsum([1 if is_true else 0 for _, is_true in top_predictions], dtype=int)
    top_k_metrics: dict[str, dict[str, Any]] = {}
    for name, requested in requested_top_k.items():
        evaluated = min(int(requested), len(top_predictions))
        hits = int(top_hits_prefix[evaluated - 1]) if evaluated else 0
        top_false_positive = evaluated - hits
        top_false_negative = true_contact_count - hits
        top_true_negative = candidate_pair_count - hits - top_false_positive - top_false_negative
        top_classification = _contact_classification_metrics(
            tp=hits,
            fp=top_false_positive,
            fn=top_false_negative,
            tn=top_true_negative,
        )
        top_k_metrics[name] = {
            "requested": int(requested),
            "evaluated": int(evaluated),
            "hits": hits,
            "precision": hits / evaluated if evaluated else np.nan,
            "false_positive_count": int(top_false_positive),
            "false_negative_count": int(top_false_negative),
            "true_negative_count": int(top_true_negative),
            "mcc": top_classification["mcc"],
            "qinf": top_classification["qinf"],
        }

    return {
        "candidate_pair_count": candidate_pair_count,
        "true_contact_count": true_contact_count,
        "predicted_contact_count": predicted_contact_count,
        "shared_contact_count": shared_contact_count,
        "false_positive_count": false_positive_count,
        "false_negative_count": false_negative_count,
        "true_negative_count": true_negative_count,
        "actual_accuracy": (
            (shared_contact_count + true_negative_count) / candidate_pair_count
            if candidate_pair_count
            else np.nan
        ),
        "true_contact_recall": shared_contact_count / true_contact_count if true_contact_count else np.nan,
        "predicted_contact_precision": (
            shared_contact_count / predicted_contact_count if predicted_contact_count else np.nan
        ),
        "contact_f1": contact_classification["f1"],
        "contact_mcc": contact_classification["mcc"],
        "contact_qinf": contact_classification["qinf"],
        "contact_truth_entropy": contact_classification["truth_entropy"],
        "contact_prediction_entropy": contact_classification["prediction_entropy"],
        "contact_joint_entropy": contact_classification["joint_entropy"],
        "contact_mutual_information": contact_classification["mutual_information"],
        "top_k": top_k_metrics,
    }


def compute_contact_metrics(
    *,
    seq_indices: np.ndarray,
    truth_coords: np.ndarray,
    pred_coords: np.ndarray,
    sequence_length: int,
    distance_cutoff: float,
    min_sequence_separation: int,
    block_size: int = 512,
) -> dict[str, Any]:
    seq_indices = np.asarray(seq_indices, dtype=int)
    truth_coords = np.asarray(truth_coords, dtype=np.float32)
    pred_coords = np.asarray(pred_coords, dtype=np.float32)

    if len(seq_indices) != len(truth_coords) or len(seq_indices) != len(pred_coords):
        raise ValueError("seq_indices, truth_coords, and pred_coords must have the same length.")

    requested_top_k = _requested_top_contact_sizes(int(sequence_length))
    max_top_k = max(requested_top_k.values(), default=0)
    cutoff_sq = float(distance_cutoff) ** 2

    range_buckets = _empty_contact_range_buckets()
    residue_count = len(seq_indices)
    if residue_count >= 2:
        for row_start in range(0, residue_count, block_size):
            row_end = min(row_start + block_size, residue_count)
            row_indices = seq_indices[row_start:row_end]
            row_truth = truth_coords[row_start:row_end]
            row_pred = pred_coords[row_start:row_end]

            for col_start in range(row_start, residue_count, block_size):
                col_end = min(col_start + block_size, residue_count)
                col_indices = seq_indices[col_start:col_end]
                col_truth = truth_coords[col_start:col_end]
                col_pred = pred_coords[col_start:col_end]

                separation_mask = np.abs(row_indices[:, None] - col_indices[None, :]) >= min_sequence_separation
                if row_start == col_start:
                    separation_mask &= np.triu(np.ones_like(separation_mask, dtype=bool), k=1)
                if not separation_mask.any():
                    continue

                sequence_separation = np.abs(row_indices[:, None] - col_indices[None, :])
                truth_delta = row_truth[:, None, :] - col_truth[None, :, :]
                truth_distance_sq = np.einsum("ijk,ijk->ij", truth_delta, truth_delta, optimize=True)
                pred_delta = row_pred[:, None, :] - col_pred[None, :, :]
                pred_distance_sq = np.einsum("ijk,ijk->ij", pred_delta, pred_delta, optimize=True)

                range_masks: dict[str, np.ndarray] = {"all": separation_mask}
                for range_name, lower_bound, upper_bound in CONTACT_RANGE_DEFINITIONS:
                    range_mask = separation_mask & (sequence_separation >= lower_bound)
                    if upper_bound is not None:
                        range_mask &= sequence_separation < upper_bound
                    range_masks[range_name] = range_mask

                truth_contacts = truth_distance_sq <= cutoff_sq
                pred_contacts = pred_distance_sq <= cutoff_sq
                for range_name, range_mask in range_masks.items():
                    if not range_mask.any():
                        continue
                    _update_contact_metric_bucket(
                        range_buckets[range_name],
                        truth_contacts=truth_contacts[range_mask],
                        pred_contacts=pred_contacts[range_mask],
                        pred_distance_sq=pred_distance_sq[range_mask],
                        max_top_k=max_top_k,
                    )

    range_metrics = {
        range_name: _finalize_contact_metric_bucket(range_buckets[range_name], requested_top_k)
        for range_name in CONTACT_RANGE_NAMES
    }
    all_metrics = range_metrics["all"]

    return {
        "residue_count": int(residue_count),
        "candidate_pair_count": all_metrics["candidate_pair_count"],
        "true_contact_count": all_metrics["true_contact_count"],
        "predicted_contact_count": all_metrics["predicted_contact_count"],
        "shared_contact_count": all_metrics["shared_contact_count"],
        "false_positive_count": all_metrics["false_positive_count"],
        "false_negative_count": all_metrics["false_negative_count"],
        "true_negative_count": all_metrics["true_negative_count"],
        "actual_accuracy": all_metrics["actual_accuracy"],
        "true_contact_recall": all_metrics["true_contact_recall"],
        "predicted_contact_precision": all_metrics["predicted_contact_precision"],
        "contact_f1": all_metrics["contact_f1"],
        "contact_mcc": all_metrics["contact_mcc"],
        "contact_qinf": all_metrics["contact_qinf"],
        "contact_truth_entropy": all_metrics["contact_truth_entropy"],
        "contact_prediction_entropy": all_metrics["contact_prediction_entropy"],
        "contact_joint_entropy": all_metrics["contact_joint_entropy"],
        "contact_mutual_information": all_metrics["contact_mutual_information"],
        "top_k": all_metrics["top_k"],
        "range_metrics": range_metrics,
    }


def _load_manifest(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, sep="\t")


def _resolve_structure_map_from_dssp(directory: Path) -> dict[str, Path]:
    structure_map: dict[str, Path] = {}
    for table in sorted(directory.glob("*.tsv")):
        try:
            header = pd.read_csv(table, sep="\t", usecols=["target_id", "structure_file"], nrows=1)
        except ValueError:
            continue
        if header.empty:
            continue
        structure_file = str(header.loc[0, "structure_file"]).strip()
        if structure_file:
            structure_map[str(header.loc[0, "target_id"])] = Path(structure_file)
    return structure_map


def _resolve_truth_structure_map(paths: ProjectPaths, targets: pd.DataFrame) -> dict[str, Path]:
    fallback_map = _resolve_structure_map_from_dssp(paths.dssp_pdb)
    pdb_manifest = _load_manifest(paths.pdb_manifest_tsv)
    file_by_entry: dict[str, Path] = {}
    file_by_target: dict[str, Path] = {}
    if pdb_manifest is not None and "structure_file" in pdb_manifest.columns:
        for record in pdb_manifest.to_dict(orient="records"):
            structure_value = record.get("structure_file")
            if structure_value is None or pd.isna(structure_value) or not str(structure_value).strip():
                continue
            structure_file = Path(str(structure_value))
            entry_id = record.get("entry_id")
            target_id = record.get("target_id")
            if entry_id is not None and not pd.isna(entry_id) and str(entry_id).strip():
                file_by_entry[str(entry_id)] = structure_file
            if target_id is not None and not pd.isna(target_id) and str(target_id).strip():
                file_by_target[str(target_id)] = structure_file

    result: dict[str, Path] = {}
    for record in targets.to_dict(orient="records"):
        target_value = record.get("target_id")
        if target_value is None or pd.isna(target_value):
            continue
        target_id = str(target_value)
        entry_value = record.get("entry_id")
        entry_id = (
            str(entry_value)
            if entry_value is not None and not pd.isna(entry_value) and str(entry_value).strip()
            else target_id
        )
        direct_value = record.get("structure_path") or record.get("structure_file") or record.get("pdb_path")
        direct_path = None
        if direct_value is not None and not pd.isna(direct_value) and str(direct_value).strip():
            candidate = Path(str(direct_value))
            if candidate.is_file():
                direct_path = candidate
        result[target_id] = (
            direct_path
            or file_by_target.get(target_id)
            or file_by_entry.get(entry_id)
            or fallback_map.get(target_id)
            or fallback_map.get(entry_id)
            or paths.pdb_structures / f"{entry_id}.cif"
        )
    return result


def _resolve_prediction_structure_map(paths: ProjectPaths) -> dict[str, Path]:
    fallback_map = _resolve_structure_map_from_dssp(paths.dssp_af2)
    prediction_manifest = _load_manifest(paths.prediction_manifest_tsv)
    if prediction_manifest is None:
        return fallback_map
    manifest_map = {
        row.target_id: Path(row.predicted_file)
        for row in prediction_manifest.itertuples(index=False)
        if str(row.status).lower() == "ok" and str(row.predicted_file).strip()
    }
    return {**fallback_map, **manifest_map}


def _evaluate_contacts(
    *,
    targets: pd.DataFrame,
    use_plddt_mask: bool,
    plddt_threshold: float,
    distance_cutoff: float,
    min_sequence_separation: int,
    paths: ProjectPaths,
    prediction_chain_id: str | None,
) -> dict[str, Any]:
    truth_structure_map = _resolve_truth_structure_map(paths, targets)
    prediction_structure_map = _resolve_prediction_structure_map(paths)
    top_metric_names = CONTACT_TOP_METRIC_ORDER
    pairwise_columns = [
        "target_id",
        "sequence_length",
        "contact_valid_residues",
        "masked_missing_truth",
        "masked_low_plddt",
        "candidate_pair_count",
        "true_contact_count",
        "predicted_contact_count",
        "shared_contact_count",
        "false_positive_count",
        "false_negative_count",
        "true_negative_count",
        "actual_accuracy",
        "true_contact_recall",
        "predicted_contact_precision",
        "contact_f1",
        "contact_mcc",
        "contact_qinf",
        "contact_truth_entropy",
        "contact_prediction_entropy",
        "contact_joint_entropy",
        "contact_mutual_information",
        *[
            f"{metric_name}_{suffix}"
            for metric_name in top_metric_names
            for suffix in ("requested", "evaluated", "hits", "precision", "mcc", "qinf")
        ],
        *[
            f"{range_name}_{metric_name}"
            for range_name in CONTACT_RANGE_NAMES
            for metric_name in ("true_contact_recall", "predicted_contact_precision", "contact_f1", "contact_mcc", "contact_qinf")
        ],
        *[
            f"{range_name}_{metric_name}_{suffix}"
            for range_name in CONTACT_RANGE_NAMES
            for metric_name in top_metric_names
            for suffix in ("precision", "mcc", "qinf")
        ],
    ]
    range_metric_columns = [
        "range",
        "total_targets_evaluated",
        "total_contact_valid_residues",
        "total_candidate_pairs",
        "total_true_contacts",
        "total_predicted_contacts",
        "total_shared_contacts",
        "total_false_positive_contacts",
        "total_false_negative_contacts",
        "total_true_negative_contacts",
        "actual_accuracy",
        "true_contact_recall",
        "predicted_contact_precision",
        "contact_f1",
        "contact_mcc",
        "contact_qinf",
        "contact_truth_entropy",
        "contact_prediction_entropy",
        "contact_joint_entropy",
        "contact_mutual_information",
        *[
            f"{metric_name}_{suffix}"
            for metric_name in CONTACT_TOP_METRIC_REPORT_ORDER
            for suffix in ("requested", "evaluated", "hits", "precision", "mcc", "qinf")
        ],
    ]

    total_valid_residues = 0
    total_candidate_pairs = 0
    total_true_contacts = 0
    total_predicted_contacts = 0
    total_shared_contacts = 0
    total_top_hits = {name: 0 for name in top_metric_names}
    total_top_evaluated = {name: 0 for name in top_metric_names}
    total_top_requested = {name: 0 for name in top_metric_names}
    range_totals: dict[str, dict[str, Any]] = {
        range_name: {
            "total_targets_evaluated": 0,
            "total_contact_valid_residues": 0,
            "total_candidate_pairs": 0,
            "total_true_contacts": 0,
            "total_predicted_contacts": 0,
            "total_shared_contacts": 0,
            "total_false_positive_contacts": 0,
            "total_false_negative_contacts": 0,
            "total_true_negative_contacts": 0,
            "top_requested": {name: 0 for name in top_metric_names},
            "top_evaluated": {name: 0 for name in top_metric_names},
            "top_hits": {name: 0 for name in top_metric_names},
        }
        for range_name in CONTACT_RANGE_NAMES
    }
    pairwise_rows: list[dict[str, Any]] = []

    for row in targets.itertuples(index=False):
        if not _dssp_table_exists(paths.dssp_pdb, row.target_id) or not _dssp_table_exists(paths.dssp_af2, row.target_id):
            continue
        truth_df = _load_dssp_table(paths.dssp_pdb, row.target_id)
        pred_df = _load_dssp_table(paths.dssp_af2, row.target_id)
        aligned = build_masked_alignment(
            truth_df,
            pred_df,
            label_column="q5",
            use_plddt_mask=use_plddt_mask,
            plddt_threshold=plddt_threshold,
        )

        truth_structure_file = truth_structure_map.get(row.target_id)
        predicted_structure_file = prediction_structure_map.get(row.target_id)
        if truth_structure_file is None or not truth_structure_file.exists():
            continue
        if predicted_structure_file is None or not predicted_structure_file.exists():
            continue

        truth_coordinates = _extract_truth_contact_coordinates(
            truth_structure_file,
            getattr(row, "asym_id", None),
            _normalize_chain_id(getattr(row, "auth_asym_id", None)),
        )
        predicted_coordinates = _extract_predicted_contact_coordinates(
            predicted_structure_file,
            prediction_chain_id,
        )

        valid_seq_indices = aligned.loc[aligned["valid"], "seq_index"].astype(int).tolist()
        common_valid_seq_indices = [
            seq_index
            for seq_index in valid_seq_indices
            if seq_index in truth_coordinates and seq_index in predicted_coordinates
        ]
        if len(common_valid_seq_indices) < 2:
            continue

        sequence_length = int(getattr(row, "sequence_length", 0) or len(aligned))
        contact_metrics = compute_contact_metrics(
            seq_indices=np.asarray(common_valid_seq_indices, dtype=int),
            truth_coords=np.asarray([truth_coordinates[seq_index] for seq_index in common_valid_seq_indices], dtype=np.float32),
            pred_coords=np.asarray([predicted_coordinates[seq_index] for seq_index in common_valid_seq_indices], dtype=np.float32),
            sequence_length=sequence_length,
            distance_cutoff=distance_cutoff,
            min_sequence_separation=min_sequence_separation,
        )
        if contact_metrics["candidate_pair_count"] == 0:
            continue

        row_metrics = {
            "target_id": row.target_id,
            "sequence_length": sequence_length,
            "contact_valid_residues": contact_metrics["residue_count"],
            "masked_missing_truth": int(aligned["masked_missing_truth"].sum()),
            "masked_low_plddt": int(aligned["masked_low_plddt"].sum()),
            "candidate_pair_count": contact_metrics["candidate_pair_count"],
            "true_contact_count": contact_metrics["true_contact_count"],
            "predicted_contact_count": contact_metrics["predicted_contact_count"],
            "shared_contact_count": contact_metrics["shared_contact_count"],
            "false_positive_count": contact_metrics["false_positive_count"],
            "false_negative_count": contact_metrics["false_negative_count"],
            "true_negative_count": contact_metrics["true_negative_count"],
            "actual_accuracy": contact_metrics["actual_accuracy"],
            "true_contact_recall": contact_metrics["true_contact_recall"],
            "predicted_contact_precision": contact_metrics["predicted_contact_precision"],
            "contact_f1": contact_metrics["contact_f1"],
            "contact_mcc": contact_metrics["contact_mcc"],
            "contact_qinf": contact_metrics["contact_qinf"],
            "contact_truth_entropy": contact_metrics["contact_truth_entropy"],
            "contact_prediction_entropy": contact_metrics["contact_prediction_entropy"],
            "contact_joint_entropy": contact_metrics["contact_joint_entropy"],
            "contact_mutual_information": contact_metrics["contact_mutual_information"],
        }
        for metric_name, metric_values in contact_metrics["top_k"].items():
            row_metrics[f"{metric_name}_requested"] = metric_values["requested"]
            row_metrics[f"{metric_name}_evaluated"] = metric_values["evaluated"]
            row_metrics[f"{metric_name}_hits"] = metric_values["hits"]
            row_metrics[f"{metric_name}_precision"] = metric_values["precision"]
            row_metrics[f"{metric_name}_mcc"] = metric_values["mcc"]
            row_metrics[f"{metric_name}_qinf"] = metric_values["qinf"]
            total_top_requested[metric_name] += int(metric_values["requested"])
            total_top_hits[metric_name] += int(metric_values["hits"])
            total_top_evaluated[metric_name] += int(metric_values["evaluated"])

        # Preserve target-level short/medium/long metrics as well as the
        # aggregate range table.  These fields are needed for paired model
        # analyses where long-range contacts must be compared per target.
        for range_name, range_values in contact_metrics["range_metrics"].items():
            prefix = f"{range_name}_"
            for key in ("true_contact_recall", "predicted_contact_precision", "contact_f1", "contact_mcc", "contact_qinf"):
                row_metrics[prefix + key] = range_values.get(key, np.nan)
            for metric_name, metric_values in range_values.get("top_k", {}).items():
                row_metrics[f"{prefix}{metric_name}_precision"] = metric_values.get("precision", np.nan)
                row_metrics[f"{prefix}{metric_name}_mcc"] = metric_values.get("mcc", np.nan)
                row_metrics[f"{prefix}{metric_name}_qinf"] = metric_values.get("qinf", np.nan)
        pairwise_rows.append(row_metrics)

        total_valid_residues += int(contact_metrics["residue_count"])
        total_candidate_pairs += int(contact_metrics["candidate_pair_count"])
        total_true_contacts += int(contact_metrics["true_contact_count"])
        total_predicted_contacts += int(contact_metrics["predicted_contact_count"])
        total_shared_contacts += int(contact_metrics["shared_contact_count"])

        for range_name, range_metrics in contact_metrics["range_metrics"].items():
            if int(range_metrics["candidate_pair_count"]) == 0:
                continue
            range_total = range_totals[range_name]
            range_total["total_targets_evaluated"] += 1
            range_total["total_contact_valid_residues"] += int(contact_metrics["residue_count"])
            range_total["total_candidate_pairs"] += int(range_metrics["candidate_pair_count"])
            range_total["total_true_contacts"] += int(range_metrics["true_contact_count"])
            range_total["total_predicted_contacts"] += int(range_metrics["predicted_contact_count"])
            range_total["total_shared_contacts"] += int(range_metrics["shared_contact_count"])
            range_total["total_false_positive_contacts"] += int(range_metrics["false_positive_count"])
            range_total["total_false_negative_contacts"] += int(range_metrics["false_negative_count"])
            range_total["total_true_negative_contacts"] += int(range_metrics["true_negative_count"])
            for metric_name, metric_values in range_metrics["top_k"].items():
                range_total["top_requested"][metric_name] += int(metric_values["requested"])
                range_total["top_evaluated"][metric_name] += int(metric_values["evaluated"])
                range_total["top_hits"][metric_name] += int(metric_values["hits"])

    pairwise_df = pd.DataFrame(pairwise_rows, columns=pairwise_columns).sort_values("target_id").reset_index(drop=True)

    contact_dir = paths.reports / "contact"
    contact_dir.mkdir(parents=True, exist_ok=True)
    pairwise_path = contact_dir / "pairwise_metrics.tsv"
    metrics_path = contact_dir / "metrics.json"
    range_metrics_path = contact_dir / "metrics.tsv"
    pairwise_df.to_csv(pairwise_path, sep="\t", index=False)

    range_summaries: dict[str, dict[str, Any]] = {}
    range_rows: list[dict[str, Any]] = []
    for range_name in CONTACT_RANGE_NAMES:
        range_total = range_totals[range_name]
        candidate_pairs = int(range_total["total_candidate_pairs"])
        true_contacts = int(range_total["total_true_contacts"])
        predicted_contacts = int(range_total["total_predicted_contacts"])
        shared_contacts = int(range_total["total_shared_contacts"])
        true_negative_contacts = int(range_total["total_true_negative_contacts"])
        false_positive_contacts = int(range_total["total_false_positive_contacts"])
        false_negative_contacts = int(range_total["total_false_negative_contacts"])
        range_classification = _contact_classification_metrics(
            tp=shared_contacts,
            fp=false_positive_contacts,
            fn=false_negative_contacts,
            tn=true_negative_contacts,
        )
        range_summary = {
            "total_targets_evaluated": int(range_total["total_targets_evaluated"]),
            "total_contact_valid_residues": int(range_total["total_contact_valid_residues"]),
            "total_candidate_pairs": candidate_pairs,
            "total_true_contacts": true_contacts,
            "total_predicted_contacts": predicted_contacts,
            "total_shared_contacts": shared_contacts,
            "total_false_positive_contacts": false_positive_contacts,
            "total_false_negative_contacts": false_negative_contacts,
            "total_true_negative_contacts": true_negative_contacts,
            "actual_accuracy": (
                (shared_contacts + true_negative_contacts) / candidate_pairs
                if candidate_pairs
                else np.nan
            ),
            "true_contact_recall": shared_contacts / true_contacts if true_contacts else np.nan,
            "predicted_contact_precision": (
                shared_contacts / predicted_contacts if predicted_contacts else np.nan
            ),
            "contact_f1": range_classification["f1"],
            "contact_mcc": range_classification["mcc"],
            "contact_qinf": range_classification["qinf"],
            "contact_truth_entropy": range_classification["truth_entropy"],
            "contact_prediction_entropy": range_classification["prediction_entropy"],
            "contact_joint_entropy": range_classification["joint_entropy"],
            "contact_mutual_information": range_classification["mutual_information"],
        }
        for metric_name in top_metric_names:
            requested = int(range_total["top_requested"][metric_name])
            evaluated = int(range_total["top_evaluated"][metric_name])
            hits = int(range_total["top_hits"][metric_name])
            top_false_positive = evaluated - hits
            top_false_negative = true_contacts - hits
            top_true_negative = candidate_pairs - hits - top_false_positive - top_false_negative
            top_classification = _contact_classification_metrics(
                tp=hits,
                fp=top_false_positive,
                fn=top_false_negative,
                tn=top_true_negative,
            )
            range_summary[f"{metric_name}_requested"] = requested
            range_summary[f"{metric_name}_evaluated"] = evaluated
            range_summary[f"{metric_name}_hits"] = hits
            range_summary[f"{metric_name}_precision"] = hits / evaluated if evaluated else np.nan
            range_summary[f"{metric_name}_mcc"] = top_classification["mcc"]
            range_summary[f"{metric_name}_qinf"] = top_classification["qinf"]
        range_summaries[range_name] = range_summary
        range_rows.append({"range": range_name, **range_summary})

    pd.DataFrame(range_rows, columns=range_metric_columns).to_csv(range_metrics_path, sep="\t", index=False)

    total_false_positive_contacts = int(total_predicted_contacts - total_shared_contacts)
    total_false_negative_contacts = int(total_true_contacts - total_shared_contacts)
    total_true_negative_contacts = int(
        total_candidate_pairs - total_true_contacts - total_predicted_contacts + total_shared_contacts
    )
    global_contact_classification = _contact_classification_metrics(
        tp=int(total_shared_contacts),
        fp=total_false_positive_contacts,
        fn=total_false_negative_contacts,
        tn=total_true_negative_contacts,
    )
    target_candidate_weights = [int(row["candidate_pair_count"]) for row in pairwise_rows]
    target_true_contact_weights = [int(row["true_contact_count"]) for row in pairwise_rows]
    target_mcc_values = [float(row["contact_mcc"]) for row in pairwise_rows]
    target_qinf_values = [float(row["contact_qinf"]) for row in pairwise_rows]

    summary = {
        "distance_cutoff_angstrom": distance_cutoff,
        "min_sequence_separation": int(min_sequence_separation),
        "range_definitions": {
            "all": f"sequence_separation >= {int(min_sequence_separation)}",
            "short": "6 <= sequence_separation < 12",
            "medium": "12 <= sequence_separation < 24",
            "long": "sequence_separation >= 24",
        },
        "top_k_rank_basis": "predicted_residue_pair_distance_ascending",
        "total_targets_evaluated": int(len(pairwise_rows)),
        "total_contact_valid_residues": int(total_valid_residues),
        "total_candidate_pairs": int(total_candidate_pairs),
        "total_true_contacts": int(total_true_contacts),
        "total_predicted_contacts": int(total_predicted_contacts),
        "total_shared_contacts": int(total_shared_contacts),
        "total_false_positive_contacts": total_false_positive_contacts,
        "total_false_negative_contacts": total_false_negative_contacts,
        "total_true_negative_contacts": total_true_negative_contacts,
        "actual_accuracy": (
            (total_shared_contacts + total_true_negative_contacts)
            / total_candidate_pairs
            if total_candidate_pairs
            else np.nan
        ),
        "true_contact_recall": total_shared_contacts / total_true_contacts if total_true_contacts else np.nan,
        "predicted_contact_precision": (
            total_shared_contacts / total_predicted_contacts if total_predicted_contacts else np.nan
        ),
        "contact_f1_all": global_contact_classification["f1"],
        "contact_mcc_all": global_contact_classification["mcc"],
        "contact_qinf_all": global_contact_classification["qinf"],
        "contact_truth_entropy": global_contact_classification["truth_entropy"],
        "contact_prediction_entropy": global_contact_classification["prediction_entropy"],
        "contact_joint_entropy": global_contact_classification["joint_entropy"],
        "contact_mutual_information": global_contact_classification["mutual_information"],
        "target_contact_mcc_macro": weighted_mean(target_mcc_values),
        "target_contact_mcc_weighted_by_candidate_pairs": weighted_mean(
            target_mcc_values,
            target_candidate_weights,
        ),
        "target_contact_mcc_weighted_by_true_contacts": weighted_mean(
            target_mcc_values,
            target_true_contact_weights,
        ),
        "target_contact_qinf_macro": weighted_mean(target_qinf_values),
        "target_contact_qinf_weighted_by_candidate_pairs": weighted_mean(
            target_qinf_values,
            target_candidate_weights,
        ),
        "target_contact_qinf_weighted_by_true_contacts": weighted_mean(
            target_qinf_values,
            target_true_contact_weights,
        ),
        "range_metrics": range_summaries,
    }
    for metric_name in total_top_hits:
        summary[f"{metric_name}_requested"] = int(total_top_requested[metric_name])
        evaluated = total_top_evaluated[metric_name]
        summary[f"{metric_name}_evaluated"] = int(evaluated)
        hits = int(total_top_hits[metric_name])
        summary[f"{metric_name}_hits"] = hits
        summary[f"{metric_name}_precision"] = hits / evaluated if evaluated else np.nan
        top_false_positive = int(evaluated - hits)
        top_false_negative = int(total_true_contacts - hits)
        top_true_negative = int(total_candidate_pairs - hits - top_false_positive - top_false_negative)
        top_classification = _contact_classification_metrics(
            tp=hits,
            fp=top_false_positive,
            fn=top_false_negative,
            tn=top_true_negative,
        )
        summary[f"{metric_name}_mcc"] = top_classification["mcc"]
        summary[f"{metric_name}_qinf"] = top_classification["qinf"]

    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _format_markdown_number(value: Any) -> str:
    if value is None or pd.isna(value):
        return "-"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _write_evaluation_summary_markdown(
    *,
    paths: ProjectPaths,
    summaries: dict[str, dict[str, Any]],
    contact_summary: dict[str, Any],
) -> None:
    lines: list[str] = [
        "# Phase 5 Evaluation Summary",
        "",
        "## Secondary Structure Overview",
        "",
        "| Scheme | Eval Targets | Valid Residues | Exact | Fuzzy | SOV | MCC | Qinf | Qseg |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scheme in STATE_SETS:
        summary = summaries[scheme]
        lines.append(
            "| "
            f"{scheme.upper()} | "
            f"{_format_markdown_number(summary.get('total_targets_evaluated'))} | "
            f"{_format_markdown_number(summary.get('total_valid_residues'))} | "
            f"{_format_markdown_number(summary.get(f'exact_{scheme}_accuracy'))} | "
            f"{_format_markdown_number(summary.get(f'fuzzy_boundary_{scheme}_accuracy'))} | "
            f"{_format_markdown_number(summary.get(f'global_sov_{scheme}'))} | "
            f"{_format_markdown_number(summary.get('mcc_weighted_by_support'))} | "
            f"{_format_markdown_number(summary.get('information_index'))} | "
            f"{_format_markdown_number(summary.get(f'global_qseg_{scheme}'))} |"
        )

    lines.extend(
        [
            "",
            "## Secondary Structure Class Metrics",
            "",
            "| Scheme | State | Support | Predicted | Accuracy | Precision | Recall | F1 | MCC |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for scheme in STATE_SETS:
        class_metrics_path = paths.reports / scheme / "class_metrics.tsv"
        if not class_metrics_path.exists():
            continue
        class_metrics = pd.read_csv(class_metrics_path, sep="\t")
        for row in class_metrics.itertuples(index=False):
            lines.append(
                "| "
                f"{scheme.upper()} | "
                f"{row.state} | "
                f"{_format_markdown_number(row.support)} | "
                f"{_format_markdown_number(row.predicted_count)} | "
                f"{_format_markdown_number(row.accuracy)} | "
                f"{_format_markdown_number(row.precision)} | "
                f"{_format_markdown_number(row.recall)} | "
                f"{_format_markdown_number(row.f1)} | "
                f"{_format_markdown_number(row.mcc)} |"
            )

    lines.extend(
        [
            "",
            "## Contact Range Metrics",
            "",
            "| Range | Eval Targets | Candidate Pairs | Actual Accuracy | Recall | Precision | MCC | Qinf | Top-L | Top-L MCC | Top-L Qinf |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for range_name in CONTACT_RANGE_NAMES:
        metrics = contact_summary.get("range_metrics", {}).get(range_name, {})
        lines.append(
            "| "
            f"{range_name} | "
            f"{_format_markdown_number(metrics.get('total_targets_evaluated'))} | "
            f"{_format_markdown_number(metrics.get('total_candidate_pairs'))} | "
            f"{_format_markdown_number(metrics.get('actual_accuracy'))} | "
            f"{_format_markdown_number(metrics.get('true_contact_recall'))} | "
            f"{_format_markdown_number(metrics.get('predicted_contact_precision'))} | "
            f"{_format_markdown_number(metrics.get('contact_mcc'))} | "
            f"{_format_markdown_number(metrics.get('contact_qinf'))} | "
            f"{_format_markdown_number(metrics.get('top_l_precision'))} | "
            f"{_format_markdown_number(metrics.get('top_l_mcc'))} | "
            f"{_format_markdown_number(metrics.get('top_l_qinf'))} |"
        )

    (paths.reports / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _evaluate_scheme(
    *,
    label_column: str,
    states: tuple[str, ...],
    targets: pd.DataFrame,
    use_plddt_mask: bool,
    plddt_threshold: float,
    boundary_tolerance: int,
    heatmap_dpi: int,
    paths: ProjectPaths,
) -> dict[str, Any]:
    global_truth: list[str] = []
    global_prediction: list[str] = []
    global_exact = 0
    global_boundary = 0
    global_valid = 0
    global_missing_truth = 0
    global_low_plddt = 0
    sov_rows: list[dict[str, Any]] = []
    pairwise_rows: list[dict[str, Any]] = []
    sov_numerator_total = 0.0
    sov_denominator_total = 0.0
    sov_per_state = {state: {"numerator": 0.0, "denominator": 0.0} for state in states}
    qseg_labels = qseg_context_state_labels(states)
    qseg_count_total = pd.DataFrame(0, index=qseg_labels, columns=qseg_labels, dtype=int)
    pairwise_columns = [
        "target_id",
        "valid_residues",
        f"exact_{label_column}_accuracy",
        f"fuzzy_boundary_{label_column}_accuracy",
        "boundary_shift_count",
        "masked_missing_truth",
        "masked_low_plddt",
        f"sov_{label_column}",
        "mcc_macro",
        "mcc_weighted_by_support",
        "information_index",
        "truth_entropy",
        "prediction_entropy",
        "joint_entropy",
        "mutual_information",
        f"qseg_{label_column}",
        "expected_distortion",
    ]
    sov_columns = ["target_id", f"sov_{label_column}", *[f"sov_{state}" for state in states]]

    for row in targets.itertuples(index=False):
        if not _dssp_table_exists(paths.dssp_pdb, row.target_id) or not _dssp_table_exists(paths.dssp_af2, row.target_id):
            continue
        truth_df = _load_dssp_table(paths.dssp_pdb, row.target_id)
        pred_df = _load_dssp_table(paths.dssp_af2, row.target_id)
        aligned = build_masked_alignment(
            truth_df,
            pred_df,
            label_column=label_column,
            use_plddt_mask=use_plddt_mask,
            plddt_threshold=plddt_threshold,
        )
        truth_labels = aligned[f"{label_column}_truth"].fillna("").tolist()
        pred_labels = aligned[f"{label_column}_pred"].fillna("").tolist()
        valid_mask = aligned["valid"].astype(bool).tolist()
        valid_truth = [truth_labels[index] for index, valid in enumerate(valid_mask) if valid]
        valid_pred = [pred_labels[index] for index, valid in enumerate(valid_mask) if valid]
        valid_count = len(valid_truth)
        if valid_count == 0:
            continue

        exact_mask, boundary_mask = classify_boundary_shifts(
            truth_labels,
            pred_labels,
            valid_mask,
            radius=boundary_tolerance,
        )
        exact_count = int(exact_mask.sum())
        boundary_count = int((boundary_mask & ~exact_mask).sum())
        missing_truth = int(aligned["masked_missing_truth"].sum())
        low_plddt = int(aligned["masked_low_plddt"].sum())
        sov_result = _masked_sov_score(truth_labels, pred_labels, valid_mask, states)
        target_confusion = compute_confusion_matrix(valid_truth, valid_pred, states)
        target_mcc_summary = mcc_summary_from_confusion(target_confusion)
        target_information = information_index_from_confusion(target_confusion)
        target_qseg_counts = qseg_counts(truth_labels, pred_labels, valid_mask, states)
        target_qseg = qseg_from_counts(target_qseg_counts, states)

        global_truth.extend(valid_truth)
        global_prediction.extend(valid_pred)
        global_exact += exact_count
        global_boundary += boundary_count
        global_valid += valid_count
        global_missing_truth += missing_truth
        global_low_plddt += low_plddt
        sov_numerator_total += float(sov_result["numerator_total"])
        sov_denominator_total += float(sov_result["denominator_total"])
        for state, details in sov_result["per_state"].items():
            sov_per_state[state]["numerator"] += float(details["numerator"])
            sov_per_state[state]["denominator"] += float(details["denominator"])
        qseg_count_total = qseg_count_total.add(target_qseg_counts, fill_value=0).astype(int)

        pairwise_rows.append(
            {
                "target_id": row.target_id,
                "valid_residues": valid_count,
                f"exact_{label_column}_accuracy": exact_count / valid_count,
                f"fuzzy_boundary_{label_column}_accuracy": (exact_count + boundary_count) / valid_count,
                "boundary_shift_count": boundary_count,
                "masked_missing_truth": missing_truth,
                "masked_low_plddt": low_plddt,
                f"sov_{label_column}": sov_result["overall"],
                "mcc_macro": target_mcc_summary["mcc_macro"],
                "mcc_weighted_by_support": target_mcc_summary["mcc_weighted_by_support"],
                "information_index": target_information["information_index"],
                "truth_entropy": target_information["truth_entropy"],
                "prediction_entropy": target_information["prediction_entropy"],
                "joint_entropy": target_information["joint_entropy"],
                "mutual_information": target_information["mutual_information"],
                f"qseg_{label_column}": target_qseg["qseg"],
                "expected_distortion": target_qseg["expected_distortion"],
            }
        )
        sov_rows.append(
            {
                "target_id": row.target_id,
                f"sov_{label_column}": sov_result["overall"],
                **{f"sov_{state}": sov_result["per_state"][state]["score"] for state in states},
            }
        )

    confusion = compute_confusion_matrix(global_truth, global_prediction, states)
    class_metrics = class_metrics_from_confusion(confusion)
    global_mcc_summary = mcc_summary_from_confusion(confusion)
    global_information = information_index_from_confusion(confusion)
    global_qseg = qseg_from_counts(qseg_count_total, states)
    pairwise_df = pd.DataFrame(pairwise_rows, columns=pairwise_columns).sort_values("target_id").reset_index(drop=True)
    sov_df = pd.DataFrame(sov_rows, columns=sov_columns).sort_values("target_id").reset_index(drop=True)

    scheme_dir = paths.reports / label_column
    scheme_dir.mkdir(parents=True, exist_ok=True)
    confusion_path = scheme_dir / "confusion_counts.tsv"
    class_metrics_path = scheme_dir / "class_metrics.tsv"
    pairwise_path = scheme_dir / "pairwise_metrics.tsv"
    sov_path = scheme_dir / "sov_by_target.tsv"
    heatmap_path = scheme_dir / "confusion_matrix.png"
    metrics_path = scheme_dir / "metrics.json"
    boundary_path = scheme_dir / "boundary_report.json"
    qseg_counts_path = scheme_dir / f"qseg_{len(qseg_labels)}state_counts.tsv"
    qseg_distortion_path = scheme_dir / "qseg_distortion_matrix.tsv"

    confusion.to_csv(confusion_path, sep="\t")
    class_metrics.to_csv(class_metrics_path, sep="\t", index=False)
    pairwise_df.to_csv(pairwise_path, sep="\t", index=False)
    sov_df.to_csv(sov_path, sep="\t", index=False)
    qseg_count_total.to_csv(qseg_counts_path, sep="\t")
    qseg_distortion_matrix(states).to_csv(qseg_distortion_path, sep="\t")
    _plot_confusion_heatmap(confusion, heatmap_path, heatmap_dpi)

    boundary_report = {
        "scheme": label_column,
        "states": list(states),
        "valid_residues": global_valid,
        "exact_match_count": global_exact,
        "boundary_shift_count": global_boundary,
        "other_error_count": global_valid - global_exact - global_boundary,
        "boundary_tolerance": boundary_tolerance,
    }
    boundary_path.write_text(json.dumps(boundary_report, indent=2), encoding="utf-8")

    summary = {
        "scheme": label_column,
        "states": list(states),
        "total_targets_evaluated": int(len(pairwise_rows)),
        "total_valid_residues": int(global_valid),
        f"exact_{label_column}_accuracy": global_exact / global_valid if global_valid else np.nan,
        f"fuzzy_boundary_{label_column}_accuracy": (global_exact + global_boundary) / global_valid if global_valid else np.nan,
        "masked_missing_truth_residues": int(global_missing_truth),
        "masked_low_plddt_residues": int(global_low_plddt),
        f"global_sov_{label_column}": sov_numerator_total / sov_denominator_total if sov_denominator_total else np.nan,
        "mcc_macro": global_mcc_summary["mcc_macro"],
        "mcc_weighted_by_support": global_mcc_summary["mcc_weighted_by_support"],
        "truth_entropy": global_information["truth_entropy"],
        "prediction_entropy": global_information["prediction_entropy"],
        "joint_entropy": global_information["joint_entropy"],
        "mutual_information": global_information["mutual_information"],
        "information_index": global_information["information_index"],
        f"global_qseg_{label_column}": global_qseg["qseg"],
        "expected_distortion": global_qseg["expected_distortion"],
        "qseg_context_state_count": len(qseg_labels),
        "qseg_counts_file": str(qseg_counts_path.relative_to(paths.reports)),
        "qseg_distortion_matrix_file": str(qseg_distortion_path.relative_to(paths.reports)),
        "sov_per_state": {
            state: (
                sov_per_state[state]["numerator"] / sov_per_state[state]["denominator"]
                if sov_per_state[state]["denominator"]
                else np.nan
            )
            for state in states
        },
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate(config: dict, paths: ProjectPaths) -> dict[str, Any]:
    if not paths.nonredundant_tsv.exists():
        raise FileNotFoundError("Run phase1-dedupe first; nonredundant_targets.tsv is missing.")
    targets = pd.read_csv(paths.nonredundant_tsv, sep="\t")
    use_plddt_mask = bool(config["evaluation"].get("use_plddt_mask", True))
    plddt_threshold = float(config["evaluation"].get("plddt_threshold", 50.0))
    boundary_tolerance = int(config["evaluation"].get("boundary_tolerance", 1))
    heatmap_dpi = int(config["evaluation"].get("heatmap_dpi", 200))
    contact_distance_cutoff = float(config["evaluation"].get("contact_distance_cutoff", 8.0))
    contact_min_sequence_separation = int(config["evaluation"].get("contact_min_sequence_separation", 6))
    configured_chain = str(config["phase2"].get("prediction_chain_id", "first"))
    prediction_chain_id = None if configured_chain == "first" else configured_chain

    paths.reports.mkdir(parents=True, exist_ok=True)
    audit = audit_dssp_assignments(paths)
    summaries = {
        scheme: _evaluate_scheme(
            label_column=scheme,
            states=states,
            targets=targets,
            use_plddt_mask=use_plddt_mask,
            plddt_threshold=plddt_threshold,
            boundary_tolerance=boundary_tolerance,
            heatmap_dpi=heatmap_dpi,
            paths=paths,
        )
        for scheme, states in STATE_SETS.items()
    }
    contact_summary = _evaluate_contacts(
        targets=targets,
        use_plddt_mask=use_plddt_mask,
        plddt_threshold=plddt_threshold,
        distance_cutoff=contact_distance_cutoff,
        min_sequence_separation=contact_min_sequence_separation,
        paths=paths,
        prediction_chain_id=prediction_chain_id,
    )
    _write_evaluation_summary_markdown(paths=paths, summaries=summaries, contact_summary=contact_summary)

    # Preserve the historical top-level Q5 outputs for backward compatibility.
    q5_dir = paths.reports / "q5"
    (paths.reports / "metrics.json").write_text(
        json.dumps(
            {
                "dssp_assignment_audit": audit,
                "q3": summaries["q3"],
                "q5": summaries["q5"],
                "q8": summaries["q8"],
                "contact": contact_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (paths.reports / "boundary_report.json").write_text(
        (q5_dir / "boundary_report.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    pd.read_csv(q5_dir / "class_metrics.tsv", sep="\t").to_csv(paths.class_metrics_tsv, sep="\t", index=False)
    pd.read_csv(q5_dir / "pairwise_metrics.tsv", sep="\t").to_csv(paths.pairwise_metrics_tsv, sep="\t", index=False)
    pd.read_csv(q5_dir / "sov_by_target.tsv", sep="\t").to_csv(paths.sov_by_target_tsv, sep="\t", index=False)
    pd.read_csv(q5_dir / "confusion_counts.tsv", sep="\t", index_col=0).to_csv(paths.confusion_counts_tsv, sep="\t")
    (paths.confusion_heatmap_png).write_bytes((q5_dir / "confusion_matrix.png").read_bytes())

    return {
        "dssp_assignment_audit": audit,
        "q3": summaries["q3"],
        "q5": summaries["q5"],
        "q8": summaries["q8"],
        "contact": contact_summary,
    }
