from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .constants import Q8_TO_Q3


QSEG_CONTEXT_GROUPS = ("H", "E", "C")


def _nan_if_nonfinite(value: float) -> float:
    return value if math.isfinite(value) else np.nan


def _entropy_from_counts(counts: np.ndarray) -> float:
    total = float(np.asarray(counts, dtype=float).sum())
    if total <= 0:
        return np.nan
    probabilities = np.asarray(counts, dtype=float).ravel() / total
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log(probabilities)))


def binary_mcc_from_counts(*, tp: int, fp: int, fn: int, tn: int) -> float:
    numerator = float(tp * tn - fp * fn)
    denominator = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    if denominator == 0:
        return np.nan
    return _nan_if_nonfinite(numerator / denominator)


def binary_information_index_from_counts(*, tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    confusion = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=("non_contact", "contact"),
        columns=("non_contact", "contact"),
        dtype=float,
    )
    return information_index_from_confusion(confusion)


def information_index_from_confusion(confusion: pd.DataFrame) -> dict[str, float]:
    counts = confusion.to_numpy(dtype=float)
    total = float(counts.sum())
    if total <= 0:
        return {
            "truth_entropy": np.nan,
            "prediction_entropy": np.nan,
            "joint_entropy": np.nan,
            "mutual_information": np.nan,
            "information_index": np.nan,
        }

    truth_entropy = _entropy_from_counts(counts.sum(axis=1))
    prediction_entropy = _entropy_from_counts(counts.sum(axis=0))
    joint_entropy = _entropy_from_counts(counts)
    mutual_information = truth_entropy + prediction_entropy - joint_entropy
    if abs(mutual_information) < 1e-12:
        mutual_information = 0.0
    information_index = mutual_information / truth_entropy if truth_entropy and truth_entropy > 0 else np.nan
    if not pd.isna(information_index):
        information_index = min(1.0, max(0.0, float(information_index)))

    return {
        "truth_entropy": float(truth_entropy),
        "prediction_entropy": float(prediction_entropy),
        "joint_entropy": float(joint_entropy),
        "mutual_information": float(mutual_information),
        "information_index": _nan_if_nonfinite(float(information_index)),
    }


def mcc_per_state_from_confusion(confusion: pd.DataFrame) -> pd.DataFrame:
    total = int(confusion.to_numpy().sum())
    rows: list[dict[str, Any]] = []
    for state in confusion.index:
        true_positive = int(confusion.loc[state, state])
        support = int(confusion.loc[state].sum())
        predicted = int(confusion[state].sum())
        false_positive = predicted - true_positive
        false_negative = support - true_positive
        true_negative = total - true_positive - false_positive - false_negative
        rows.append(
            {
                "state": state,
                "mcc": binary_mcc_from_counts(
                    tp=true_positive,
                    fp=false_positive,
                    fn=false_negative,
                    tn=true_negative,
                ),
            }
        )
    return pd.DataFrame(rows)


def mcc_summary_from_confusion(confusion: pd.DataFrame) -> dict[str, float]:
    per_state = mcc_per_state_from_confusion(confusion)
    if per_state.empty:
        return {"mcc_macro": np.nan, "mcc_weighted_by_support": np.nan}

    support = confusion.sum(axis=1).rename("support").reset_index(drop=True)
    values = per_state["mcc"].astype(float)
    valid = values.notna()
    macro = float(values[valid].mean()) if valid.any() else np.nan
    support_valid = support[valid]
    weighted = (
        float(np.average(values[valid], weights=support_valid))
        if valid.any() and float(support_valid.sum()) > 0
        else np.nan
    )
    return {"mcc_macro": macro, "mcc_weighted_by_support": weighted}


def _state_to_q3_group(state: str) -> str:
    if state in QSEG_CONTEXT_GROUPS:
        return state
    return Q8_TO_Q3.get(state, "C")


def qseg_context_state_labels(states: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{state}_{context.lower()}" for state in states for context in QSEG_CONTEXT_GROUPS)


def contextualize_labels(labels: list[str], states: tuple[str, ...]) -> list[str]:
    state_set = set(states)
    normalized = [label if label in state_set else "C" for label in labels]
    groups = [_state_to_q3_group(label) for label in normalized]
    contextual: list[str] = []
    for index, label in enumerate(normalized):
        own_group = groups[index]
        context = own_group
        if index > 0 and groups[index - 1] != own_group:
            context = groups[index - 1]
        elif index + 1 < len(groups) and groups[index + 1] != own_group:
            context = groups[index + 1]
        contextual.append(f"{label}_{context.lower()}")
    return contextual


def qseg_distortion_matrix(states: tuple[str, ...]) -> pd.DataFrame:
    labels = qseg_context_state_labels(states)
    matrix = pd.DataFrame(1.0, index=labels, columns=labels, dtype=float)
    parsed = {
        label: (label.rsplit("_", 1)[0], label.rsplit("_", 1)[1].upper())
        for label in labels
    }
    for truth_label in labels:
        truth_state, truth_context = parsed[truth_label]
        truth_group = _state_to_q3_group(truth_state)
        for pred_label in labels:
            pred_state, pred_context = parsed[pred_label]
            pred_group = _state_to_q3_group(pred_state)
            if truth_state == pred_state:
                matrix.loc[truth_label, pred_label] = 0.0
            elif truth_group != pred_group and truth_context == pred_group and pred_context == truth_group:
                matrix.loc[truth_label, pred_label] = 0.25
    return matrix


def _contiguous_valid_chunks(valid_mask: list[bool]) -> list[tuple[int, int]]:
    chunks: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(valid_mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            chunks.append((start, index))
            start = None
    if start is not None:
        chunks.append((start, len(valid_mask)))
    return chunks


def qseg_counts(
    truth: list[str],
    prediction: list[str],
    valid_mask: list[bool],
    states: tuple[str, ...],
) -> pd.DataFrame:
    if len(truth) != len(prediction) or len(truth) != len(valid_mask):
        raise ValueError("qseg_counts expects truth, prediction, and valid_mask with the same length.")

    labels = qseg_context_state_labels(states)
    counts = pd.DataFrame(0, index=labels, columns=labels, dtype=int)
    for start, end in _contiguous_valid_chunks(valid_mask):
        truth_context = contextualize_labels(truth[start:end], states)
        pred_context = contextualize_labels(prediction[start:end], states)
        for truth_label, pred_label in zip(truth_context, pred_context, strict=True):
            counts.loc[truth_label, pred_label] += 1
    return counts


def qseg_from_counts(counts: pd.DataFrame, states: tuple[str, ...]) -> dict[str, Any]:
    total = int(counts.to_numpy().sum())
    distortion = qseg_distortion_matrix(states)
    if total == 0:
        return {"qseg": np.nan, "expected_distortion": np.nan, "total_context_states": 0}
    expected_distortion = float((counts.astype(float) / total * distortion).to_numpy().sum())
    return {
        "qseg": _nan_if_nonfinite(1.0 - expected_distortion),
        "expected_distortion": _nan_if_nonfinite(expected_distortion),
        "total_context_states": total,
    }


def qseg_score(
    truth: list[str],
    prediction: list[str],
    valid_mask: list[bool],
    states: tuple[str, ...],
) -> dict[str, Any]:
    counts = qseg_counts(truth, prediction, valid_mask, states)
    result = qseg_from_counts(counts, states)
    result["counts"] = counts
    result["distortion_matrix"] = qseg_distortion_matrix(states)
    return result


def weighted_mean(values: list[float], weights: list[int] | None = None) -> float:
    series = pd.Series(values, dtype=float)
    valid = series.notna()
    if not valid.any():
        return np.nan
    if weights is None:
        return float(series[valid].mean())
    weight_series = pd.Series(weights, dtype=float)
    valid &= weight_series > 0
    if not valid.any():
        return np.nan
    return float(np.average(series[valid], weights=weight_series[valid]))
