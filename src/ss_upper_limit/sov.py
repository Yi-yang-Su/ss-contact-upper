from __future__ import annotations

from typing import Iterable

from .constants import Q5_STATES


def _segments(labels: list[str], state: str) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for index, label in enumerate(labels):
        if label == state and start is None:
            start = index
        elif label != state and start is not None:
            segments.append((start, index))
            start = None
    if start is not None:
        segments.append((start, len(labels)))
    return segments


def _length(segment: tuple[int, int]) -> int:
    return segment[1] - segment[0]


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _union(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(a[1], b[1]) - min(a[0], b[0])


def _delta(a: tuple[int, int], b: tuple[int, int]) -> int:
    minov = _overlap(a, b)
    maxov = _union(a, b)
    return min(maxov - minov, minov, _length(a) // 2, _length(b) // 2)


def _best_overlap_segment(true_segment: tuple[int, int], predicted_segments: list[tuple[int, int]]):
    overlapping = [segment for segment in predicted_segments if _overlap(true_segment, segment) > 0]
    if not overlapping:
        return None
    return max(
        overlapping,
        key=lambda predicted: (
            _overlap(true_segment, predicted),
            ((_overlap(true_segment, predicted) + _delta(true_segment, predicted)) / _union(true_segment, predicted)),
        ),
    )


def compute_sov(
    true_labels: Iterable[str],
    pred_labels: Iterable[str],
    states: tuple[str, ...] = Q5_STATES,
) -> dict[str, object]:
    truth = list(true_labels)
    prediction = list(pred_labels)
    if len(truth) != len(prediction):
        raise ValueError("SOV expects two sequences of the same length.")

    per_state: dict[str, dict[str, float]] = {}
    numerator_total = 0.0
    denominator_total = 0.0
    for state in states:
        true_segments = _segments(truth, state)
        pred_segments = _segments(prediction, state)
        numerator = 0.0
        denominator = 0.0
        for true_segment in true_segments:
            denominator += _length(true_segment)
            predicted_segment = _best_overlap_segment(true_segment, pred_segments)
            if predicted_segment is None:
                continue
            minov = _overlap(true_segment, predicted_segment)
            maxov = _union(true_segment, predicted_segment)
            numerator += ((_overlap(true_segment, predicted_segment) + _delta(true_segment, predicted_segment)) / maxov) * _length(
                true_segment
            )
        score = numerator / denominator if denominator else float("nan")
        per_state[state] = {
            "numerator": numerator,
            "denominator": denominator,
            "score": score,
        }
        numerator_total += numerator
        denominator_total += denominator

    overall = numerator_total / denominator_total if denominator_total else float("nan")
    return {
        "overall": overall,
        "numerator_total": numerator_total,
        "denominator_total": denominator_total,
        "per_state": per_state,
    }

def compute_sov99(
    true_labels: Iterable[str],
    pred_labels: Iterable[str],
    states: tuple[str, ...] = Q5_STATES,
) -> dict[str, object]:
    """Return the revised Zemla et al. SOV'99 score as a 0-1 fraction."""
    truth = list(true_labels)
    prediction = list(pred_labels)
    if len(truth) != len(prediction):
        raise ValueError("SOV'99 expects two sequences of the same length.")
    per_state: dict[str, dict[str, float]] = {}
    numerator_total = 0.0
    denominator_total = 0.0
    for state in states:
        observed = _segments(truth, state)
        predicted = _segments(prediction, state)
        pairs = [(a, b) for a in observed for b in predicted if _overlap(a, b) > 0]
        paired_observed = {a for a, _ in pairs}
        numerator = 0.0
        denominator = sum(_length(a) for a, _ in pairs) + sum(
            _length(a) for a in observed if a not in paired_observed
        )
        for a, b in pairs:
            minov = _overlap(a, b)
            maxov = _union(a, b)
            delta = min(maxov - minov, minov, _length(a) // 2, _length(b) // 2)
            numerator += ((minov + delta) / maxov) * _length(a)
        score = numerator / denominator if denominator else float("nan")
        per_state[state] = {"numerator": numerator, "denominator": float(denominator), "score": score}
        numerator_total += numerator
        denominator_total += denominator
    overall = numerator_total / denominator_total if denominator_total else float("nan")
    return {"overall": overall, "numerator_total": numerator_total,
            "denominator_total": denominator_total, "per_state": per_state}

