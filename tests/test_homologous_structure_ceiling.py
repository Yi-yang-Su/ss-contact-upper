from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from homologous_structure_ceiling.run_experiment import (  # noqa: E402
    _alignment_pairs,
    _binary_metrics,
    _identity_bin,
    _temporal_group,
    _structure_refined_pairs,
    StructureData,
)


def test_alignment_pairs_and_identity_bins() -> None:
    assert _alignment_pairs("AC-DE", "ACXDE") == [(0, 0), (1, 1), (2, 3), (3, 4)]
    assert _identity_bin(29.9) == "25-30%"
    assert _identity_bin(35.0) == "35-40%"
    assert _temporal_group("2022-12-31", "2022-12-31") == "pre_cutoff"
    assert _temporal_group("2023-01-01", "2022-12-31") == "post_cutoff"
    assert _temporal_group("", "2022-12-31") == "unknown"


def test_binary_contact_metrics_are_not_accuracy_only() -> None:
    result = _binary_metrics([True, False, True, False], [True, True, False, False])
    assert result["true_contacts"] == 2
    assert result["predicted_contacts"] == 2
    assert result["shared_contacts"] == 1
    assert result["contact_f1"] == 0.5
    assert result["contact_jaccard"] == 1 / 3


def test_structure_refined_alignment_returns_monotonic_pairs() -> None:
    left = StructureData(
        "ACDE",
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
    )
    right = StructureData(
        "ACDE",
        np.asarray([[4.0, 2.0, 0.0], [4.0, 3.0, 0.0], [4.0, 4.0, 0.0], [4.0, 5.0, 0.0]]),
        np.asarray([[4.0, 2.0, 0.0], [4.0, 3.0, 0.0], [4.0, 4.0, 0.0], [4.0, 5.0, 0.0]]),
    )
    pairs = _structure_refined_pairs(left, right, iterations=2)
    assert pairs
    assert all(a < b and c < d for (a, c), (b, d) in zip(pairs, pairs[1:]))
