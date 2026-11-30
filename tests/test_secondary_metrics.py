import math

import pandas as pd
import pytest

from ss_upper_limit.secondary_metrics import (
    binary_mcc_from_counts,
    information_index_from_confusion,
    qseg_counts,
    qseg_distortion_matrix,
    qseg_score,
)


def test_information_index_is_one_for_perfect_prediction():
    confusion = pd.DataFrame([[4, 0], [0, 6]], index=["C", "H"], columns=["C", "H"])
    result = information_index_from_confusion(confusion)
    assert result["information_index"] == pytest.approx(1.0)
    assert result["mutual_information"] == pytest.approx(result["truth_entropy"])


def test_information_index_is_zero_for_independent_prediction():
    confusion = pd.DataFrame([[25, 25], [25, 25]], index=["C", "H"], columns=["C", "H"])
    result = information_index_from_confusion(confusion)
    assert result["information_index"] == pytest.approx(0.0)
    assert result["mutual_information"] == pytest.approx(0.0)


def test_mcc_is_nan_when_binary_denominator_is_zero():
    assert math.isnan(binary_mcc_from_counts(tp=0, fp=0, fn=0, tn=10))


def test_qseg_is_one_for_perfect_prediction():
    result = qseg_score(list("HHHEECC"), list("HHHEECC"), [True] * 7, ("H", "E", "C"))
    assert result["qseg"] == pytest.approx(1.0)
    assert result["expected_distortion"] == pytest.approx(0.0)


def test_qseg_boundary_shift_has_smaller_penalty_than_cross_class_error():
    distortion = qseg_distortion_matrix(("H", "E", "C"))
    assert distortion.loc["H_e", "E_h"] == pytest.approx(0.25)
    assert distortion.loc["H_h", "E_e"] == pytest.approx(1.0)


def test_qseg_mask_gap_does_not_create_context_across_gap():
    counts = qseg_counts(list("HHE"), list("HHE"), [True, False, True], ("H", "E", "C"))
    assert counts.loc["H_h", "H_h"] == 1
    assert counts.loc["E_e", "E_e"] == 1
    assert counts.loc["H_e"].sum() == 0
