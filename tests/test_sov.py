from ss_upper_limit.sov import compute_sov


def test_sov_is_one_for_perfect_match():
    result = compute_sov(list("HHHCCEE"), list("HHHCCEE"))
    assert result["overall"] == 1.0


def test_sov_drops_for_segment_break():
    result = compute_sov(list("HHHHCC"), list("HHCCHH"))
    assert 0.0 <= result["overall"] < 1.0

