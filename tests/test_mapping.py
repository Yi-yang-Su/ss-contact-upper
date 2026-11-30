from ss_upper_limit.constants import DSSP_TO_Q8, Q8_TO_Q3, Q8_TO_Q5


def test_q8_to_q5_mapping_matches_protocol():
    assert DSSP_TO_Q8["H"] == "H"
    assert DSSP_TO_Q8["B"] == "B"
    assert DSSP_TO_Q8["P"] == "C"
    assert DSSP_TO_Q8["-"] == "C"
    assert Q8_TO_Q5["H"] == "H"
    assert Q8_TO_Q5["B"] == "C"
    assert Q8_TO_Q5["E"] == "E"
    assert Q8_TO_Q5["G"] == "G"
    assert Q8_TO_Q5["T"] == "T"
    assert Q8_TO_Q5["I"] == "H"
    assert Q8_TO_Q5["C"] == "C"
    assert Q8_TO_Q5["S"] == "C"
    assert Q8_TO_Q3["H"] == "H"
    assert Q8_TO_Q3["G"] == "H"
    assert Q8_TO_Q3["I"] == "H"
    assert Q8_TO_Q3["E"] == "E"
    assert Q8_TO_Q3["B"] == "E"
    assert Q8_TO_Q3["T"] == "C"
    assert Q8_TO_Q3["S"] == "C"
    assert Q8_TO_Q3["C"] == "C"
