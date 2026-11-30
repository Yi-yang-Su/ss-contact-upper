from __future__ import annotations

# Canonical Q8 states used for reporting. Newer DSSP/mkdssp builds may emit
# additional labels such as P (polyproline helix) or blank/coil markers.
DSSP_TO_Q8 = {
    "H": "H",
    "B": "B",
    "E": "E",
    "G": "G",
    "I": "I",
    "T": "T",
    "S": "S",
    "P": "C",
    "C": "C",
    "-": "C",
    " ": "C",
    "": "C",
}

Q8_STATES = ("H", "B", "E", "G", "I", "T", "S", "C")

Q8_TO_Q5 = {
    "H": "H",
    "E": "E",
    "G": "G",
    "T": "T",
    "I": "H",
    "B": "C",
    "S": "C",
    "C": "C",
}

Q8_TO_Q3 = {
    "H": "H",
    "G": "H",
    "I": "H",
    "E": "E",
    "B": "E",
    "T": "C",
    "S": "C",
    "C": "C",
}

Q5_STATES = ("H", "G", "E", "T", "C")
Q3_STATES = ("H", "E", "C")
STATE_SETS = {
    "q3": Q3_STATES,
    "q5": Q5_STATES,
    "q8": Q8_STATES,
}
STRUCTURE_SUFFIXES = (".cif", ".mmcif", ".pdb")
