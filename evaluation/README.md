# Evaluation

`score_labels.py`: portable aligned-label Q3/Q5/Q8 and SOV'99.
Original metric implementations are in `src/ss_upper_limit/secondary_metrics.py`,
`sov.py`, `phase3.py`, `phase5.py`. `cath408/scripts/verify_tertiary408_coordinates.py`
implements native US-align TM-score and C-alpha lDDT coordinate replay.
`homologous_structure_ceiling/run_experiment.py` contains independent ceiling
and contact estimators. `archive/upper_coordinate_contact_ap.py` and
`archive/upper_contact_phase5.py` implement contact scoring. Native multi-model
scoring is in `analysis/extension/scripts/score_extension_native_v3.py`.
TURN geometry/recovery sources are in `turn/` and the extension label/score code.
These implementations may distinguish score generations and masking policies;
do not replace a frozen score with an identically named newer implementation.
See original protocol/inputs before reproducing a publication endpoint.
