from pathlib import Path

import pandas as pd

from ss_upper_limit.round2 import run_round2


def test_round2_pair_ceiling(tmp_path: Path) -> None:
    pairs = tmp_path / "pairs.tsv"
    pd.DataFrame([
        {
            "pair_id": "p1", "dataset": "synthetic", "family_id": "fam1", "query_id": "q", "reference_id": "r", "alignment_type": "sequence",
            "query_sequence": "AAAA-CC", "reference_sequence": "A-AAAAC", "query_q3": "HHHE-CC", "reference_q3": "HHHEECC", "query_q5": "HHHE-CC", "reference_q5": "HHHEECC", "query_q8": "HHHE-CC", "reference_q8": "HHHEECC",
        },
        {
            "pair_id": "p2", "dataset": "synthetic", "family_id": "fam1", "query_id": "q2", "reference_id": "r2", "alignment_type": "structure",
            "query_sequence": "AAAA", "reference_sequence": "AAAA", "query_q3": "HECC", "reference_q3": "HEHC", "query_q5": "HECC", "reference_q5": "HEHC", "query_q8": "HECC", "reference_q8": "HEHC",
        },
    ]).to_csv(pairs, sep="\t", index=False)
    result = run_round2(pairs, tmp_path / "round2", bootstrap_repetitions=10)
    assert set(result) == {"pair_metrics", "by_identity", "by_family", "bootstrap", "metadata", "summary"}
    metrics = pd.read_csv(result["pair_metrics"], sep="\t")
    assert len(metrics) == 6
    assert set(metrics["scheme"]) == {"q3", "q5", "q8"}
    ci = pd.read_csv(result["bootstrap"], sep="\t")
    assert set(ci["bootstrap_unit"]) == {"family"}

