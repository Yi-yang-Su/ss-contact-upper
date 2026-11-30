from pathlib import Path

import pandas as pd

from ss_upper_limit.round2_prepare import prepare_round2


def test_round2_prepare_domains_and_pairs(tmp_path: Path) -> None:
    dssp = tmp_path / "a.tsv"
    pd.DataFrame(
        [
            {"seq_index": 1, "q8": "H", "q5": "H", "q3": "H"},
            {"seq_index": 2, "q8": "H", "q5": "H", "q3": "H"},
            {"seq_index": 3, "q8": "E", "q5": "E", "q3": "E"},
            {"seq_index": 4, "q8": "C", "q5": "C", "q3": "C"},
        ]
    ).to_csv(dssp, sep="\t", index=False)
    annotation = tmp_path / "annotations.tsv"
    pd.DataFrame(
        [
            {"domain_id": "d1", "target_id": "t1", "family_id": "f1", "dataset": "scope", "sequence": "AAEC", "domain_start": 1, "domain_end": 4, "dssp_path": str(dssp)},
            {"domain_id": "d2", "target_id": "t2", "family_id": "f1", "dataset": "scope", "sequence": "ADEC", "domain_start": 1, "domain_end": 4, "dssp_path": str(dssp)},
        ]
    ).to_csv(annotation, sep="\t", index=False)
    result = prepare_round2(annotation, tmp_path / "prepared", project_root=tmp_path)
    domains = pd.read_csv(result["domain_manifest"], sep="\t")
    pairs = pd.read_csv(result["canonical_pairs"], sep="\t")
    assert len(domains) == 2
    assert len(pairs) == 2
    assert set(pairs["alignment_method"]) == {"needleman_wunsch", "smith_waterman"}
    assert all(pairs["query_q3"].str.len() == pairs["reference_q3"].str.len())
