from __future__ import annotations

from pathlib import Path

import pandas as pd

from ss_upper_limit.round1 import run_round1


def _write_workspace(root: Path, target_id: str, model_dir: str, rows: list[dict[str, object]]) -> None:
    path = root / model_dir / f"{target_id}.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def test_round1_generates_all_outputs(tmp_path: Path) -> None:
    (tmp_path / "outputs/phase1").mkdir(parents=True)
    pd.DataFrame(
        [
            {"target_id": "T1_A", "sequence": "AAAA", "sequence_length": 4, "release_date": "2024-01-01"},
            {"target_id": "T2_A", "sequence": "AAAA", "sequence_length": 4, "release_date": "2024-01-02"},
        ]
    ).to_csv(tmp_path / "outputs/phase1/nonredundant_targets.tsv", sep="\t", index=False)
    truth_rows = [
        {"target_id": "T1_A", "seq_index": 1, "modeled": True, "q8": "H", "q5": "H", "q3": "H", "plddt": ""},
        {"target_id": "T1_A", "seq_index": 2, "modeled": True, "q8": "E", "q5": "E", "q3": "E", "plddt": ""},
        {"target_id": "T1_A", "seq_index": 3, "modeled": True, "q8": "C", "q5": "C", "q3": "C", "plddt": ""},
        {"target_id": "T1_A", "seq_index": 4, "modeled": True, "q8": "C", "q5": "C", "q3": "C", "plddt": ""},
    ]
    pred_rows = [
        {"target_id": "T1_A", "seq_index": 1, "modeled": True, "q8": "H", "q5": "H", "q3": "H", "plddt": 90},
        {"target_id": "T1_A", "seq_index": 2, "modeled": True, "q8": "E", "q5": "E", "q3": "E", "plddt": 90},
        {"target_id": "T1_A", "seq_index": 3, "modeled": True, "q8": "C", "q5": "C", "q3": "C", "plddt": 20},
        {"target_id": "T1_A", "seq_index": 4, "modeled": True, "q8": "C", "q5": "C", "q3": "C", "plddt": 90},
    ]
    for target_id in ("T1_A", "T2_A"):
        _write_workspace(tmp_path, target_id, "outputs/phase3/dssp_pdb", [dict(row, target_id=target_id) for row in truth_rows])
        for directory in ("outputs/phase3/dssp_af2", "msa_runs/main_run/outputs/phase3/dssp_af2", "esmfold_runs/main_run/outputs/phase3/dssp_af2"):
            _write_workspace(tmp_path, target_id, directory, [dict(row, target_id=target_id) for row in pred_rows])

    result = run_round1(tmp_path, tmp_path / "outputs/analysis/round1", bootstrap_repetitions=10, selected_workspaces={"main_run"})
    assert set(result) == {"manifest", "threshold_sweep", "paired", "bootstrap", "stratification", "leakage_audit", "summary"}
    for path in result.values():
        assert Path(path).exists()
    sweep = pd.read_csv(result["threshold_sweep"], sep="\t")
    assert set(sweep["threshold"]) == {"unmasked", "plddt_30", "plddt_50", "plddt_70", "plddt_90"}
    paired = pd.read_csv(result["paired"], sep="\t")
    assert {"af2", "msa", "esmfold"}.issubset(paired.columns)
