import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ss_upper_limit.paths import build_paths
from ss_upper_limit.phase3 import _load_benchmark_truth_models
from ss_upper_limit.phase5 import (
    _normalize_dssp_table,
    audit_dssp_assignments,
    build_masked_alignment,
    class_metrics_from_confusion,
    classify_boundary_shifts,
    compute_contact_metrics,
    compute_confusion_matrix,
)


def test_masked_alignment_removes_missing_truth_and_low_plddt():
    truth = pd.DataFrame(
        {
            "seq_index": [1, 2, 3, 4],
            "seqres_aa": list("AAAA"),
            "modeled": [True, False, True, True],
            "q5": ["H", None, "E", "C"],
            "q3": ["H", None, "E", "C"],
            "q8": ["H", None, "E", "C"],
            "raw_dssp": ["H", None, "E", " "],
            "plddt": [None, None, None, None],
        }
    )
    pred = pd.DataFrame(
        {
            "seq_index": [1, 2, 3, 4],
            "seqres_aa": list("AAAA"),
            "modeled": [True, True, True, True],
            "q5": ["H", "C", "E", "T"],
            "q3": ["H", "C", "E", "C"],
            "q8": ["H", "C", "E", "T"],
            "raw_dssp": ["H", " ", "E", "T"],
            "plddt": [90.0, 90.0, 49.0, 95.0],
        }
    )
    aligned = build_masked_alignment(truth, pred, label_column="q5", use_plddt_mask=True, plddt_threshold=50.0)
    assert aligned["valid"].tolist() == [True, False, False, True]


def test_boundary_shift_classification_counts_neighbor_match():
    truth = list("CHHC")
    pred = list("CCHH")
    valid = [True, True, True, True]
    exact, boundary = classify_boundary_shifts(truth, pred, valid, radius=1)
    assert exact.sum() == 2
    assert boundary.sum() == 2


def test_confusion_matrix_shape_is_q5():
    confusion = compute_confusion_matrix(["H", "E", "C"], ["H", "C", "C"], ("H", "G", "E", "T", "C"))
    assert confusion.shape == (5, 5)
    assert confusion.loc["H", "H"] == 1
    assert confusion.loc["E", "C"] == 1
    metrics = class_metrics_from_confusion(confusion).set_index("state")
    assert metrics.loc["C", "accuracy"] == pytest.approx(2 / 3)
    assert metrics.loc["C", "f1"] == pytest.approx(2 / 3)


def test_compute_contact_metrics_reports_recall_and_top_l_precisions():
    metrics = compute_contact_metrics(
        seq_indices=np.asarray([1, 2, 3, 4, 5]),
        truth_coords=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
                [20.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        pred_coords=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [13.0, 0.0, 0.0],
                [20.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        sequence_length=5,
        distance_cutoff=3.5,
        min_sequence_separation=2,
        block_size=2,
    )

    assert metrics["candidate_pair_count"] == 6
    assert metrics["true_contact_count"] == 1
    assert metrics["predicted_contact_count"] == 2
    assert metrics["shared_contact_count"] == 1
    assert metrics["true_negative_count"] == 4
    assert metrics["actual_accuracy"] == pytest.approx(5 / 6)
    assert metrics["true_contact_recall"] == pytest.approx(1.0)
    assert metrics["predicted_contact_precision"] == pytest.approx(0.5)
    assert metrics["contact_f1"] == pytest.approx(2 / 3)
    assert metrics["contact_mcc"] == pytest.approx(4 / np.sqrt(40))
    assert 0.0 <= metrics["contact_qinf"] <= 1.0
    assert metrics["top_k"]["top_l10"]["precision"] == pytest.approx(1.0)
    assert metrics["top_k"]["top_l5"]["precision"] == pytest.approx(1.0)
    assert metrics["top_k"]["top_l2"]["precision"] == pytest.approx(0.5)
    assert metrics["top_k"]["top_l2"]["mcc"] == pytest.approx(4 / np.sqrt(40))
    assert 0.0 <= metrics["top_k"]["top_l2"]["qinf"] <= 1.0
    assert metrics["top_k"]["top_l"]["precision"] == pytest.approx(0.2)
    assert metrics["range_metrics"]["short"]["candidate_pair_count"] == 0


def test_compute_contact_metrics_reports_sequence_range_metrics():
    metrics = compute_contact_metrics(
        seq_indices=np.asarray([1, 7, 13, 30]),
        truth_coords=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [20.0, 0.0, 0.0],
                [23.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        pred_coords=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
                [20.0, 0.0, 0.0],
                [22.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        ),
        sequence_length=40,
        distance_cutoff=3.5,
        min_sequence_separation=6,
        block_size=2,
    )

    assert metrics["range_metrics"]["short"]["candidate_pair_count"] == 2
    assert metrics["range_metrics"]["short"]["actual_accuracy"] == pytest.approx(0.5)
    assert metrics["range_metrics"]["short"]["contact_f1"] == pytest.approx(0.0)
    assert metrics["range_metrics"]["medium"]["candidate_pair_count"] == 3
    assert metrics["range_metrics"]["medium"]["actual_accuracy"] == pytest.approx(1.0)
    assert metrics["range_metrics"]["medium"]["top_k"]["top_l10"]["precision"] == pytest.approx(1 / 3)
    assert metrics["range_metrics"]["long"]["candidate_pair_count"] == 1
    assert metrics["range_metrics"]["long"]["actual_accuracy"] == pytest.approx(1.0)


def test_dssp_audit_flags_illegal_unmodeled_mapping(tmp_path: Path):
    paths = build_paths(tmp_path)
    paths.ensure()
    table = pd.DataFrame(
        {
            "target_id": ["X"] * 3,
            "source": ["pdb"] * 3,
            "structure_file": ["foo"] * 3,
            "chain_id": ["A"] * 3,
            "seq_index": [1, 2, 3],
            "seqres_aa": list("AAA"),
            "modeled": [True, False, True],
            "raw_dssp": ["H", None, "E"],
            "q8": ["H", "C", "E"],
            "q5": ["H", "C", "E"],
            "q3": ["H", "C", "E"],
            "plddt": [None, None, None],
        }
    )
    table.to_csv(paths.dssp_pdb / "X.tsv", sep="\t", index=False)
    audit = audit_dssp_assignments(paths)
    assert audit["sources"]["pdb"]["unmodeled_with_labels"] == 1


def test_normalize_dssp_table_backfills_legacy_truth_fields():
    legacy = pd.DataFrame(
        {
            "seq_index": [3, 1, 2],
            "seqres_aa": list("AAA"),
            "q8": ["E", "H", "C"],
        }
    )
    normalized = _normalize_dssp_table(legacy)
    assert normalized["seq_index"].tolist() == [1, 2, 3]
    assert normalized["raw_dssp"].tolist() == ["H", "C", "E"]
    assert normalized["q5"].tolist() == ["H", "C", "E"]
    assert normalized["q3"].tolist() == ["H", "C", "E"]
    assert normalized["modeled"].tolist() == [True, True, True]
    assert normalized["plddt"].isna().all()


@pytest.mark.parametrize("dataset", ["casp13_run", "casp14_run", "casp15_run"])
def test_casp_truth_dssp_tables_normalize_cleanly(dataset: str):
    repo_root = Path(__file__).resolve().parents[1]
    truth_dir = repo_root / "benchmarks" / dataset / "outputs" / "phase3" / "dssp_pdb"
    files = sorted(truth_dir.glob("*.tsv"))
    assert files, f"missing benchmark truth DSSP tables under {truth_dir}"

    for table in files:
        normalized = _normalize_dssp_table(pd.read_csv(table, sep="\t"))
        assert normalized["modeled"].any(), f"{table} has no modeled residues"
        modeled = normalized["modeled"].astype(bool)
        assert not (modeled & normalized["q8"].isna()).any(), f"{table} lost q8 labels after normalization"
        assert not (modeled & normalized["q5"].isna()).any(), f"{table} lost q5 labels after normalization"
        assert not (modeled & normalized["q3"].isna()).any(), f"{table} lost q3 labels after normalization"
        assert not ((~modeled) & normalized[["raw_dssp", "q8", "q5", "q3"]].notna().any(axis=1)).any(), (
            f"{table} contains labeled unmodeled residues"
        )


def test_load_benchmark_truth_models_resolves_ts115_auth_chain_fallback():
    repo_root = Path(__file__).resolve().parents[1]
    structure_file = repo_root / "benchmarks" / "ts115_run" / "outputs" / "phase2" / "pdb_structures" / "5FX8.cif"
    if not structure_file.exists():
        pytest.skip(f"missing benchmark truth structure {structure_file}")

    model, numbering_chain_id, residue_index_map = _load_benchmark_truth_models(
        structure_file,
        label_chain_id="U",
        auth_chain_id="U",
    )

    assert numbering_chain_id == "U"
    assert "U" in model.child_dict
    assert residue_index_map
