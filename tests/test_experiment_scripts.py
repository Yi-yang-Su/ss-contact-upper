from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "homologous_structure_ceiling"


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a3m_truncation_keeps_query_first() -> None:
    module = load("truncate_a3m_test", "truncate_a3m.py")
    text = ">query\nACDE\n>h1\nAC-E\n>h2\nA--E\n"
    assert module.truncate(text, 1) == ">query\nACDE\n"
    assert module.truncate(text, 2).count(">") == 2


def test_a3m_audit_reports_depth_and_gaps(tmp_path: Path) -> None:
    module = load("audit_a3m_test", "audit_a3m_features.py")
    path = tmp_path / "x.a3m"
    path.write_text(">query\nACDE\n>h1\nAC-E\n", encoding="utf-8")
    result = module.audit(path)
    assert result["msa_depth"] == 2
    assert result["target_id"] == "x"
    assert result["query_length"] == 4
    assert result["gap_fraction"] > 0


def test_feature_audit_records_af2_shapes(tmp_path: Path) -> None:
    module = load("audit_af2_features_test", "audit_af2_features.py")
    fasta = tmp_path / "x.fasta"
    fasta.write_text(">x\nACDE\n", encoding="utf-8")
    a3m = tmp_path / "x.a3m"
    a3m.write_text(">x\nACDE\n", encoding="utf-8")
    output = tmp_path / "audit.tsv"
    import subprocess, sys
    subprocess.run([sys.executable, str(SCRIPT_DIR / "audit_af2_features.py"), "--subset-fasta", str(fasta), "--a3m-dir", str(tmp_path), "--condition", "x", "--output", str(output), "--no-msa"], check=True)
    text = output.read_text(encoding="utf-8")
    assert "msa_shape" in text
    assert "(1, 4)" in text
    assert "deletion_matrix_int_shape" in text
    assert "msa_mask_sum" in text


def test_feature_audit_accepts_colabfold_metadata_header() -> None:
    module = load("audit_af2_colabfold_header_test", "audit_af2_features.py")
    a3m = "#4\t1\n>101\nACDE\n"
    assert module.colabfold_a3m(a3m) == ">101\nACDE\n"


def test_ceiling_alignment_uses_ceiling_identity_bins() -> None:
    module = load("ceiling_alignment_bins_test", "summarize_ceiling_alignment.py")
    assert module.identity_bin(9.9) == "0-10%"
    assert module.identity_bin(10.0) == "10-15%"
    assert module.identity_bin(29.9) == "25-30%"
