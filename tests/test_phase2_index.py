from __future__ import annotations

from pathlib import Path

import pandas as pd

from ss_upper_limit.paths import build_paths
from ss_upper_limit.phase2 import _prediction_inventory, index_prediction_outputs


def test_phase2_index_does_not_confuse_prefix_targets(tmp_path: Path):
    paths = build_paths(tmp_path)
    paths.ensure()
    pd.DataFrame({"target_id": ["T1", "T10"]}).to_csv(paths.nonredundant_tsv, sep="\t", index=False)
    first = paths.predicted_structures / "T1_unrelaxed_rank_001.pdb"
    second = paths.predicted_structures / "T10_unrelaxed_rank_001.pdb"
    first.write_text("ATOM\n", encoding="utf-8")
    second.write_text("ATOM\n", encoding="utf-8")

    manifest = index_prediction_outputs(paths).set_index("target_id")

    assert manifest.loc["T1", "predicted_file"] == str(first.resolve())
    assert manifest.loc["T10", "predicted_file"] == str(second.resolve())


def test_phase2_index_resumes_from_partial_manifest(tmp_path: Path):
    paths = build_paths(tmp_path)
    paths.ensure()
    targets = ["A", "B", "C"]
    pd.DataFrame({"target_id": targets}).to_csv(paths.nonredundant_tsv, sep="\t", index=False)
    files = []
    for target in targets:
        path = paths.predicted_structures / f"{target}_rank_001.pdb"
        path.write_text("ATOM\n", encoding="utf-8")
        files.append(path)

    prediction_files = sorted(files, key=lambda path: path.name)
    partial = pd.DataFrame(
        [{"target_id": "A", "predicted_file": str(files[0].resolve()), "status": "ok"}]
    )
    partial.to_csv(paths.phase2 / "prediction_manifest.partial.tsv", sep="\t", index=False)
    (paths.phase2 / "prediction_manifest.partial.json").write_text(
        '{"target_count": 3, "inventory": "' + _prediction_inventory(prediction_files) + '"}\n',
        encoding="utf-8",
    )

    manifest = index_prediction_outputs(paths)

    assert manifest["status"].tolist() == ["ok", "ok", "ok"]
    assert not (paths.phase2 / "prediction_manifest.partial.tsv").exists()
    assert not (paths.phase2 / "prediction_manifest.partial.json").exists()
