from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 runtime compatibility for local workflows.
    import tomli as tomllib

DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": {
        "release_date_start": "2023-01-01",
        "release_date_end": "2025-12-31",
        "experimental_method": "X-RAY DIFFRACTION",
        "resolution_max": 2.0,
        "protein_only": True,
        "monomer_only": True,
        "protein_instance_count": 1,
        "min_sequence_length": 30,
        "max_sequence_length": 4096,
        "page_size": 250,
        "request_timeout_seconds": 60,
        "max_workers": 8,
    },
    "dedup": {
        "tool": "mmseqs",
        "identity": 0.25,
        "coverage": 0.8,
        "cov_mode": 0,
        "cluster_mode": 2,
        "mmseqs_binary": "mmseqs",
        "cd_hit_binary": "cd-hit",
    },
    "phase2": {
        "structure_format": "cif",
        "prediction_command": ["colabfold_batch", "{input_fasta}", "{output_dir}"],
        "prediction_timeout_seconds": 0,
        "prediction_chain_id": "first",
    },
    "dssp": {
        "executable": "mkdssp",
        "allow_fallback_to_dssp": True,
    },
    "evaluation": {
        "use_plddt_mask": True,
        "plddt_threshold": 50.0,
        "boundary_tolerance": 1,
        "heatmap_dpi": 200,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    with path.open("rb") as handle:
        user_config = tomllib.load(handle)
    config = _deep_merge(DEFAULT_CONFIG, user_config)
    config["_config_path"] = path
    config["_project_root"] = path.parent
    return config
