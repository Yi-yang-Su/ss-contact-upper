from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .constants import STRUCTURE_SUFFIXES
from .paths import ProjectPaths
from .rcsb import RCSBClient
from .utils import format_command, run_command


def _load_targets(paths: ProjectPaths) -> pd.DataFrame:
    if not paths.nonredundant_tsv.exists():
        raise FileNotFoundError("Run phase1-dedupe first; nonredundant_targets.tsv is missing.")
    return pd.read_csv(paths.nonredundant_tsv, sep="\t")


def download_pdb_structures(config: dict, paths: ProjectPaths) -> pd.DataFrame:
    paths.ensure()
    targets = _load_targets(paths)
    client = RCSBClient(int(config["dataset"]["request_timeout_seconds"]))
    entry_ids = sorted(set(targets["entry_id"]))
    max_workers = int(config["dataset"].get("max_workers", 8))

    records: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(client.download_cif, entry_id, paths.pdb_structures / f"{entry_id}.cif"): entry_id
            for entry_id in entry_ids
        }
        for future in as_completed(futures):
            entry_id = futures[future]
            structure_file = future.result()
            records.append(
                {
                    "entry_id": entry_id,
                    "structure_file": str(structure_file.resolve()),
                }
            )
    dataframe = pd.DataFrame(records).sort_values("entry_id").reset_index(drop=True)
    dataframe.to_csv(paths.pdb_manifest_tsv, sep="\t", index=False)
    return dataframe


def _prediction_file_candidates(root: Path, target_id: str) -> list[Path]:
    candidates: list[Path] = []
    for suffix in STRUCTURE_SUFFIXES:
        candidates.extend(root.rglob(f"{target_id}*{suffix}"))
    return sorted(set(candidates), key=_prediction_sort_key)


def _prediction_sort_key(path: Path) -> tuple[int, int, str]:
    name = path.name.lower()
    score = 0
    if "rank_001" in name or "rank_1" in name or "ranked_0" in name:
        score += 50
    if "relaxed" in name:
        score += 10
    if path.suffix.lower() == ".pdb":
        score += 5
    return (-score, len(name), name)


def _prediction_file_matches_target(path: Path, target_id: str) -> bool:
    name = path.name
    if not name.startswith(target_id):
        return False
    remainder = name[len(target_id) :]
    return not remainder or remainder[0] in "_-."


def _write_index_records(path: Path, records: list[dict[str, str]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    pd.DataFrame(records).to_csv(temporary, sep="\t", index=False)
    temporary.replace(path)


def _prediction_inventory(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def index_prediction_outputs(paths: ProjectPaths) -> pd.DataFrame:
    targets = _load_targets(paths)
    target_ids = [str(target_id) for target_id in targets["target_id"]]
    prediction_files = sorted(
        {
            path
            for suffix in STRUCTURE_SUFFIXES
            for path in paths.predicted_structures.rglob(f"*{suffix}")
        },
        key=_prediction_sort_key,
    )
    partial_path = paths.phase2 / "prediction_manifest.partial.tsv"
    partial_meta_path = paths.phase2 / "prediction_manifest.partial.json"
    inventory = _prediction_inventory(prediction_files)
    target_id_set = set(target_ids)
    partial_by_target: dict[str, dict[str, str]] = {}
    if partial_path.exists() and partial_meta_path.exists():
        try:
            metadata = json.loads(partial_meta_path.read_text(encoding="utf-8"))
            if (
                metadata.get("target_count") == len(target_ids)
                and metadata.get("inventory") == inventory
            ):
                partial = pd.read_csv(partial_path, sep="\t")
                partial_by_target = {
                    str(row.target_id): {
                        str(column): str(getattr(row, column))
                        for column in partial.columns
                    }
                    for row in partial.itertuples(index=False)
                    if str(row.target_id) in target_id_set
                }
                print(
                    f"phase2-index resume: {len(partial_by_target)}/{len(target_ids)} records loaded",
                    flush=True,
                )
            else:
                partial_path.unlink(missing_ok=True)
                partial_meta_path.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            partial_path.unlink(missing_ok=True)
            partial_meta_path.unlink(missing_ok=True)
    elif partial_path.exists() or partial_meta_path.exists():
        partial_path.unlink(missing_ok=True)
        partial_meta_path.unlink(missing_ok=True)

    partial_meta_path.write_text(
        json.dumps(
            {
                "target_count": len(target_ids),
                "inventory": inventory,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    records: list[dict[str, str]] = []
    for index, row in enumerate(targets.itertuples(index=False), start=1):
        target_id = str(row.target_id)
        if target_id in partial_by_target:
            record = partial_by_target[target_id]
        else:
            candidates = [
                path
                for path in prediction_files
                if _prediction_file_matches_target(path, target_id)
            ]
            chosen = candidates[0] if candidates else None
            record = {
                "target_id": target_id,
                "predicted_file": str(chosen.resolve()) if chosen else "",
                "status": "ok" if chosen else "missing",
            }
        records.append(record)
        if index == 1 or index % 50 == 0 or index == len(targets):
            print(
                f"phase2-index progress: {index}/{len(targets)}",
                flush=True,
            )
        if index % 50 == 0 or index == len(targets):
            _write_index_records(partial_path, records)
    dataframe = pd.DataFrame(records)
    _write_index_records(paths.prediction_manifest_tsv, records)
    partial_path.unlink(missing_ok=True)
    partial_meta_path.unlink(missing_ok=True)
    return dataframe


def run_prediction_batch(config: dict, paths: ProjectPaths) -> pd.DataFrame:
    paths.ensure()
    command_template: Iterable[str] = config["phase2"].get("prediction_command", [])
    if not command_template:
        raise ValueError("No [phase2].prediction_command is configured.")
    timeout = int(config["phase2"].get("prediction_timeout_seconds", 0)) or None
    command = format_command(
        list(command_template),
        input_fasta=str(paths.nonredundant_fasta),
        output_dir=str(paths.predicted_structures),
    )
    run_command(command, cwd=paths.root, timeout=timeout)
    return index_prediction_outputs(paths)
