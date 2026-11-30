from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pandas as pd
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.DSSP import DSSP
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.Polypeptide import is_aa

from .constants import DSSP_TO_Q8, Q8_TO_Q3, Q8_TO_Q5
from .paths import ProjectPaths
from .utils import resolve_dssp_executable


def _normalize_chain_id(value: Any) -> str | None:
    token = str(value).strip()
    if not token or token.lower() == "nan" or token in {".", "?"}:
        return None
    return token


def _load_targets(paths: ProjectPaths) -> pd.DataFrame:
    if not paths.nonredundant_tsv.exists():
        raise FileNotFoundError("Run phase1-dedupe first; nonredundant_targets.tsv is missing.")
    return pd.read_csv(paths.nonredundant_tsv, sep="\t")


def _load_prediction_manifest(paths: ProjectPaths) -> pd.DataFrame:
    if not paths.prediction_manifest_tsv.exists():
        raise FileNotFoundError("Run phase2-index or phase2-predict first; prediction_manifest.tsv is missing.")
    return pd.read_csv(paths.prediction_manifest_tsv, sep="\t")


def _load_pdb_manifest(paths: ProjectPaths) -> pd.DataFrame | None:
    if not paths.pdb_manifest_tsv.exists():
        return None
    return pd.read_csv(paths.pdb_manifest_tsv, sep="\t")


def _parse_structure(
    structure_path: Path,
    *,
    auth_chains: bool = False,
    auth_residues: bool = False,
):
    suffix = structure_path.suffix.lower()
    if suffix in {".cif", ".mmcif"}:
        parser = MMCIFParser(
            auth_chains=auth_chains,
            auth_residues=auth_residues,
            QUIET=True,
        )
    else:
        parser = PDBParser(QUIET=True)
    structure = parser.get_structure(structure_path.stem, str(structure_path))
    model = next(structure.get_models())
    return model


def _get_chain(model, chain_id: str | None):
    if chain_id:
        return model[chain_id]
    return next(model.get_chains())


def _resolve_chain_id(
    model,
    *,
    preferred_ids: list[str | None],
    expected_polymer_residue_count: int | None = None,
) -> str:
    for candidate in preferred_ids:
        if candidate and candidate in model.child_dict:
            return candidate

    if expected_polymer_residue_count is not None:
        matches = [
            chain.id
            for chain in model.get_chains()
            if len(_polymer_residues(chain)) == expected_polymer_residue_count
        ]
        if len(matches) == 1:
            return matches[0]

    chain_ids = [chain.id for chain in model.get_chains()]
    if len(chain_ids) == 1:
        return chain_ids[0]

    requested = [candidate for candidate in preferred_ids if candidate]
    raise KeyError(
        f"Could not resolve chain from requested={requested or ['<first>']} "
        f"available={chain_ids} expected_polymer_residue_count={expected_polymer_residue_count}"
    )


def _extract_plddt(chain) -> dict[int, float]:
    plddt: dict[int, float] = {}
    for residue in chain:
        if residue.id[0] != " " or not is_aa(residue, standard=False):
            continue
        seq_index = int(residue.id[1])
        atom = residue["CA"] if "CA" in residue else next(residue.get_atoms())
        plddt[seq_index] = float(atom.bfactor)
    return plddt


def _polymer_residues(chain) -> list:
    return [
        residue
        for residue in chain
        if residue.id[0] == " " and is_aa(residue, standard=False)
    ]


def _resolve_label_chain_id_from_mmcif(
    structure_file: Path,
    auth_chain_id: str | None,
) -> str | None:
    if auth_chain_id is None or structure_file.suffix.lower() not in {".cif", ".mmcif"}:
        return None

    mmcif = MMCIF2Dict(str(structure_file))
    asym_ids = mmcif.get("_pdbx_poly_seq_scheme.asym_id", [])
    strand_ids = mmcif.get("_pdbx_poly_seq_scheme.pdb_strand_id", [])
    if not asym_ids or not strand_ids:
        return None

    matches: set[str] = set()
    for label_chain_id, strand_id in zip(asym_ids, strand_ids, strict=True):
        label_chain_id = str(label_chain_id).strip()
        if not label_chain_id or label_chain_id in {".", "?"}:
            continue
        for token in str(strand_id).split(","):
            if token.strip() == auth_chain_id:
                matches.add(label_chain_id)

    if len(matches) == 1:
        return next(iter(matches))
    return None


def _build_auth_to_label_seq_map(
    label_model,
    auth_model,
    label_chain_id: str,
    auth_chain_id: str,
) -> dict[tuple[str, tuple[Any, int, str]], int]:
    label_chain = label_model[label_chain_id]
    auth_chain = auth_model[auth_chain_id]
    label_residues = _polymer_residues(label_chain)
    auth_residues = _polymer_residues(auth_chain)
    if len(label_residues) != len(auth_residues):
        raise ValueError(
            f"Author/label residue count mismatch for chain {label_chain_id}/{auth_chain_id}: "
            f"{len(label_residues)} vs {len(auth_residues)}"
        )

    residue_map: dict[tuple[str, tuple[Any, int, str]], int] = {}
    for label_residue, auth_residue in zip(label_residues, auth_residues, strict=True):
        residue_map[(auth_chain_id, auth_residue.id)] = int(label_residue.id[1])
    return residue_map


def _assign_dssp(
    model,
    structure_path: Path,
    chain_id: str,
    dssp_executable: str,
    residue_index_map: dict[tuple[str, tuple[Any, int, str]], int] | None = None,
) -> dict[int, dict[str, Any]]:
    # mkdssp >=4 emits a harmless parser diagnostic on stderr when it is
    # given a legacy PDB file (it first probes the input as mmCIF).  Bio.PDB
    # forwards any stderr text as a UserWarning even though mkdssp exits 0
    # and returns a complete DSSP table.  Suppress only this known message;
    # all other DSSP warnings remain visible and failures still propagate.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"parse error at line 1: This file does not seem to be an mmCIF file",
            category=UserWarning,
            module=r"Bio\.PDB\.DSSP",
        )
        dssp = DSSP(model, str(structure_path), dssp=dssp_executable)
    assignments: dict[int, dict[str, Any]] = {}
    for key in dssp.keys():
        dssp_chain_id, residue_id = key
        if dssp_chain_id != chain_id:
            continue
        if residue_index_map is not None:
            seq_index = residue_index_map.get((dssp_chain_id, residue_id))
            if seq_index is None:
                continue
        else:
            seq_index = int(residue_id[1])
        raw_dssp = str(dssp[key][2] or " ").strip() or " "
        q8 = DSSP_TO_Q8[raw_dssp]
        assignments[seq_index] = {
            "dssp_aa": dssp[key][1],
            "raw_dssp": raw_dssp,
            "q8": q8,
            "q5": Q8_TO_Q5[q8],
            "q3": Q8_TO_Q3[q8],
        }
    return assignments


def _build_assignment_table(
    *,
    target_id: str,
    source: str,
    structure_file: Path,
    chain_id: str,
    sequence: str,
    assignments: dict[int, dict[str, Any]],
    plddt_map: dict[int, float] | None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seq_index, aa in enumerate(sequence, start=1):
        assigned = assignments.get(seq_index, {})
        rows.append(
            {
                "target_id": target_id,
                "source": source,
                "structure_file": str(structure_file.resolve()),
                "chain_id": chain_id,
                "seq_index": seq_index,
                "seqres_aa": aa,
                "modeled": seq_index in assignments,
                "raw_dssp": assigned.get("raw_dssp"),
                "q8": assigned.get("q8"),
                "q5": assigned.get("q5"),
                "q3": assigned.get("q3"),
                "plddt": None if plddt_map is None else plddt_map.get(seq_index),
            }
        )
    return pd.DataFrame(rows)


def _load_benchmark_truth_models(
    structure_file: Path,
    label_chain_id: str | None,
    auth_chain_id: str | None,
):
    label_model = _parse_structure(
        structure_file,
        auth_chains=False,
        auth_residues=False,
    )
    label_numbering_model = _parse_structure(
        structure_file,
        auth_chains=False,
        auth_residues=True,
    )
    auth_numbering_model = _parse_structure(
        structure_file,
        auth_chains=True,
        auth_residues=True,
    )
    mapped_label_chain_id = _resolve_label_chain_id_from_mmcif(structure_file, auth_chain_id)

    try:
        numbering_chain_id = _resolve_chain_id(
            auth_numbering_model,
            preferred_ids=[auth_chain_id, label_chain_id],
        )
        numbering_model = auth_numbering_model
    except KeyError:
        numbering_chain_id = _resolve_chain_id(
            label_numbering_model,
            preferred_ids=[label_chain_id, auth_chain_id],
        )
        numbering_model = label_numbering_model

    numbering_chain = _get_chain(numbering_model, numbering_chain_id)
    label_chain_id = _resolve_chain_id(
        label_model,
        preferred_ids=[mapped_label_chain_id, label_chain_id, auth_chain_id],
        expected_polymer_residue_count=len(_polymer_residues(numbering_chain)),
    )
    residue_index_map = _build_auth_to_label_seq_map(
        label_model,
        numbering_model,
        label_chain_id,
        numbering_chain_id,
    )
    return numbering_model, numbering_chain_id, residue_index_map


def assign_dssp_for_source(config: dict, paths: ProjectPaths, source: str) -> pd.DataFrame:
    paths.ensure()
    targets = _load_targets(paths)
    dssp_executable = resolve_dssp_executable(
        config["dssp"]["executable"],
        bool(config["dssp"].get("allow_fallback_to_dssp", True)),
    )

    if source == "pdb":
        out_dir = paths.dssp_pdb
        manifest_path = paths.dssp_pdb_manifest_tsv
        pdb_manifest = _load_pdb_manifest(paths)
        if pdb_manifest is not None and {"entry_id", "structure_file"}.issubset(pdb_manifest.columns):
            file_by_entry = {
                str(row.entry_id): Path(row.structure_file)
                for row in pdb_manifest.itertuples(index=False)
            }
            structure_map = {
                row.target_id: file_by_entry.get(str(row.entry_id), paths.pdb_structures / f"{row.entry_id}.cif")
                for row in targets.itertuples(index=False)
            }
        else:
            structure_map = {
                row.target_id: paths.pdb_structures / f"{row.entry_id}.cif"
                for row in targets.itertuples(index=False)
            }
        chain_map = {
            row.target_id: {
                "label_chain_id": row.asym_id,
                "auth_chain_id": row.auth_asym_id,
            }
            for row in targets.itertuples(index=False)
        }
    elif source == "af2":
        out_dir = paths.dssp_af2
        manifest_path = paths.dssp_af2_manifest_tsv
        prediction_manifest = _load_prediction_manifest(paths)
        structure_map = {
            row.target_id: Path(row.predicted_file)
            for row in prediction_manifest.itertuples(index=False)
            if str(row.status).lower() == "ok" and str(row.predicted_file).strip()
        }
        configured_chain = str(config["phase2"].get("prediction_chain_id", "first"))
        chain_map = {
            row.target_id: None if configured_chain == "first" else configured_chain
            for row in targets.itertuples(index=False)
        }
    else:
        raise ValueError("source must be one of: pdb, af2")

    records: list[dict[str, str]] = []
    for row in targets.itertuples(index=False):
        structure_file = structure_map.get(row.target_id)
        if structure_file is None or not Path(structure_file).exists():
            records.append(
                {
                    "target_id": row.target_id,
                    "structure_file": "" if structure_file is None else str(structure_file),
                    "status": "missing_structure",
                    "output_file": "",
                }
            )
            continue

        try:
            residue_index_map = None
            if (
                source == "pdb"
                and str(getattr(row, "experimental_method", "")) == "benchmark_truth"
                and Path(structure_file).suffix.lower() in {".cif", ".mmcif"}
            ):
                label_chain_id = _normalize_chain_id(chain_map[row.target_id]["label_chain_id"])
                auth_chain_id = _normalize_chain_id(chain_map[row.target_id]["auth_chain_id"])
                auth_model, chain_id, residue_index_map = _load_benchmark_truth_models(
                    Path(structure_file),
                    label_chain_id=label_chain_id,
                    auth_chain_id=auth_chain_id,
                )
                assignments = _assign_dssp(
                    auth_model,
                    Path(structure_file),
                    chain_id,
                    dssp_executable,
                    residue_index_map=residue_index_map,
                )
                plddt_map = None
            elif source == "pdb" and Path(structure_file).suffix.lower() in {".cif", ".mmcif"}:
                label_model = _parse_structure(
                    Path(structure_file),
                    auth_chains=False,
                    auth_residues=False,
                )
                auth_model = _parse_structure(
                    Path(structure_file),
                    auth_chains=True,
                    auth_residues=True,
                )
                label_chain_id = chain_map[row.target_id]["label_chain_id"]
                auth_chain_id = chain_map[row.target_id]["auth_chain_id"]
                selected_chain = _get_chain(auth_model, auth_chain_id)
                chain_id = selected_chain.id
                residue_index_map = _build_auth_to_label_seq_map(
                    label_model,
                    auth_model,
                    label_chain_id,
                    auth_chain_id,
                )
                assignments = _assign_dssp(
                    auth_model,
                    Path(structure_file),
                    chain_id,
                    dssp_executable,
                    residue_index_map=residue_index_map,
                )
                plddt_map = None
            else:
                model = _parse_structure(Path(structure_file))
                chain_selector = chain_map[row.target_id]
                if source == "pdb" and isinstance(chain_selector, dict):
                    chain_selector = chain_selector.get("auth_chain_id") or chain_selector.get("label_chain_id") or None
                selected_chain = _get_chain(model, chain_selector)
                chain_id = selected_chain.id
                assignments = _assign_dssp(model, Path(structure_file), chain_id, dssp_executable)
                plddt_map = _extract_plddt(selected_chain) if source == "af2" else None
            dataframe = _build_assignment_table(
                target_id=row.target_id,
                source=source,
                structure_file=Path(structure_file),
                chain_id=chain_id,
                sequence=row.sequence,
                assignments=assignments,
                plddt_map=plddt_map,
            )
            output_file = out_dir / f"{row.target_id}.tsv"
            dataframe.to_csv(output_file, sep="\t", index=False)
            records.append(
                {
                    "target_id": row.target_id,
                    "structure_file": str(Path(structure_file).resolve()),
                    "status": "ok",
                    "output_file": str(output_file.resolve()),
                }
            )
        except Exception as exc:
            records.append(
                {
                    "target_id": row.target_id,
                    "structure_file": str(Path(structure_file).resolve()),
                    "status": f"error:{exc}",
                    "output_file": "",
                }
            )

    manifest = pd.DataFrame(records)
    manifest.to_csv(manifest_path, sep="\t", index=False)
    return manifest
