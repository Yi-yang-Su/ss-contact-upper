from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from .paths import ProjectPaths
from .rcsb import RCSBClient
from .utils import dump_json, normalize_sequence, read_fasta_ids, run_command, write_fasta


def _parse_assembly_identifier(identifier: str) -> tuple[str, str]:
    entry_id, assembly_id = identifier.split("-", maxsplit=1)
    return entry_id, assembly_id


def _select_single_protein_entity(
    client: RCSBClient,
    entry_id: str,
    polymer_entity_ids: list[str],
) -> dict[str, Any]:
    protein_entities: list[dict[str, Any]] = []
    for entity_id in polymer_entity_ids:
        entity = client.fetch_polymer_entity(entry_id, entity_id)
        if entity.get("entity_poly", {}).get("rcsb_entity_polymer_type") == "Protein":
            protein_entities.append(entity)
    if len(protein_entities) != 1:
        raise ValueError(f"{entry_id} does not resolve to exactly one protein polymer entity.")
    return protein_entities[0]


def _build_target_record(
    client: RCSBClient,
    entry_id: str,
    assembly_id: str,
    dataset_config: dict[str, Any],
) -> dict[str, Any] | None:
    entry = client.fetch_entry(entry_id)
    assembly = client.fetch_assembly(entry_id, assembly_id)
    identifiers = entry.get("rcsb_entry_container_identifiers", {})
    polymer_entity_ids = identifiers.get("polymer_entity_ids", [])
    protein_entity = _select_single_protein_entity(client, entry_id, polymer_entity_ids)
    container_ids = protein_entity.get("rcsb_polymer_entity_container_identifiers", {})
    asym_ids = container_ids.get("asym_ids", [])
    auth_asym_ids = container_ids.get("auth_asym_ids", [])
    if len(asym_ids) != 1:
        raise ValueError(f"{entry_id}-{assembly_id} has {len(asym_ids)} protein instances; expected 1.")

    sequence = normalize_sequence(protein_entity["entity_poly"]["pdbx_seq_one_letter_code_can"])
    sequence_length = len(sequence)
    min_len = int(dataset_config.get("min_sequence_length", 0))
    max_len = int(dataset_config.get("max_sequence_length", 10**9))
    if not (min_len <= sequence_length <= max_len):
        return None

    entry_info = entry.get("rcsb_entry_info", {})
    accession_info = entry.get("rcsb_accession_info", {})
    assembly_info = assembly.get("rcsb_assembly_info", {})
    target_id = f"{entry_id}_{asym_ids[0]}"
    return {
        "target_id": target_id,
        "entry_id": entry_id,
        "assembly_id": assembly_id,
        "entity_id": container_ids.get("entity_id"),
        "asym_id": asym_ids[0],
        "auth_asym_id": auth_asym_ids[0] if auth_asym_ids else asym_ids[0],
        "sequence": sequence,
        "sequence_length": sequence_length,
        "release_date": str(accession_info.get("initial_release_date", ""))[:10],
        "resolution": (entry_info.get("resolution_combined") or [None])[0],
        "experimental_method": dataset_config["experimental_method"],
        "oligomeric_details": assembly.get("pdbx_struct_assembly", {}).get("oligomeric_details"),
        "polymer_composition": assembly_info.get("polymer_composition"),
        "description": protein_entity.get("rcsb_polymer_entity", {}).get("pdbx_description"),
        "uniprot_ids": ",".join(container_ids.get("uniprot_ids", [])),
    }


def query_rcsb_targets(config: dict[str, Any], paths: ProjectPaths) -> pd.DataFrame:
    paths.ensure()
    client = RCSBClient(int(config["dataset"]["request_timeout_seconds"]))
    assembly_hits = client.search_assembly_identifiers(config["dataset"])
    dump_json(assembly_hits, paths.assembly_hits_json)

    by_entry: dict[str, str] = {}
    for identifier in assembly_hits:
        entry_id, assembly_id = _parse_assembly_identifier(identifier)
        by_entry.setdefault(entry_id, assembly_id)

    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    max_workers = int(config["dataset"].get("max_workers", 8))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_build_target_record, client, entry_id, assembly_id, config["dataset"]): (
                entry_id,
                assembly_id,
            )
            for entry_id, assembly_id in by_entry.items()
        }
        for future in as_completed(futures):
            entry_id, assembly_id = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                errors.append(
                    {
                        "entry_id": entry_id,
                        "assembly_id": assembly_id,
                        "error": str(exc),
                    }
                )
                continue
            if record is not None:
                records.append(record)

    dataframe = pd.DataFrame(records)
    if not dataframe.empty:
        dataframe = dataframe.sort_values(["release_date", "entry_id"]).reset_index(drop=True)
    dataframe.to_csv(paths.candidates_tsv, sep="\t", index=False)
    dump_json(errors, paths.candidate_errors_json)
    write_fasta(
        (
            (
                row.target_id,
                (
                    f"entry={row.entry_id} asym={row.asym_id} auth={row.auth_asym_id} "
                    f"assembly={row.assembly_id} release={row.release_date} resolution={row.resolution}"
                ),
                row.sequence,
            )
            for row in dataframe.itertuples(index=False)
        ),
        paths.candidates_fasta,
    )
    return dataframe


def _run_mmseqs(config: dict[str, Any], paths: ProjectPaths) -> tuple[Path, Path]:
    dedup = config["dedup"]
    prefix = paths.mmseqs / "clusters"
    tmp_dir = paths.mmseqs / "tmp"
    command = [
        dedup["mmseqs_binary"],
        "easy-cluster",
        str(paths.candidates_fasta),
        str(prefix),
        str(tmp_dir),
        "--min-seq-id",
        str(dedup["identity"]),
        "-c",
        str(dedup["coverage"]),
        "--cov-mode",
        str(dedup["cov_mode"]),
        "--cluster-mode",
        str(dedup["cluster_mode"]),
    ]
    run_command(command, cwd=paths.root)
    return Path(f"{prefix}_rep_seq.fasta"), Path(f"{prefix}_cluster.tsv")


def _run_cd_hit(config: dict[str, Any], paths: ProjectPaths) -> tuple[Path, Path]:
    dedup = config["dedup"]
    identity = float(dedup["identity"])
    if identity < 0.4:
        raise ValueError("CD-HIT is not reliable below 40% identity. Use MMseqs2 for a 25% cutoff.")
    output_fasta = paths.mmseqs / "clusters_rep_seq.fasta"
    output_clstr = Path(str(output_fasta) + ".clstr")
    command = [
        dedup["cd_hit_binary"],
        "-i",
        str(paths.candidates_fasta),
        "-o",
        str(output_fasta),
        "-c",
        str(identity),
        "-n",
        "2",
    ]
    run_command(command, cwd=paths.root)
    return output_fasta, output_clstr


def deduplicate_targets(config: dict[str, Any], paths: ProjectPaths) -> pd.DataFrame:
    paths.ensure()
    if not paths.candidates_tsv.exists():
        raise FileNotFoundError("Run phase1-query first; candidate_targets.tsv is missing.")

    tool = str(config["dedup"]["tool"]).lower()
    if tool == "mmseqs":
        representatives_fasta, clusters_tsv = _run_mmseqs(config, paths)
    elif tool == "cd-hit":
        representatives_fasta, clusters_tsv = _run_cd_hit(config, paths)
    else:
        raise ValueError(f"Unsupported dedup tool: {tool}")

    representative_ids = set(read_fasta_ids(representatives_fasta))
    dataframe = pd.read_csv(paths.candidates_tsv, sep="\t")
    nonredundant = dataframe[dataframe["target_id"].isin(representative_ids)].copy()
    if not nonredundant.empty:
        nonredundant = nonredundant.sort_values(["release_date", "entry_id"]).reset_index(drop=True)
    nonredundant.to_csv(paths.nonredundant_tsv, sep="\t", index=False)
    write_fasta(
        (
            (
                row.target_id,
                f"entry={row.entry_id} asym={row.asym_id} auth={row.auth_asym_id}",
                row.sequence,
            )
            for row in nonredundant.itertuples(index=False)
        ),
        paths.nonredundant_fasta,
    )

    if clusters_tsv.exists():
        cluster_table = pd.read_csv(clusters_tsv, sep="\t", header=None)
        if cluster_table.shape[1] >= 2:
            cluster_table.columns = ["representative_id", "member_id"] + [
                f"extra_{index}" for index in range(cluster_table.shape[1] - 2)
            ]
        cluster_table.to_csv(paths.clusters_tsv, sep="\t", index=False)
    return nonredundant
