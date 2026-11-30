#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

try:
    from Bio.Data.PDBData import protein_letters_3to1, protein_letters_3to1_extended
except Exception:  # pragma: no cover - compatibility with older Biopython
    from Bio.Data.IUPACData import protein_letters_3to1 as _iupac_3to1

    protein_letters_3to1 = {key.upper(): value for key, value in _iupac_3to1.items()}
    protein_letters_3to1_extended = {}


DEFAULT_CATHS35_ROOT = Path("./external/user-data/data/CATH/CATH_classification_4_4_0/CATHs35_extract_pdb")
DEFAULT_PROJECT_ROOT = Path("./research")
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class NormalizedPdb:
    chain_id: str
    sequence: str
    residue_count: int


def normalize_sequence(sequence: str) -> str:
    return "".join(str(sequence).split()).upper()


def resname_to_one(resname: str) -> str:
    token = (resname or "").strip().upper()
    value = protein_letters_3to1.get(token) or protein_letters_3to1_extended.get(token)
    if value is not None:
        return str(value).upper()
    value = protein_letters_3to1.get(token.title()) or protein_letters_3to1_extended.get(token.title())
    return str(value).upper() if value is not None else "X"


def parse_cath_domain_fasta(path: Path) -> dict[str, str]:
    sequences: dict[str, list[str]] = {}
    current_id: str | None = None
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                current_id = None
                description = line[1:]
                if "|" in description:
                    parts = description.split("|")
                    if len(parts) >= 3:
                        domain_part = parts[2].strip().split()[0]
                        current_id = domain_part.split("/", 1)[0]
                        sequences.setdefault(current_id, [])
                continue
            if current_id is not None:
                sequences[current_id].append(line)
    return {domain_id: normalize_sequence("".join(parts)) for domain_id, parts in sequences.items()}


def read_domain_list(path: Path) -> list[str]:
    domains: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            domains.append(line.split()[0])
    return domains


def read_matched_metadata(path: Path) -> dict[str, dict[str, object]]:
    metadata: dict[str, dict[str, object]] = {}
    if not path.exists():
        return metadata
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            domain_id = parts[0]
            resolution: float | None
            try:
                resolution = float(parts[1])
            except Exception:
                resolution = None
            method = parts[2] if len(parts) >= 3 else ""
            metadata[domain_id] = {
                "resolution": resolution,
                "source_experimental_method": method,
            }
    return metadata


def cath_chain_id(domain_id: str) -> str:
    if len(domain_id) >= 5:
        chain_id = domain_id[4]
        if chain_id and chain_id != "0":
            return chain_id[:1]
    return "A"


def atom_residue_key(line: str) -> tuple[str, str, str, str]:
    return (line[21:22], line[22:26], line[26:27], line[17:20])


def normalize_pdb_residue_numbering(input_pdb: Path, output_pdb: Path, chain_id: str) -> NormalizedPdb:
    residue_numbers: dict[tuple[str, str, str, str], int] = {}
    sequence: list[str] = []
    output_lines: list[str] = []

    with input_pdb.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            if not raw_line.startswith(("ATOM  ", "HETATM")):
                continue
            line = raw_line.rstrip("\n")
            if len(line) < 27:
                continue
            key = atom_residue_key(line)
            if key not in residue_numbers:
                residue_number = len(residue_numbers) + 1
                if residue_number > 9999:
                    raise ValueError(f"{input_pdb.name} has more than 9999 residues; PDB renumbering would overflow.")
                residue_numbers[key] = residue_number
                sequence.append(resname_to_one(key[3]))
            new_number = residue_numbers[key]
            output_lines.append(f"{line[:21]}{chain_id}{new_number:4d} {line[27:]}\n")

    if not residue_numbers:
        raise ValueError("no ATOM/HETATM residues found")

    output_pdb.parent.mkdir(parents=True, exist_ok=True)
    output_pdb.write_text("".join(output_lines) + "TER\nEND\n", encoding="utf-8")
    return NormalizedPdb(chain_id=chain_id, sequence="".join(sequence), residue_count=len(sequence))


def write_fasta(dataframe: pd.DataFrame, output_path: Path, benchmark_name: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in dataframe.itertuples(index=False):
            handle.write(f">{row.target_id} benchmark={benchmark_name} chain={row.asym_id}\n")
            sequence = normalize_sequence(row.sequence)
            for start in range(0, len(sequence), 80):
                handle.write(sequence[start : start + 80] + "\n")


def copy_config(project_root: Path, output_root: Path, overwrite: bool) -> None:
    destination = output_root / "config.toml"
    if destination.exists() and not overwrite:
        return
    source = project_root / "ready_run" / "config.toml"
    if not source.exists():
        source = project_root / "config.toml"
    shutil.copy2(source, destination)


def prepare_workspace(args: argparse.Namespace) -> dict[str, object]:
    caths35_root = Path(args.caths35_root).resolve()
    output_root = Path(args.output_root).resolve()
    project_root = Path(args.project_root).resolve()
    pdb_dir = Path(args.pdb_dir).resolve() if args.pdb_dir else caths35_root / "output" / "pdb_filtered"
    filtered_list = Path(args.filtered_list).resolve() if args.filtered_list else caths35_root / "output" / "filtered_list.txt"
    matched_list = Path(args.matched_list).resolve() if args.matched_list else caths35_root / "output" / "matched_list.txt"
    fasta_path = (
        Path(args.fasta).resolve()
        if args.fasta
        else caths35_root.parent / "v4_4_0" / "sequence-data" / "cath-domain-seqs-S35-v4_4_0.fa"
    )

    required = [pdb_dir, filtered_list, fasta_path]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required CATHs35 input paths: " + ", ".join(missing))

    phase1_dir = output_root / "outputs" / "phase1"
    phase2_dir = output_root / "outputs" / "phase2"
    phase3_dir = output_root / "outputs" / "phase3"
    for relative in (
        "outputs/phase1",
        "outputs/phase2/pdb_structures",
        "outputs/phase2/predicted_structures",
        "outputs/phase3/dssp_pdb",
        "outputs/phase3/dssp_af2",
        "outputs/phase5/reports",
        "logs",
    ):
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    target_tsv = phase1_dir / "nonredundant_targets.tsv"
    target_fasta = phase1_dir / "nonredundant_targets.fasta"
    pdb_manifest = phase2_dir / "pdb_manifest.tsv"
    generated_outputs = [target_tsv, target_fasta, pdb_manifest, output_root / "config.toml"]
    if any(path.exists() for path in generated_outputs) and not args.overwrite:
        existing = ", ".join(str(path) for path in generated_outputs if path.exists())
        raise FileExistsError(f"Workspace already has generated files: {existing}. Use --overwrite to refresh them.")

    sequences = parse_cath_domain_fasta(fasta_path)
    domains = read_domain_list(filtered_list)
    if args.max_targets:
        domains = domains[: int(args.max_targets)]
    metadata = read_matched_metadata(matched_list)

    records: list[dict[str, object]] = []
    manifest_rows: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    reason_counts: Counter[str] = Counter()

    for domain_id in domains:
        pdb_path = pdb_dir / f"{domain_id}.pdb"
        if not pdb_path.exists():
            skipped.append({"target_id": domain_id, "reason": "missing_pdb"})
            reason_counts["missing_pdb"] += 1
            continue
        cath_sequence = sequences.get(domain_id)
        if not cath_sequence:
            skipped.append({"target_id": domain_id, "reason": "missing_cath_sequence"})
            reason_counts["missing_cath_sequence"] += 1
            continue
        chain_id = cath_chain_id(domain_id)
        normalized_pdb = phase2_dir / "pdb_structures" / f"{domain_id}.pdb"
        try:
            normalized = normalize_pdb_residue_numbering(pdb_path, normalized_pdb, chain_id)
        except Exception as exc:
            skipped.append({"target_id": domain_id, "reason": f"normalize_error:{exc}"})
            reason_counts["normalize_error"] += 1
            continue

        pdb_sequence = normalize_sequence(normalized.sequence)
        final_sequence = normalize_sequence(cath_sequence)
        if pdb_sequence != final_sequence:
            if args.strict_cath_sequence and not args.allow_sequence_mismatch:
                skipped.append(
                    {
                        "target_id": domain_id,
                        "reason": f"sequence_mismatch:cath={len(final_sequence)} pdb={len(pdb_sequence)}",
                    }
                )
                reason_counts["sequence_mismatch"] += 1
                normalized_pdb.unlink(missing_ok=True)
                continue
            final_sequence = pdb_sequence
            reason_counts["sequence_mismatch_used_pdb_sequence"] += 1

        if args.standard_only and not set(final_sequence) <= STANDARD_AA:
            skipped.append({"target_id": domain_id, "reason": "nonstandard_sequence"})
            reason_counts["nonstandard_sequence"] += 1
            normalized_pdb.unlink(missing_ok=True)
            continue

        meta = metadata.get(domain_id, {})
        records.append(
            {
                "benchmark": args.benchmark_name,
                "target_id": domain_id,
                "entry_id": domain_id,
                "assembly_id": "",
                "entity_id": "",
                "asym_id": normalized.chain_id,
                "auth_asym_id": normalized.chain_id,
                "sequence": final_sequence,
                "sequence_length": len(final_sequence),
                "release_date": "",
                "resolution": meta.get("resolution", pd.NA),
                "experimental_method": meta.get("source_experimental_method", ""),
                "oligomeric_details": "",
                "polymer_composition": "",
                "description": "CATH S35 v4.4.0 filtered extracted domain",
                "uniprot_ids": "",
                "source_pdb": str(pdb_path.resolve()),
            }
        )
        manifest_rows.append({"entry_id": domain_id, "structure_file": str(normalized_pdb.resolve())})

    if not records:
        raise RuntimeError("No CATHs35 targets were prepared.")

    dataframe = pd.DataFrame(records).sort_values("target_id").reset_index(drop=True)
    dataframe.to_csv(target_tsv, sep="\t", index=False)
    write_fasta(dataframe, target_fasta, args.benchmark_name)
    pd.DataFrame(manifest_rows).sort_values("entry_id").to_csv(pdb_manifest, sep="\t", index=False)
    copy_config(project_root, output_root, args.overwrite)

    skipped_tsv = phase1_dir / "skipped_targets.tsv"
    if skipped:
        pd.DataFrame(skipped).to_csv(skipped_tsv, sep="\t", index=False)
    else:
        skipped_tsv.unlink(missing_ok=True)

    summary: dict[str, object] = {
        "benchmark": args.benchmark_name,
        "caths35_root": str(caths35_root),
        "pdb_dir": str(pdb_dir),
        "filtered_list": str(filtered_list),
        "fasta": str(fasta_path),
        "output_root": str(output_root),
        "total_domains_requested": len(domains),
        "prepared_targets": int(len(dataframe)),
        "skipped_targets": len(skipped),
        "skip_reasons": dict(sorted(reason_counts.items())),
        "renumbered_truth_pdbs": True,
    }
    (phase1_dir / "caths35_prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare the extracted CATHs35 dataset as an ss_upper_limit workspace.")
    parser.add_argument("--caths35-root", default=str(DEFAULT_CATHS35_ROOT))
    parser.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--output-root", default=str(DEFAULT_PROJECT_ROOT / "benchmarks" / "caths35_run"))
    parser.add_argument("--benchmark-name", default="CATHS35")
    parser.add_argument("--pdb-dir", default=None)
    parser.add_argument("--filtered-list", default=None)
    parser.add_argument("--matched-list", default=None)
    parser.add_argument("--fasta", default=None)
    parser.add_argument("--max-targets", type=int, default=None)
    parser.add_argument("--standard-only", action="store_true", help="Skip targets containing non-standard FASTA letters.")
    parser.add_argument(
        "--strict-cath-sequence",
        action="store_true",
        help="Skip targets when the CATH FASTA sequence differs from the renumbered extracted PDB sequence.",
    )
    parser.add_argument(
        "--allow-sequence-mismatch",
        action="store_true",
        help="Deprecated compatibility flag; mismatches are kept with the normalized PDB sequence unless --strict-cath-sequence is set.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = prepare_workspace(args)
    for key, value in summary.items():
        if isinstance(value, dict):
            print(f"{key}={json.dumps(value, sort_keys=True)}")
        else:
            print(f"{key}={value}")


if __name__ == "__main__":
    main()
