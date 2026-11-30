from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from Bio.PDB import MMCIFIO, PDBParser
from Bio.PDB.Polypeptide import is_aa


def extract_chain_sequence(pdb_path: Path) -> tuple[str, str]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    model = next(structure.get_models())
    chains = list(model.get_chains())
    protein_chains = []
    for chain in chains:
        residues = [residue for residue in chain if residue.id[0] == " " and is_aa(residue, standard=False)]
        if residues:
            protein_chains.append((chain.id, residues))
    if len(protein_chains) != 1:
        raise ValueError(f"{pdb_path.name} has {len(protein_chains)} protein chains; expected exactly 1.")
    chain_id, residues = protein_chains[0]
    sequence = []
    for residue in residues:
        resname = residue.get_resname().strip()
        try:
            from Bio.Data.IUPACData import protein_letters_3to1_extended

            aa = protein_letters_3to1_extended.get(resname.capitalize(), protein_letters_3to1_extended.get(resname.title()))
            if aa is None:
                aa = protein_letters_3to1_extended.get(resname.upper().title())
        except Exception:
            aa = None
        if aa is None:
            # Fall back to X for rare modified residues; the caller can filter later.
            aa = "X"
        sequence.append(aa.upper())
    return chain_id, "".join(sequence)


def normalize_chain_ids(raw_chain_id: str) -> tuple[str, str]:
    raw = str(raw_chain_id)
    if raw.strip() == "":
        return "A", "."
    return raw, raw


def prepare_workspace(target_dir: Path, output_root: Path, benchmark_name: str) -> dict[str, int]:
    output_root.mkdir(parents=True, exist_ok=True)
    for relative in (
        "outputs/phase1",
        "outputs/phase2/pdb_structures",
        "outputs/phase3/dssp_pdb",
        "outputs/phase3/dssp_af2",
        "outputs/phase5/reports",
    ):
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    records = []
    manifest_rows = []
    copied = 0
    skipped = []
    for pdb_path in sorted(target_dir.glob("*.pdb")):
        entry_id = pdb_path.stem
        try:
            raw_chain_id, sequence = extract_chain_sequence(pdb_path)
            label_chain_id, auth_chain_id = normalize_chain_ids(raw_chain_id)
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure(entry_id, str(pdb_path))
        except Exception as exc:
            skipped.append({"entry_id": entry_id, "reason": str(exc)})
            continue
        target_id = f"{entry_id}_{label_chain_id}"
        records.append(
            {
                "benchmark": benchmark_name,
                "target_id": target_id,
                "entry_id": entry_id,
                "assembly_id": "",
                "entity_id": "",
                "asym_id": label_chain_id,
                "auth_asym_id": auth_chain_id,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "release_date": "",
                "resolution": pd.NA,
                "experimental_method": "benchmark_truth",
                "oligomeric_details": "",
                "polymer_composition": "",
                "description": benchmark_name,
                "uniprot_ids": "",
            }
        )
        dst = output_root / "outputs/phase2/pdb_structures" / f"{entry_id}.cif"
        io = MMCIFIO()
        io.set_structure(structure)
        io.save(str(dst))
        manifest_rows.append({"entry_id": entry_id, "structure_file": str(dst.resolve())})
        copied += 1

    dataframe = pd.DataFrame(records).sort_values("target_id").reset_index(drop=True)
    dataframe.to_csv(output_root / "outputs/phase1/nonredundant_targets.tsv", sep="\t", index=False)
    with (output_root / "outputs/phase1/nonredundant_targets.fasta").open("w", encoding="utf-8") as handle:
        for row in dataframe.itertuples(index=False):
            handle.write(f">{row.target_id} benchmark={benchmark_name} chain={row.asym_id}\n")
            for start in range(0, len(row.sequence), 80):
                handle.write(row.sequence[start : start + 80] + "\n")

    pd.DataFrame(manifest_rows).to_csv(output_root / "outputs/phase2/pdb_manifest.tsv", sep="\t", index=False)
    shutil.copy2("./research/ready_run/config.toml", output_root / "config.toml")
    if skipped:
        pd.DataFrame(skipped).to_csv(output_root / "outputs/phase1/skipped_targets.tsv", sep="\t", index=False)

    return {
        "prepared_targets": copied,
        "skipped_targets": len(skipped),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--benchmark-name", required=True)
    args = parser.parse_args()
    stats = prepare_workspace(Path(args.target_dir), Path(args.output_root), args.benchmark_name)
    for key, value in stats.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
