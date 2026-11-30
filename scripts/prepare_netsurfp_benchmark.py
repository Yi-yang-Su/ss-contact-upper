from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ss_upper_limit.constants import Q8_TO_Q3, Q8_TO_Q5

AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
NETSURFP_Q8_STATES = list("GHIBESTC")


def decode_sample(sample: np.ndarray) -> tuple[str, str]:
    length = int(sample[:, 50].sum())
    sequence = []
    q8 = []
    for row in sample[:length]:
        aa_vec = row[:20]
        sequence.append("X" if aa_vec.sum() == 0 else AA_ALPHABET[int(aa_vec.argmax())])
        q8.append(NETSURFP_Q8_STATES[int(row[57:65].argmax())])
    return "".join(sequence), "".join(q8)


def prepare_workspace(npz_path: Path, output_root: Path, benchmark_name: str, standard_only: bool) -> dict[str, int]:
    output_root.mkdir(parents=True, exist_ok=True)
    for relative in (
        "outputs/phase1",
        "outputs/phase2/predicted_structures",
        "outputs/phase3/dssp_pdb",
        "outputs/phase3/dssp_af2",
        "outputs/phase5/reports",
    ):
        (output_root / relative).mkdir(parents=True, exist_ok=True)

    obj = np.load(npz_path, allow_pickle=True)
    pdbids = obj["pdbids"]
    data = obj["data"]

    records: list[dict[str, object]] = []
    for pdbid, sample in zip(pdbids, data, strict=True):
        sequence, q8 = decode_sample(sample)
        entry_id, chain_id = str(pdbid).split("-")
        entry_id = entry_id.upper()
        chain_id = chain_id.upper()
        target_id = f"{entry_id}_{chain_id}"
        records.append(
            {
                "benchmark": benchmark_name,
                "target_id": target_id,
                "entry_id": entry_id,
                "assembly_id": "",
                "entity_id": "",
                "asym_id": chain_id,
                "auth_asym_id": chain_id,
                "sequence": sequence,
                "sequence_length": len(sequence),
                "release_date": "",
                "resolution": np.nan,
                "experimental_method": "benchmark_truth",
                "oligomeric_details": "",
                "polymer_composition": "",
                "description": benchmark_name,
                "uniprot_ids": "",
                "q8_truth": q8,
            }
        )

    dataframe = pd.DataFrame(records).sort_values("target_id").reset_index(drop=True)
    total_targets = len(dataframe)
    if standard_only:
        standard = set(AA_ALPHABET)
        dataframe = dataframe[dataframe["sequence"].map(lambda seq: set(str(seq)) <= standard)].copy().reset_index(drop=True)

    phase1_dir = output_root / "outputs/phase1"
    phase3_dir = output_root / "outputs/phase3"
    nonredundant_tsv = phase1_dir / "nonredundant_targets.tsv"
    nonredundant_fasta = phase1_dir / "nonredundant_targets.fasta"
    dssp_manifest = phase3_dir / "dssp_pdb_manifest.tsv"

    dataframe.drop(columns=["q8_truth"]).to_csv(nonredundant_tsv, sep="\t", index=False)
    with nonredundant_fasta.open("w", encoding="utf-8") as handle:
        for row in dataframe.itertuples(index=False):
            header = f">{row.target_id} benchmark={benchmark_name} chain={row.asym_id}"
            handle.write(header + "\n")
            for start in range(0, len(row.sequence), 80):
                handle.write(row.sequence[start : start + 80] + "\n")

    manifest_rows: list[dict[str, str]] = []
    dssp_dir = phase3_dir / "dssp_pdb"
    for row in dataframe.itertuples(index=False):
        q8_labels = row.q8_truth
        table = pd.DataFrame(
            {
                "target_id": [row.target_id] * len(q8_labels),
                "source": ["benchmark_truth"] * len(q8_labels),
                "structure_file": [benchmark_name] * len(q8_labels),
                "chain_id": [row.asym_id] * len(q8_labels),
                "seq_index": list(range(1, len(q8_labels) + 1)),
                "seqres_aa": list(row.sequence),
                "modeled": [True] * len(q8_labels),
                "raw_dssp": list(q8_labels),
                "q8": list(q8_labels),
                "q5": [Q8_TO_Q5[label] for label in q8_labels],
                "q3": [Q8_TO_Q3[label] for label in q8_labels],
                "plddt": [np.nan] * len(q8_labels),
            }
        )
        output_file = dssp_dir / f"{row.target_id}.tsv"
        table.to_csv(output_file, sep="\t", index=False)
        manifest_rows.append(
            {
                "target_id": row.target_id,
                "structure_file": benchmark_name,
                "status": "ok",
                "output_file": str(output_file.resolve()),
            }
        )
    pd.DataFrame(manifest_rows).to_csv(dssp_manifest, sep="\t", index=False)

    # Reuse the main config as a template so phase2-index / phase3-dssp / phase5-evaluate work unchanged.
    shutil.copy2("./research/ready_run/config.toml", output_root / "config.toml")

    return {
        "total_targets": total_targets,
        "prepared_targets": len(dataframe),
        "excluded_targets": total_targets - len(dataframe),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--benchmark-name", required=True)
    parser.add_argument("--keep-nonstandard", action="store_true")
    args = parser.parse_args()

    stats = prepare_workspace(
        npz_path=Path(args.npz),
        output_root=Path(args.output_root),
        benchmark_name=args.benchmark_name,
        standard_only=not args.keep_nonstandard,
    )
    for key, value in stats.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
