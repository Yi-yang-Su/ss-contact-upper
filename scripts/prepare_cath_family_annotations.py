#!/usr/bin/env python3
"""Create a Round 1 family-annotation TSV from a CATH S35 domain list."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOMAIN_LIST = Path(
    "./external/user-data/data/CATH/CATH-claasification-data/CATHs35/cath-domain-list-S35.txt"
)
DEFAULT_TARGET_MANIFEST = PROJECT_ROOT / "benchmarks/caths35_run/outputs/phase1/nonredundant_targets.tsv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/analysis/cath_family_annotations"


def read_targets(path: Path) -> dict[str, int]:
    targets: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            target_id = (row.get("target_id") or "").strip()
            sequence = "".join((row.get("sequence") or "").split())
            if target_id and sequence:
                targets[target_id] = len(sequence)
    return targets


def read_cath_domains(path: Path) -> dict[str, tuple[str, str, str, str]]:
    domains: dict[str, tuple[str, str, str, str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            fields = raw_line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if len(fields) < 5:
                raise ValueError(f"{path}:{line_number}: expected domain ID plus CATH C/A/T/H columns")
            domains[fields[0]] = (fields[1], fields[2], fields[3], fields[4])
    return domains


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-list", type=Path, default=DEFAULT_DOMAIN_LIST)
    parser.add_argument("--target-manifest", type=Path, default=DEFAULT_TARGET_MANIFEST,
                        help="Round 1 CATH target TSV; restrict output to its target IDs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--workspace", default="caths35_run")
    parser.add_argument("--annotation-version", default="CATH S35 v4.4.0")
    args = parser.parse_args()

    domain_list = args.domain_list.resolve()
    target_manifest = args.target_manifest.resolve()
    if not domain_list.is_file():
        raise FileNotFoundError(f"CATH domain list not found: {domain_list}")
    if not target_manifest.is_file():
        raise FileNotFoundError(f"Round 1 target manifest not found: {target_manifest}")

    targets = read_targets(target_manifest)
    cath_domains = read_cath_domains(domain_list)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "cath_s35_family_annotations.tsv"

    fieldnames = [
        "workspace", "target_id", "dataset", "family_id", "superfamily_id", "fold_id",
        "class_id", "cath_class", "domain_id", "domain_start", "domain_end",
        "annotation_source", "annotation_version", "domain_boundary_source",
    ]
    matched = 0
    missing_from_cath: list[str] = []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for target_id in sorted(targets):
            cath_code = cath_domains.get(target_id)
            if cath_code is None:
                missing_from_cath.append(target_id)
                continue
            class_id, architecture_id, topology_id, homology_id = cath_code
            writer.writerow({
                "workspace": args.workspace,
                "target_id": target_id,
                "dataset": "CATHS35",
                "family_id": ".".join(cath_code),
                "superfamily_id": ".".join((class_id, architecture_id, topology_id)),
                "fold_id": ".".join((class_id, architecture_id)),
                "class_id": class_id,
                "cath_class": class_id,
                "domain_id": target_id,
                "domain_start": "1",
                "domain_end": str(targets[target_id]),
                "annotation_source": "CATH",
                "annotation_version": args.annotation_version,
                "domain_boundary_source": "CATH S35 extracted-domain sequence (1-based full domain)",
            })
            matched += 1

    metadata = {
        "annotation_tsv": str(output_path),
        "source_domain_list": str(domain_list),
        "source_target_manifest": str(target_manifest),
        "workspace": args.workspace,
        "annotation_version": args.annotation_version,
        "target_manifest_rows": len(targets),
        "matched_annotation_rows": matched,
        "missing_target_ids_from_cath_domain_list": len(missing_from_cath),
        "coverage": matched / len(targets) if targets else 0.0,
        "boundary_interpretation": "CATH S35 extracted domains; 1..domain sequence length, not original PDB-chain residue numbering.",
    }
    (output_dir / "cath_s35_family_annotations.metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    if missing_from_cath:
        (output_dir / "missing_target_ids_from_cath_domain_list.txt").write_text(
            "\n".join(missing_from_cath) + "\n", encoding="utf-8"
        )
    print(f"Wrote {matched}/{len(targets)} CATH annotations to {output_path}")


if __name__ == "__main__":
    main()
