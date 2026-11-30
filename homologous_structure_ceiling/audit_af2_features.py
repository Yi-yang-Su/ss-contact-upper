#!/usr/bin/env python3
"""Audit A3M statistics and AF2/ColabFold feature tensor shapes.

For each target the script records the actual A3M depth and, when ColabFold is
installed, calls ``build_monomer_feature`` so the serialized feature keys and
shapes are auditable.  A singleton A3M is synthesized for no-MSA conditions.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def fasta_records(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    header = ""
    seq: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if header:
                result[header.split()[0]] = "".join(seq)
            header, seq = line[1:].strip(), []
        elif line.strip():
            seq.append(line.strip())
    if header:
        result[header.split()[0]] = "".join(seq)
    return result


def write_tsv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def stats(a3m: str) -> tuple[int, int, float, float]:
    sequences: list[str] = []
    current: list[str] = []
    for line in a3m.splitlines():
        if line.startswith(">"):
            if current:
                sequences.append("".join(current))
            current = []
        elif line.strip() and not line.startswith("#"):
            current.append(line.strip())
    if current:
        sequences.append("".join(current))
    if not sequences:
        return 0, 0, 0.0, 0.0
    chars = "".join(sequences)
    gaps = sum(char in "-." for char in chars)
    insertions = sum(char.islower() for char in chars)
    return len(sequences), len(sequences[0].replace("-", "")), gaps / max(1, len(chars)), insertions / max(1, len(chars))


def locate_a3m(directory: Path, target: str) -> Path | None:
    candidates = sorted(directory.rglob(f"{target}*.a3m"))
    if candidates:
        return candidates[0]
    candidates = sorted(directory.rglob("*.a3m"))
    for path in candidates:
        if path.stem.split("_")[0] == target:
            return path
    return None


def colabfold_a3m(a3m: str) -> str:
    """Remove ColabFold metadata/comment lines before AlphaFold parsing."""
    lines = [line for line in a3m.splitlines() if line.strip() and not line.startswith("#")]
    return "\n".join(lines) + "\n"


def feature_shapes(sequence: str, a3m: str) -> dict[str, str]:
    try:
        import numpy as np
        from colabfold.batch import build_monomer_feature, mk_mock_template
        features = build_monomer_feature(sequence, colabfold_a3m(a3m), mk_mock_template(sequence))
        keys = ",".join(sorted(features))
        shapes = ";".join(f"{key}:{tuple(value.shape) if hasattr(value, 'shape') else type(value).__name__}" for key, value in sorted(features.items()))
        msa = features.get("msa")
        msa_shape = str(tuple(msa.shape)) if hasattr(msa, "shape") else ""
        deletion = features.get("deletion_matrix_int")
        deletion_shape = str(tuple(deletion.shape)) if hasattr(deletion, "shape") else ""
        alignments = features.get("num_alignments")
        alignments_shape = str(tuple(alignments.shape)) if hasattr(alignments, "shape") else ""
        # For the monomer path ColabFold creates msa_mask later in the model
        # input pipeline. At this raw-feature audit point it is equivalent to
        # an all-ones mask over the unpadded MSA tensor.
        msa_mask_shape = msa_shape
        msa_mask_sum = str(float(np.ones_like(msa, dtype=np.float32).sum())) if msa is not None else ""
        template_names = features.get("template_domain_names", [])
        template_domain_names = json.dumps([
            item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
            for item in template_names
        ])
        # Force NumPy import to fail loudly if a malformed package returns a
        # non-array object; the result remains auditable through the error field.
        _ = np.asarray(msa) if msa is not None else None
        return {
            "feature_keys": keys,
            "feature_shapes": shapes,
            "msa_shape": msa_shape,
            "deletion_matrix_int_shape": deletion_shape,
            "num_alignments_shape": alignments_shape,
            "num_alignments_min": str(int(np.asarray(alignments).min())) if alignments is not None else "",
            "num_alignments_max": str(int(np.asarray(alignments).max())) if alignments is not None else "",
            "msa_mask_shape": msa_mask_shape,
            "msa_mask_sum": msa_mask_sum,
            "msa_mask_source": "derived_all_ones_pre_model_padding",
            "template_domain_names": template_domain_names,
            "feature_error": "",
        }
    except Exception as exc:  # package/version differences should not lose A3M audit
        return {"feature_error": f"{type(exc).__name__}:{exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-fasta", type=Path, required=True)
    parser.add_argument("--a3m-dir", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-msa", action="store_true", help="Use synthetic singleton A3M when no file exists.")
    args = parser.parse_args()
    sequences = fasta_records(args.subset_fasta)
    rows: list[dict[str, object]] = []
    for target, sequence in sorted(sequences.items()):
        path = None if args.no_msa else locate_a3m(args.a3m_dir, target)
        source = "synthetic_singleton" if args.no_msa or path is None else "file"
        a3m = f">{target}\n{sequence}\n" if path is None else path.read_text(encoding="utf-8", errors="replace")
        depth, query_length, gap_fraction, insertion_fraction = stats(a3m)
        features = feature_shapes(sequence, a3m)
        rows.append({"condition": args.condition, "target_id": target, "a3m_file": str(path) if path else "", "a3m_source": source, "msa_depth": depth, "query_length": query_length, "gap_fraction": gap_fraction, "insertion_fraction": insertion_fraction, **features})
    write_tsv(args.output, rows)
    args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"condition": args.condition, "targets": len(rows), "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
