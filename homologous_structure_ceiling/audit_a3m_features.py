#!/usr/bin/env python3
"""Audit A3M/MSA depth, gaps and deletion-like insertions for model inputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def records(path: Path) -> list[tuple[str, str]]:
    output: list[tuple[str, str]] = []
    header = ""
    sequence: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(">"):
            if header:
                output.append((header, "".join(sequence)))
            header, sequence = line[1:].strip(), []
        elif line.strip() and not line.startswith("#"):
            sequence.append(line.strip())
    if header:
        output.append((header, "".join(sequence)))
    return output


def sequence_identity(left: str, right: str) -> float:
    comparable = [(a, b) for a, b in zip(left, right) if a not in "-." and b not in "-."]
    return sum(a == b for a, b in comparable) / len(comparable) if comparable else 0.0


def sampled_indices(size: int, limit: int) -> list[int]:
    """Select a deterministic, evenly spaced sample while always retaining query row 0."""
    if limit <= 0 or size <= limit:
        return list(range(size))
    if limit == 1:
        return [0]
    return [0] + sorted({1 + math.floor(i * (size - 1) / (limit - 1)) for i in range(limit - 1)})


def audit(path: Path, neff_max_sequences: int = 256) -> dict[str, object]:
    rows = records(path)
    if not rows:
        return {"target_id": path.stem.split("_")[0], "file": str(path), "msa_depth": 0, "query_length": 0, "aligned_length": 0, "gap_fraction": 0.0, "insertion_fraction": 0.0}
    aligned_length = max(len(sequence.replace("-", "")) for _, sequence in rows)
    chars = "".join(sequence for _, sequence in rows)
    gaps = sum(char in "-." for char in chars)
    insertions = sum(char.islower() for char in chars)
    query = rows[0][1].upper()
    identities: list[float] = []
    for _, sequence in rows[1:]:
        seq = sequence.upper()
        comparable = [(a, b) for a, b in zip(query, seq) if a not in "-." and b not in "-."]
        if comparable:
            identities.append(sum(a == b for a, b in comparable) / len(comparable))
    # A lightweight, deterministic Neff estimate: cluster rows at 80% identity
    # and sum inverse cluster sizes. It is not a replacement for HH-suite Neff,
    # but is explicitly labeled as a proxy and is reproducible from A3M alone.
    all_sequences = [sequence.upper() for _, sequence in rows]
    indices = sampled_indices(len(all_sequences), neff_max_sequences)
    sequences = [all_sequences[index] for index in indices]
    cluster_sizes = []
    for sequence in sequences:
        similar = 0
        for other in sequences:
            identity = sequence_identity(sequence, other)
            if identity >= 0.8:
                similar += 1
        cluster_sizes.append(max(1, similar))
    sampled_neff = sum(1.0 / size for size in cluster_sizes)
    # Scale the sampled estimate to the full alignment depth.  It remains a
    # deliberately labelled proxy, but avoids an unbounded O(N^2 L) audit on
    # alignments with tens of thousands of rows.
    neff_proxy = sampled_neff * len(all_sequences) / max(1, len(sequences))
    return {
        "target_id": path.stem.split("_")[0],
        "file": str(path),
        "msa_depth": len(rows),
        "query_length": len(rows[0][1].replace("-", "")),
        "aligned_length": max(len(sequence) for _, sequence in rows),
        "gap_fraction": gaps / max(1, len(chars)),
        "insertion_fraction": insertions / max(1, len(chars)),
        "mean_homolog_identity": sum(identities) / len(identities) if identities else 1.0,
        "neff_proxy": neff_proxy,
        "neff_rows_used": len(sequences),
        "neff_sampled": len(sequences) < len(all_sequences),
        "query_header": rows[0][0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="A3M file or directory of A3M files.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--neff-max-sequences",
        type=int,
        default=256,
        help="Maximum deterministic sample used for the O(N^2) Neff proxy; 0 uses all rows.",
    )
    args = parser.parse_args()
    paths = sorted(args.input.rglob("*.a3m")) if args.input.is_dir() else [args.input]
    if not paths:
        raise SystemExit(f"No A3M files found under {args.input}")
    rows = [audit(path, args.neff_max_sequences) for path in paths]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(args.output.suffix + ".json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(rows), "output": str(args.output.resolve())}, indent=2))


if __name__ == "__main__":
    main()
