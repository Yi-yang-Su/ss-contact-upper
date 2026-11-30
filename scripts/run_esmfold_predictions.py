#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any


VALID_ESMFOLD_AA = set("ACDEFGHIKLMNPQRSTVWYX")


@dataclass(frozen=True)
class FastaRecord:
    target_id: str
    header: str
    sequence: str


def _parse_fasta(path: Path) -> list[FastaRecord]:
    records: list[FastaRecord] = []
    header: str | None = None
    parts: list[str] = []

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append(_build_record(header, parts))
            header = line[1:].strip()
            parts = []
        else:
            parts.append(line)

    if header is not None:
        records.append(_build_record(header, parts))
    return records


def _build_record(header: str, sequence_parts: list[str]) -> FastaRecord:
    target_id = header.split()[0]
    sequence = "".join(sequence_parts).replace(" ", "").replace("\t", "")
    if not target_id:
        raise ValueError(f"FASTA header has no target id: {header!r}")
    if not sequence:
        raise ValueError(f"FASTA record has no sequence: {target_id}")
    return FastaRecord(target_id=target_id, header=header, sequence=sequence)


def _safe_stem(target_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", target_id)


def _normalize_sequence(sequence: str) -> str:
    normalized = []
    for residue in sequence.upper():
        normalized.append(residue if residue in VALID_ESMFOLD_AA else "X")
    return "".join(normalized)


def _load_esmfold_model(device_name: str, chunk_size: int | None) -> tuple[Any, Any, Any]:
    try:
        import torch
        import esm
    except Exception as exc:
        raise RuntimeError(
            "ESMFold dependencies are missing. Install them in the active environment, "
            'for example: pip install "fair-esm[esmfold]".'
        ) from exc

    if not hasattr(esm, "pretrained") or not hasattr(esm.pretrained, "esmfold_v1"):
        raise RuntimeError("The installed esm package does not expose esm.pretrained.esmfold_v1().")

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for ESMFold, but torch.cuda.is_available() is false.")

    device = torch.device(device_name)
    model = esm.pretrained.esmfold_v1()
    model = model.eval().to(device)
    if chunk_size is not None:
        model.set_chunk_size(int(chunk_size))
    return torch, model, device


def _write_manifest(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "target_id",
        "predicted_file",
        "status",
        "sequence_length",
        "normalized_sequence_length",
        "seconds",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        writer.writerows(records)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _predict_one(
    *,
    torch: Any,
    model: Any,
    device: Any,
    sequence: str,
    num_recycles: int | None,
) -> str:
    kwargs: dict[str, Any] = {}
    if num_recycles is not None:
        kwargs["num_recycles"] = int(num_recycles)
    with torch.no_grad():
        pdb_text = model.infer_pdb(sequence, **kwargs)
    if getattr(device, "type", "") == "cuda":
        torch.cuda.empty_cache()
    return pdb_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local ESMFold predictions for an ss_upper_limit FASTA.")
    parser.add_argument("--input-fasta", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest-out", default=None, type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--chunk-size", default=None, type=int, help="ESMFold axial attention chunk size.")
    parser.add_argument("--num-recycles", default=4, type=int)
    parser.add_argument("--max-sequence-length", default=0, type=int, help="Skip sequences longer than this; 0 disables.")
    parser.add_argument("--target-limit", default=0, type=int, help="Smoke-test limit; 0 disables.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    input_fasta = args.input_fasta.resolve()
    output_dir = args.output_dir.resolve()
    manifest_out = (
        args.manifest_out.resolve()
        if args.manifest_out is not None
        else output_dir / "esmfold_prediction_manifest.tsv"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _parse_fasta(input_fasta)
    if args.target_limit:
        records = records[: int(args.target_limit)]
    if not records:
        raise SystemExit(f"No FASTA records found: {input_fasta}")

    print(f"Loading ESMFold model on device={args.device}", flush=True)
    torch, model, device = _load_esmfold_model(args.device, args.chunk_size)

    manifest_rows: list[dict[str, Any]] = _load_manifest(manifest_out) if args.skip_existing else []

    def upsert_manifest_row(row: dict[str, Any]) -> None:
        for index, existing in enumerate(manifest_rows):
            if existing.get("target_id") == row.get("target_id"):
                manifest_rows[index] = row
                return
        manifest_rows.append(row)

    started = time.time()
    ok_count = 0
    for index, record in enumerate(records, start=1):
        safe = _safe_stem(record.target_id)
        pdb_path = output_dir / f"{safe}.pdb"
        done_path = output_dir / f"{safe}.done.txt"
        error_path = output_dir / f"{safe}.error.txt"
        normalized_sequence = _normalize_sequence(record.sequence)
        row_started = time.time()

        print(f"[{index}/{len(records)}] {record.target_id} length={len(record.sequence)}", flush=True)
        if args.max_sequence_length and len(normalized_sequence) > int(args.max_sequence_length):
            status = f"skipped:sequence_length>{int(args.max_sequence_length)}"
            upsert_manifest_row(
                {
                    "target_id": record.target_id,
                    "predicted_file": "",
                    "status": status,
                    "sequence_length": len(record.sequence),
                    "normalized_sequence_length": len(normalized_sequence),
                    "seconds": 0.0,
                    "error": "",
                }
            )
            continue

        if args.skip_existing and pdb_path.exists() and pdb_path.stat().st_size > 0:
            done_path.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8")
            upsert_manifest_row(
                {
                    "target_id": record.target_id,
                    "predicted_file": str(pdb_path),
                    "status": "ok",
                    "sequence_length": len(record.sequence),
                    "normalized_sequence_length": len(normalized_sequence),
                    "seconds": 0.0,
                    "error": "",
                }
            )
            ok_count += 1
            continue

        try:
            pdb_text = _predict_one(
                torch=torch,
                model=model,
                device=device,
                sequence=normalized_sequence,
                num_recycles=args.num_recycles,
            )
            if "ATOM" not in pdb_text:
                raise RuntimeError("ESMFold returned a PDB string without ATOM records.")
            pdb_path.write_text(pdb_text, encoding="utf-8")
            done_path.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8")
            if error_path.exists():
                error_path.unlink()
            elapsed = time.time() - row_started
            upsert_manifest_row(
                {
                    "target_id": record.target_id,
                    "predicted_file": str(pdb_path),
                    "status": "ok",
                    "sequence_length": len(record.sequence),
                    "normalized_sequence_length": len(normalized_sequence),
                    "seconds": round(elapsed, 3),
                    "error": "",
                }
            )
            ok_count += 1
        except Exception as exc:
            if getattr(device, "type", "") == "cuda":
                torch.cuda.empty_cache()
            error_text = traceback.format_exc()
            error_path.write_text(error_text, encoding="utf-8")
            upsert_manifest_row(
                {
                    "target_id": record.target_id,
                    "predicted_file": "",
                    "status": f"error:{exc}",
                    "sequence_length": len(record.sequence),
                    "normalized_sequence_length": len(normalized_sequence),
                    "seconds": round(time.time() - row_started, 3),
                    "error": str(exc),
                }
            )
            print(f"ERROR {record.target_id}: {exc}", file=sys.stderr, flush=True)
            if args.fail_fast:
                raise
        finally:
            _write_manifest(manifest_out, manifest_rows)

    ok_count = sum(1 for row in manifest_rows if row.get("status") == "ok")
    _write_manifest(manifest_out, manifest_rows)
    metadata = {
        "input_fasta": str(input_fasta),
        "output_dir": str(output_dir),
        "device": str(device),
        "chunk_size": args.chunk_size,
        "num_recycles": args.num_recycles,
        "target_count": len(manifest_rows),
        "ok_count": ok_count,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (output_dir / "esmfold_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"ESMFold predictions finished: {ok_count}/{len(manifest_rows)} ok", flush=True)
    if ok_count != len(manifest_rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
