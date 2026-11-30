from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Sequence


def normalize_sequence(sequence: str) -> str:
    return "".join(sequence.split()).upper()


def write_fasta(records: Iterable[tuple[str, str, str]], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record_id, description, sequence in records:
            header = record_id if not description else f"{record_id} {description}"
            handle.write(f">{header}\n")
            seq = normalize_sequence(sequence)
            for start in range(0, len(seq), 80):
                handle.write(seq[start : start + 80] + "\n")


def read_fasta_ids(path: str | Path) -> list[str]:
    ids: list[str] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                ids.append(line[1:].strip().split()[0])
    return ids


def dump_json(data: object, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def run_command(
    command: Sequence[str],
    cwd: str | Path | None = None,
    timeout: int | float | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        cwd=str(cwd) if cwd else None,
        check=True,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def format_command(tokens: Sequence[str], **kwargs: str) -> list[str]:
    return [token.format(**kwargs) for token in tokens]


def resolve_dssp_executable(preferred: str, allow_fallback: bool) -> str:
    # When ssul is launched by its absolute path, the conda environment's
    # ``bin`` directory is not necessarily present in PATH.  Probe next to
    # the running interpreter so ``mkdssp`` remains discoverable in that
    # common setup (while retaining normal PATH lookup first).
    preferred_path = Path(preferred)
    if preferred_path.is_absolute() and preferred_path.is_file() and os.access(preferred_path, os.X_OK):
        return str(preferred_path)
    if shutil.which(preferred):
        return preferred
    interpreter_candidate = Path(sys.executable).resolve().parent / preferred
    if interpreter_candidate.is_file() and os.access(interpreter_candidate, os.X_OK):
        return str(interpreter_candidate)
    if allow_fallback and preferred != "dssp" and shutil.which("dssp"):
        return "dssp"
    raise FileNotFoundError(
        f"DSSP executable '{preferred}' was not found. "
        "Install mkdssp/dssp or update [dssp].executable in config.toml."
    )
