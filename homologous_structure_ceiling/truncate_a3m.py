#!/usr/bin/env python3
"""Keep the query plus at most N-1 homolog rows in each A3M file."""

from __future__ import annotations

import argparse
from pathlib import Path


def truncate(text: str, depth: int) -> str:
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith(">") and current:
            blocks.append("\n".join(current))
            current = []
        if line.strip() or current:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return "\n".join(blocks[:depth]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", type=int, required=True)
    args = parser.parse_args()
    if args.depth < 1:
        raise SystemExit("--depth must be >= 1")
    paths = sorted(args.input.rglob("*.a3m")) if args.input.is_dir() else [args.input]
    if not paths:
        raise SystemExit(f"No A3M files found under {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)
    for source in paths:
        destination = args.output / source.name
        destination.write_text(truncate(source.read_text(encoding="utf-8", errors="replace"), args.depth), encoding="utf-8")
    print(f"files={len(paths)} depth={args.depth} output={args.output}")


if __name__ == "__main__":
    main()
