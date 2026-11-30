#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from ss_upper_limit.round2 import run_round2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Round-2 homolog ceiling analysis.")
    parser.add_argument("project_root", type=Path)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260824)
    args = parser.parse_args()
    output_dir = args.output_dir or args.project_root / "outputs/analysis/round2"
    print(run_round2(args.pairs.resolve(), output_dir.resolve(), args.bootstrap_repetitions, args.seed))


if __name__ == "__main__":
    main()

