#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ss_upper_limit.round2_prepare import prepare_round2


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Round-2 SCOPe/CATH domains, DSSP labels and canonical pairs.")
    parser.add_argument("project_root", type=Path)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dssp-executable", default="mkdssp")
    parser.add_argument("--alignment-methods", default="needleman_wunsch,smith_waterman")
    parser.add_argument("--max-pairs-per-family", type=int, default=0)
    args = parser.parse_args()
    output_dir = args.output_dir or args.project_root / "outputs/analysis/round2_prepared"
    methods = tuple(item.strip() for item in args.alignment_methods.split(",") if item.strip())
    print(json.dumps(prepare_round2(args.annotations.resolve(), output_dir.resolve(), args.project_root.resolve(), args.dssp_executable, methods, args.max_pairs_per_family), indent=2))


if __name__ == "__main__":
    main()
