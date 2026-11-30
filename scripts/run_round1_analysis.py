#!/usr/bin/env python3
"""Run the complete first-round analysis on existing prediction workspaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ss_upper_limit.round1 import run_round1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default="./research")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--reference-cutoff", default="2022-12-31")
    parser.add_argument("--workspaces", default=None, help="Comma-separated workspace names; default is all discovered workspaces.")
    parser.add_argument("--no-resume", action="store_true", help="Discard partial checkpoints and start the selected analysis from scratch.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress messages.")
    args = parser.parse_args()
    project_root = Path(args.project_root).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else project_root / "outputs/analysis/round1"
    selected = {item.strip() for item in args.workspaces.split(",") if item.strip()} if args.workspaces else None
    result = run_round1(project_root, output_dir, args.bootstrap_repetitions, args.seed, args.reference_cutoff, selected, resume=not args.no_resume, progress=not args.quiet)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
