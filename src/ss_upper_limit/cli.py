from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .paths import build_paths
from .phase1 import deduplicate_targets, query_rcsb_targets
from .phase2 import download_pdb_structures, index_prediction_outputs, run_prediction_batch
from .phase3 import assign_dssp_for_source
from .phase5 import evaluate
from .round1 import run_round1
from .round2 import run_round2
from .round2_prepare import prepare_round2


def _common_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ssul")
    parser.add_argument(
        "--config",
        default="config.toml",
        help="Path to the project config TOML file. Defaults to ./config.toml.",
    )
    return parser


def _load_context(config_path: str) -> tuple[dict, object]:
    config = load_config(config_path)
    paths = build_paths(config["_project_root"])
    paths.ensure()
    return config, paths


def main() -> None:
    parser = _common_parser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("phase1-query")
    subparsers.add_parser("phase1-dedupe")
    subparsers.add_parser("phase2-download-pdb")
    subparsers.add_parser("phase2-index")
    subparsers.add_parser("phase2-predict")

    dssp_parser = subparsers.add_parser("phase3-dssp")
    dssp_parser.add_argument(
        "--source",
        choices=("pdb", "af2", "both"),
        default="both",
        help="Which structures to run DSSP on.",
    )

    subparsers.add_parser("phase5-evaluate")
    round1_parser = subparsers.add_parser(
        "round1-run",
        help="Run the first-round manifest, paired, threshold, bootstrap, stratification and audit analyses.",
    )
    round1_parser.add_argument("--output-dir", default=None)
    round1_parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    round1_parser.add_argument("--seed", type=int, default=20260824)
    round1_parser.add_argument("--reference-cutoff", default="2022-12-31")
    round1_parser.add_argument("--workspaces", default=None, help="Comma-separated workspace names; default is all discovered workspaces.")
    round1_parser.add_argument("--no-resume", action="store_true", help="Discard partial checkpoints and start from scratch.")
    round1_parser.add_argument("--quiet", action="store_true", help="Suppress progress messages.")
    round1_parser.add_argument("--family-annotations", default=None, help="Optional SCOPe/CATH annotation TSV keyed by target_id (and optionally workspace).")
    round2_parser = subparsers.add_parser("round2-run", help="Run the SCOPe/CATH homolog ceiling analysis on a canonical pair TSV.")
    round2_parser.add_argument("--pairs", required=True, help="Canonical aligned homolog-pair TSV.")
    round2_parser.add_argument("--output-dir", default=None)
    round2_parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
    round2_parser.add_argument("--seed", type=int, default=20260824)
    prepare_parser = subparsers.add_parser("round2-prepare", help="Prepare SCOPe/CATH domains, DSSP labels and canonical Round-2 pairs.")
    prepare_parser.add_argument("--annotations", required=True, help="SCOPe/CATH domain annotation TSV.")
    prepare_parser.add_argument("--output-dir", default=None)
    prepare_parser.add_argument("--dssp-executable", default="mkdssp")
    prepare_parser.add_argument("--alignment-methods", default="needleman_wunsch,smith_waterman")
    prepare_parser.add_argument("--max-pairs-per-family", type=int, default=0)
    subparsers.add_parser("run-all")

    args = parser.parse_args()
    config, paths = _load_context(args.config)

    if args.command == "phase1-query":
        dataframe = query_rcsb_targets(config, paths)
        print(f"Phase 1 query finished: {len(dataframe)} candidate monomeric protein chains.")
        return
    if args.command == "phase1-dedupe":
        dataframe = deduplicate_targets(config, paths)
        print(f"Phase 1 dedupe finished: {len(dataframe)} nonredundant targets.")
        return
    if args.command == "phase2-download-pdb":
        dataframe = download_pdb_structures(config, paths)
        print(f"Phase 2 PDB download finished: {len(dataframe)} structures saved.")
        return
    if args.command == "phase2-index":
        dataframe = index_prediction_outputs(paths)
        found = int((dataframe["status"] == "ok").sum())
        print(f"Prediction indexing finished: {found}/{len(dataframe)} targets resolved.")
        return
    if args.command == "phase2-predict":
        dataframe = run_prediction_batch(config, paths)
        found = int((dataframe["status"] == "ok").sum())
        print(f"Prediction command finished: {found}/{len(dataframe)} targets resolved.")
        return
    if args.command == "phase3-dssp":
        if args.source in {"pdb", "both"}:
            manifest = assign_dssp_for_source(config, paths, "pdb")
            ok = int(manifest["status"].eq("ok").sum())
            print(f"PDB DSSP finished: {ok}/{len(manifest)} targets succeeded.")
        if args.source in {"af2", "both"}:
            manifest = assign_dssp_for_source(config, paths, "af2")
            ok = int(manifest["status"].eq("ok").sum())
            print(f"AF2 DSSP finished: {ok}/{len(manifest)} targets succeeded.")
        return
    if args.command == "phase5-evaluate":
        summary = evaluate(config, paths)
        print(json.dumps(summary, indent=2))
        return
    if args.command == "round1-run":
        output_dir = Path(args.output_dir).resolve() if args.output_dir else paths.root / "outputs/analysis/round1"
        result = run_round1(
            paths.root,
            output_dir,
            bootstrap_repetitions=args.bootstrap_repetitions,
            seed=args.seed,
            reference_cutoff=args.reference_cutoff,
            selected_workspaces={item.strip() for item in args.workspaces.split(",") if item.strip()} if args.workspaces else None,
            resume=not args.no_resume,
            progress=not args.quiet,
            family_annotations=Path(args.family_annotations).resolve() if args.family_annotations else None,
        )
        print(json.dumps(result, indent=2))
        return
    if args.command == "round2-run":
        output_dir = Path(args.output_dir).resolve() if args.output_dir else paths.root / "outputs/analysis/round2"
        result = run_round2(Path(args.pairs).resolve(), output_dir, bootstrap_repetitions=args.bootstrap_repetitions, seed=args.seed)
        print(json.dumps(result, indent=2))
        return
    if args.command == "round2-prepare":
        output_dir = Path(args.output_dir).resolve() if args.output_dir else paths.root / "outputs/analysis/round2_prepared"
        methods = tuple(item.strip() for item in args.alignment_methods.split(",") if item.strip())
        result = prepare_round2(Path(args.annotations).resolve(), output_dir, project_root=paths.root, dssp_executable=args.dssp_executable, alignment_methods=methods, max_pairs_per_family=args.max_pairs_per_family)
        print(json.dumps(result, indent=2))
        return
    if args.command == "run-all":
        query_rcsb_targets(config, paths)
        deduplicate_targets(config, paths)
        download_pdb_structures(config, paths)
        run_prediction_batch(config, paths)
        assign_dssp_for_source(config, paths, "pdb")
        assign_dssp_for_source(config, paths, "af2")
        summary = evaluate(config, paths)
        print(json.dumps(summary, indent=2))
        return


if __name__ == "__main__":
    main()
