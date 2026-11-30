#!/usr/bin/env python3
"""Re-score the frozen 11-condition CATH model matrix by coordinate-derived contact AP."""
from pathlib import Path
import csv, hashlib, json, math, sys, tomllib
import numpy as np

PROJECT = Path("./research")
BASE = PROJECT / "homologous_structure_ceiling/model_runs/temporal_model_complete"
EVAL = BASE / "unmasked_evaluation"
OUT = PROJECT / "homologous_structure_ceiling/model_runs/model_contact_ap_20261030"
RUNNER = PROJECT / "homologous_structure_ceiling/run_experiment.py"
sys.path.insert(0, str(RUNNER.parent))
import run_experiment as re
from ss_upper_limit import phase5 as p5

CONDITIONS = {
    "single_r1": ("af2/single_sequence_templates_off_r1", "predictions"),
    "single_r4": ("af2/single_sequence_templates_off_r4", "predictions"),
    "single_r8": ("af2/single_sequence_templates_off_r8", "predictions"),
    "msa_r1": ("af2/mmseqs2_uniref_env_templates_off_r1", "predictions"),
    "msa_r4": ("af2/mmseqs2_uniref_env_templates_off_r4", "predictions"),
    "msa_r8": ("af2/mmseqs2_uniref_env_templates_off_r8", "predictions"),
    "single_template_r4": ("af2/single_sequence_templates_on_r4", "predictions"),
    "msa_template_r4": ("af2/mmseqs2_uniref_env_templates_on_r4", "predictions"),
    "esmfold_r1": ("esmfold/recycle_1", "outputs/phase2/predicted_structures"),
    "esmfold_r4": ("esmfold/recycle_4", "outputs/phase2/predicted_structures"),
    "esmfold_r8": ("esmfold/recycle_8", "outputs/phase2/predicted_structures"),
}
CONDITION_ORDER = list(CONDITIONS)
CONTRASTS = [
    ("msa_r1", "single_r1"),
    ("msa_r4", "single_r4"),
    ("msa_r8", "single_r8"),
    ("msa_template_r4", "single_template_r4"),
    ("esmfold_r4", "single_r4"),
    ("esmfold_r4", "msa_r4"),
]
BOOTSTRAPS = 5000
BOOTSTRAP_SEED = 20261030

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read_tsv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def write_tsv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def finite_atom_mask(structure):
    return np.isfinite(structure.contact_atom).all(axis=1)

def load_target_dssp(path, target):
    rows = read_tsv(path)
    result = {}
    for row in rows:
        if row.get("target_id") != target:
            raise ValueError(f"Unexpected target in DSSP file {path}: {row.get('target_id')}")
        i = int(row["seq_index"]) - 1
        if i in result:
            raise ValueError(f"Duplicate DSSP position {i+1} in {path}")
        result[i] = row
    return result

def matches_numeric(actual, raw, tolerance=1e-12):
    text = str(raw).strip()
    if not text:
        return not math.isfinite(float(actual))
    expected = float(text)
    if not math.isfinite(expected):
        return not math.isfinite(float(actual))
    return math.isclose(float(actual), expected, rel_tol=0, abs_tol=tolerance)

def average_and_ci(values, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan"), float("nan"), 0
    draws = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    reps = values[draws].mean(axis=1)
    return float(values.mean()), float(np.quantile(reps, .025)), float(np.quantile(reps, .975)), int(len(values))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = {}
    def hash_cached(path):
        key = str(path.resolve())
        if key not in cache:
            cache[key] = digest(path)
        return cache[key]

    family_source = BASE / "seed_replicates/summary/per_seed_target_metrics.tsv"
    family_rows = read_tsv(family_source)
    families = {}
    for row in family_rows:
        target, family = row["target_id"], row["family_id"]
        if target in families and families[target] != family:
            raise ValueError(f"Conflicting family assignment: {target}")
        families[target] = family

    official_path = EVAL / "summary/target_level_metrics_unmasked.tsv"
    official = {(r["condition"], r["target_id"]): r for r in read_tsv(official_path)}
    target_levels = {}
    records = []
    file_rows = []
    condition_hashes = {}
    cfg = {"contact_min_sequence_separation": 6, "contact_short_max": 12,
           "contact_medium_max": 24, "contact_distance_cutoff": 8.0}

    for condition, (rel, prediction_subdir) in CONDITIONS.items():
        run_root = EVAL / condition / "outputs"
        sequence_path = run_root / "phase1/nonredundant_targets.tsv"
        truth_manifest_path = run_root / "phase2/pdb_manifest.tsv"
        pred_manifest_path = run_root / "phase2/prediction_manifest.tsv"
        truth_dssp_dir = run_root / "phase3/dssp_pdb"
        pred_dssp_dir = run_root / "phase3/dssp_af2"
        config_path = EVAL / condition / "config.toml"
        manifests = [sequence_path, truth_manifest_path, pred_manifest_path,
                     run_root / "phase3/dssp_pdb_manifest.tsv",
                     run_root / "phase3/dssp_af2_manifest.tsv", config_path]
        for p in manifests:
            if not p.exists():
                raise FileNotFoundError(p)
            file_rows.append({"condition": condition, "role": "manifest", "path": str(p), "sha256": hash_cached(p)})
        target_rows = {r["target_id"]: r for r in read_tsv(sequence_path)}
        sequences = {k: v["sequence"] for k, v in target_rows.items()}
        truth_paths = {r["entry_id"]: Path(r["structure_file"]) for r in read_tsv(truth_manifest_path)}
        with config_path.open("rb") as f:
            condition_config = tomllib.load(f)
        prediction_chain_id = condition_config.get("phase2", {}).get("prediction_chain_id", "first")
        if str(prediction_chain_id).lower() == "first":
            prediction_chain_id = None
        pred_rows = read_tsv(pred_manifest_path)
        if len(pred_rows) != 200 or any(r["status"] != "ok" for r in pred_rows):
            raise ValueError(f"Prediction coverage/status failure for {condition}: {len(pred_rows)}")
        if set(sequences) != set(truth_paths) or set(sequences) != {r["target_id"] for r in pred_rows}:
            raise ValueError(f"Roster mismatch for {condition}")
        condition_hashes[condition] = {}
        for row in pred_rows:
            target = row["target_id"]
            seq = sequences[target]
            if target not in families:
                raise ValueError(f"Missing family assignment for {target}")
            truth_path = truth_paths[target]
            pred_path = Path(row["predicted_file"])
            dssp_truth_path = truth_dssp_dir / f"{target}.tsv"
            dssp_pred_path = pred_dssp_dir / f"{target}.tsv"
            for path, role in [(truth_path, "native_pdb"), (pred_path, "predicted_pdb"),
                               (dssp_truth_path, "native_dssp"), (dssp_pred_path, "predicted_dssp")]:
                if not path.exists():
                    raise FileNotFoundError(path)
                h = hash_cached(path)
                file_rows.append({"condition": condition, "target_id": target, "role": role,
                                  "path": str(path), "sha256": h})
                condition_hashes.setdefault(condition, {})[f"{target}:{role}"] = h

            target_row = target_rows[target]
            truth_df = p5._load_dssp_table(truth_dssp_dir, target)
            pred_df = p5._load_dssp_table(pred_dssp_dir, target)
            aligned = p5.build_masked_alignment(
                truth_df, pred_df, label_column="q5", use_plddt_mask=False, plddt_threshold=50.0
            )
            valid_seq_indices = aligned.loc[aligned["valid"], "seq_index"].astype(int).tolist()
            truth_coordinates = p5._extract_truth_contact_coordinates(
                truth_path, target_row.get("asym_id"),
                p5._normalize_chain_id(target_row.get("auth_asym_id"))
            )
            predicted_coordinates = p5._extract_predicted_contact_coordinates(
                pred_path, prediction_chain_id
            )
            common = [i for i in valid_seq_indices if i in truth_coordinates and i in predicted_coordinates]
            if len(common) < 2:
                raise ValueError(f"Insufficient common coordinate mask: {condition}/{target}")
            truth_coords = np.asarray([truth_coordinates[i] for i in common], dtype=np.float32)
            pred_coords = np.asarray([predicted_coordinates[i] for i in common], dtype=np.float32)
            seq_indices = np.asarray(common, dtype=int)
            metrics = p5.compute_contact_metrics(
                seq_indices=seq_indices, truth_coords=truth_coords, pred_coords=pred_coords,
                sequence_length=len(seq), distance_cutoff=8.0, min_sequence_separation=6
            )
            ii, jj = np.triu_indices(len(common), k=1)
            separations = np.abs(seq_indices[ii] - seq_indices[jj])
            truth_dist = np.linalg.norm(truth_coords[ii] - truth_coords[jj], axis=1)
            pred_dist = np.linalg.norm(pred_coords[ii] - pred_coords[jj], axis=1)
            all_mask = separations >= 6
            long_mask = separations >= 24
            all_ap = re._average_precision((truth_dist[all_mask] <= 8.0).tolist(), pred_dist[all_mask])
            long_ap = re._average_precision((truth_dist[long_mask] <= 8.0).tolist(), pred_dist[long_mask])
            expected = official.get((condition, target))
            if expected is None:
                raise ValueError(f"Official target metric missing: {condition}/{target}")
            mcc_match = matches_numeric(metrics["contact_mcc"], expected["contact_contact_mcc"])
            long_mcc_match = matches_numeric(metrics["range_metrics"]["long"]["contact_mcc"], expected["contact_long_contact_mcc"])
            pair_match = metrics["candidate_pair_count"] == int(expected["contact_candidate_pair_count"])
            counts_match = (
                metrics["true_contact_count"] == int(expected["contact_true_contact_count"])
                and metrics["predicted_contact_count"] == int(expected["contact_predicted_contact_count"])
                and metrics["shared_contact_count"] == int(expected["contact_shared_contact_count"])
            )
            if not (mcc_match and long_mcc_match and pair_match and counts_match):
                raise ValueError(f"Independent contact-label audit mismatch: {condition}/{target}; "
                                 f"pairs {metrics['candidate_pair_count']}/{expected['contact_candidate_pair_count']}; "
                                 f"MCC {metrics['contact_mcc']}/{expected['contact_contact_mcc']}")
            records.append({
                "condition": condition, "target_id": target, "family_id": families[target],
                "inference_seed": "20260912" if condition.startswith(("single_", "msa_")) else "deterministic_or_unrecorded",
                "valid_residues": metrics["residue_count"], "candidate_pairs": metrics["candidate_pair_count"],
                "native_contacts": metrics["true_contact_count"], "predicted_contacts": metrics["predicted_contact_count"],
                "contact_ap": all_ap, "contact_mcc_recomputed": metrics["contact_mcc"],
                "long_candidate_pairs": metrics["range_metrics"]["long"]["candidate_pair_count"],
                "long_native_contacts": metrics["range_metrics"]["long"]["true_contact_count"],
                "long_contact_ap": long_ap,
                "long_contact_mcc_recomputed": metrics["range_metrics"]["long"]["contact_mcc"],
                "official_contact_counts_and_mcc_match": True,
            })
        target_levels[condition] = {r["target_id"]: r for r in records if r["condition"] == condition}
        print(f"[R15] {condition}: {len(target_levels[condition])}/200 targets reconciled", flush=True)

    unique_families = {r["target_id"]: r["family_id"] for r in records}
    if len(unique_families) != 200 or len(set(unique_families.values())) != 200:
        raise ValueError(f"Expected 200 one-target families; got {len(set(unique_families.values()))}")
    per_target = OUT / "per_target_contact_ap.tsv"
    write_tsv(per_target, records)

    summary = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for condition in CONDITION_ORDER:
        rows = target_levels[condition]
        family_rows_for = []
        for endpoint in ["contact_ap", "long_contact_ap"]:
            family_vals = [float(r[endpoint]) for r in rows.values() if math.isfinite(float(r[endpoint]))]
            mean, lo, hi, n = average_and_ci(family_vals, rng)
            summary.append({"condition": condition, "endpoint": endpoint, "family_macro_mean": mean,
                            "ci_low": lo, "ci_high": hi, "n_families": n, "n_targets": len(family_vals),
                            "bootstrap_repetitions": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED,
                            "bootstrap_unit": "family"})
    write_tsv(OUT / "family_macro_contact_ap_5000.tsv", summary)

    contrast_rows = []
    for high, low in CONTRASTS:
        for endpoint in ["contact_ap", "long_contact_ap"]:
            shared = sorted(set(target_levels[high]) & set(target_levels[low]))
            by_family = {}
            for target in shared:
                a, b = target_levels[high][target], target_levels[low][target]
                va, vb = float(a[endpoint]), float(b[endpoint])
                if math.isfinite(va) and math.isfinite(vb):
                    by_family.setdefault(a["family_id"], []).append(va - vb)
            diffs = np.asarray([np.mean(v) for v in by_family.values()], dtype=float)
            mean, lo, hi, n = average_and_ci(diffs, rng)
            contrast_rows.append({"contrast": f"{high}_minus_{low}", "condition_high": high,
                                  "condition_low": low, "endpoint": endpoint,
                                  "family_macro_difference": mean, "ci_low": lo, "ci_high": hi,
                                  "n_families": n, "bootstrap_repetitions": BOOTSTRAPS,
                                  "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_unit": "paired_family"})
    write_tsv(OUT / "paired_contact_ap_contrasts_5000.tsv", contrast_rows)
    write_tsv(OUT / "input_file_hashes.tsv", file_rows)
    meta = {
        "analysis_id": "R15_model_matrix_coordinate_contact_ap_20261030",
        "state": "complete_all_11_conditions_200_targets_each",
        "estimand": "family-macro AP from negative predicted Cbeta distances (Gly C-alpha), scored against native Cbeta contacts (Gly C-alpha)",
        "contact_cutoff_angstrom": 8.0, "minimum_sequence_separation": 6,
        "long_range_minimum_sequence_separation": 24,
        "residue_mask": "official unmasked Q5 alignment validity (native modeled with Q5 label, predicted Q5 label) intersected with coordinates extracted by the project phase5 evaluator",
        "conditions": CONDITION_ORDER, "targets_per_condition": 200, "unique_families": 200,
        "AF2_inference_seed": "20260912",
        "ESMFold_recycle_settings": ["r1", "r4", "r8"],
        "bootstrap_repetitions": BOOTSTRAPS, "bootstrap_seed": BOOTSTRAP_SEED,
        "independent_reconciliation": "all 2,200 per-target rows exactly match the existing unmasked evaluation's candidate-pair counts, native/predicted/shared contact counts, all-range MCC, and long-range MCC",
        "source_files_sha256": {str(p): hash_cached(p) for p in [
            family_source, official_path, BASE/"unmasked_evaluation/summary/family_bootstrap/summary_metadata.json"]},
        "outputs_sha256": {},
    }
    for p in [per_target, OUT/"family_macro_contact_ap_5000.tsv",
              OUT/"paired_contact_ap_contrasts_5000.tsv", OUT/"input_file_hashes.tsv"]:
        meta["outputs_sha256"][str(p)] = digest(p)
    meta_path = OUT / "analysis_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(OUT), "target_rows": len(records),
                      "summary_rows": len(summary), "contrast_rows": len(contrast_rows),
                      "input_files_hashed": len(file_rows),
                      "outputs": meta["outputs_sha256"]}, indent=2))

if __name__ == "__main__":
    main()
