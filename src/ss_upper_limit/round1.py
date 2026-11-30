"""Round-1 analysis: manifest, paired model comparison, confidence intervals.

The module deliberately operates on the existing per-residue DSSP TSV files. It
does not rerun predictions or DSSP, so a round-1 analysis is cheap and fully
reproducible once the prediction workspaces are present.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .constants import DSSP_TO_Q8, Q3_STATES, Q5_STATES, Q8_STATES, Q8_TO_Q3, Q8_TO_Q5
from .secondary_metrics import mcc_summary_from_confusion
from .sov import compute_sov


SCHEMES = ("q3", "q5", "q8")
THRESHOLDS: tuple[float | None, ...] = (None, 30.0, 50.0, 70.0, 90.0)
MODEL_NAMES = ("af2", "msa", "esmfold")
DEFAULT_WORKSPACES = (
    ("main_run", "."),
    ("ready_run", "ready_run"),
    ("casp13_run", "benchmarks/casp13_run"),
    ("casp13_full_run", "benchmarks/casp13_full_run"),
    ("casp14_run", "benchmarks/casp14_run"),
    ("casp14_full_run", "benchmarks/casp14_full_run"),
    ("casp15_run", "benchmarks/casp15_run"),
    ("casp16_run", "benchmarks/casp16_run"),
    ("caths35_run", "benchmarks/caths35_run"),
    ("cb513_run", "benchmarks/cb513_run"),
    ("cb513_unique_run", "benchmarks/cb513_unique_run"),
    ("pdb_timesplit_nr25_run", "benchmarks/pdb_timesplit_nr25_run"),
    ("ts115_run", "benchmarks/ts115_run"),
)


@dataclass(frozen=True)
class Workspace:
    name: str
    source_root: Path
    msa_root: Path
    esmfold_root: Path

    @property
    def truth_dir(self) -> Path:
        return self.source_root / "outputs/phase3/dssp_pdb"

    @property
    def model_dirs(self) -> dict[str, Path]:
        return {
            "af2": self.source_root / "outputs/phase3/dssp_af2",
            "msa": self.msa_root / "outputs/phase3/dssp_af2",
            "esmfold": self.esmfold_root / "outputs/phase3/dssp_af2",
        }

    @property
    def target_manifest(self) -> Path:
        return self.source_root / "outputs/phase1/nonredundant_targets.tsv"


def discover_workspaces(project_root: Path, selected: set[str] | None = None) -> list[Workspace]:
    rows: list[Workspace] = []
    for name, relative in DEFAULT_WORKSPACES:
        if selected is not None and name not in selected:
            continue
        source = project_root if relative == "." else project_root / relative
        if not source.exists():
            continue
        msa = project_root / "msa_runs" / name
        esmfold = project_root / "esmfold_runs" / name
        if (source / "outputs/phase1/nonredundant_targets.tsv").exists():
            rows.append(Workspace(name, source, msa, esmfold))
    return rows


def _read_table(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    frame = pd.read_csv(path, sep="\t")
    for column in ("raw_dssp", "q8", "q5", "q3"):
        if column not in frame:
            frame[column] = pd.NA
        frame[column] = frame[column].replace({"": pd.NA, "-": pd.NA})
    if frame["raw_dssp"].notna().any():
        frame["q8"] = frame["raw_dssp"].map(lambda value: DSSP_TO_Q8.get(str(value).strip() or " ", pd.NA)).where(frame["raw_dssp"].notna(), frame["q8"])
    q5_fallback = frame["q8"].map(Q8_TO_Q5)
    q3_fallback = frame["q8"].map(Q8_TO_Q3)
    frame["q5"] = frame["q5"].where(frame["q5"].notna(), q5_fallback)
    frame["q3"] = frame["q3"].where(frame["q3"].notna(), q3_fallback)
    if "modeled" not in frame:
        frame["modeled"] = frame[["q8", "q5", "q3"]].notna().any(axis=1)
    frame["modeled"] = frame["modeled"].fillna(False).astype(bool)
    if "seq_index" in frame:
        frame["seq_index"] = pd.to_numeric(frame["seq_index"], errors="coerce").astype("Int64")
    return frame


def _target_table(directory: Path, target_id: str) -> pd.DataFrame | None:
    return _read_table(directory / f"{target_id}.tsv")


def _labels(frame: pd.DataFrame, scheme: str) -> pd.Series:
    if scheme not in frame:
        return pd.Series(pd.NA, index=frame.index, dtype="object")
    return frame[scheme].replace({"": pd.NA, "-": pd.NA})


def _threshold_name(value: float | None) -> str:
    return "unmasked" if value is None else f"plddt_{int(value)}"


def _finite(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _chunked_sov(truth: list[str], prediction: list[str], valid: np.ndarray, states: tuple[str, ...]) -> float:
    scores: list[tuple[float, int]] = []
    start = None
    for index, is_valid in enumerate(valid.tolist() + [False]):
        if is_valid and start is None:
            start = index
        elif not is_valid and start is not None:
            chunk_truth = truth[start:index]
            chunk_prediction = prediction[start:index]
            result = _finite(compute_sov(chunk_truth, chunk_prediction, states=states)["overall"])
            if result is not None and chunk_truth:
                scores.append((result, len(chunk_truth)))
            start = None
    if not scores:
        return float("nan")
    return float(sum(score * count for score, count in scores) / sum(count for _, count in scores))


def _target_metrics_from_merged(merged: pd.DataFrame, scheme: str, threshold: float | None) -> dict[str, Any]:
    states = {"q3": Q3_STATES, "q5": Q5_STATES, "q8": Q8_STATES}[scheme]
    truth_label = merged["truth_label"].astype("string")
    pred_label = merged["pred_label"].astype("string")
    valid = merged["truth_modeled"].astype(bool) & merged["pred_modeled"].astype(bool)
    valid &= truth_label.notna() & pred_label.notna()
    if threshold is not None:
        plddt = pd.to_numeric(merged.get("plddt", pd.Series(np.nan, index=merged.index)), errors="coerce")
        valid &= plddt >= threshold
    denominator = int((merged["truth_modeled"].astype(bool) & truth_label.notna()).sum())
    valid_count = int(valid.sum())
    if valid_count == 0:
        return {"valid_residues": 0, "denominator_residues": denominator, "coverage": 0.0, "exact": np.nan, "sov": np.nan, "mcc": np.nan}
    y_true = truth_label[valid].tolist()
    y_pred = pred_label[valid].tolist()
    exact = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    confusion = pd.crosstab(pd.Series(y_true, name="truth"), pd.Series(y_pred, name="pred")).reindex(index=states, columns=states, fill_value=0)
    mcc = mcc_summary_from_confusion(confusion).get("mcc_weighted_by_support", np.nan)
    ordered = merged.sort_values("seq_index")
    ordered_truth = ordered["truth_label"].astype("string").fillna("").tolist()
    ordered_pred = ordered["pred_label"].astype("string").fillna("").tolist()
    ordered_valid = valid.loc[ordered.index].to_numpy(dtype=bool)
    sov = _chunked_sov(ordered_truth, ordered_pred, ordered_valid, states)
    return {
        "valid_residues": valid_count,
        "denominator_residues": denominator,
        "coverage": valid_count / denominator if denominator else np.nan,
        "exact": exact,
        "sov": sov,
        "mcc": mcc,
    }


def _merge_prediction_tables(truth: pd.DataFrame, prediction: pd.DataFrame) -> pd.DataFrame:
    truth_columns = ["seq_index", "modeled", "q3", "q5", "q8"]
    pred_columns = ["seq_index", "modeled", "q3", "q5", "q8"]
    if "plddt" in prediction:
        pred_columns.append("plddt")
    truth_part = truth[truth_columns].rename(columns={"modeled": "truth_modeled", "q3": "truth_q3", "q5": "truth_q5", "q8": "truth_q8"})
    pred_part = prediction[pred_columns].rename(columns={"modeled": "pred_modeled", "q3": "pred_q3", "q5": "pred_q5", "q8": "pred_q8"})
    return truth_part.merge(pred_part, on="seq_index", how="inner", sort=False).sort_values("seq_index")


def _target_ids(workspace: Workspace) -> list[str]:
    if not workspace.target_manifest.exists():
        return []
    frame = pd.read_csv(workspace.target_manifest, sep="\t", usecols=["target_id"])
    return frame["target_id"].astype(str).tolist()


def _atomic_replace(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, destination)


def _progress(message: str, *, done: int, total: int, started: float, final: bool = False) -> None:
    elapsed = max(time.monotonic() - started, 1e-6)
    rate = done / elapsed
    eta = (total - done) / rate if rate > 0 else float("inf")
    eta_text = "--:--" if not math.isfinite(eta) else time.strftime("%H:%M:%S", time.gmtime(max(0, int(eta))))
    text = f"[round1] {message}: {done}/{total} ({done / total:.1%}) rate={rate:.2f}/s ETA={eta_text}"
    print(text, flush=True)


def _metadata_value(meta: dict[str, Any], *names: str, default: Any = "") -> Any:
    for name in names:
        value = meta.get(name)
        if value is not None and str(value) not in {"", "nan", "<NA>"}:
            return value
    return default


def _structure_metadata(path: Path | None, *, truth: bool = False) -> dict[str, Any]:
    """Extract reproducibility fields from one per-residue DSSP table."""
    if path is None or not path.exists():
        return {"missing_fraction": np.nan, "mean_plddt": np.nan, "chain_id": "", "prediction": ""}
    frame = _read_table(path)
    if frame is None or frame.empty:
        return {"missing_fraction": np.nan, "mean_plddt": np.nan, "chain_id": "", "prediction": str(path)}
    modeled = frame["modeled"].astype(bool) if "modeled" in frame else pd.Series(True, index=frame.index)
    missing_fraction = float(1.0 - modeled.mean()) if len(frame) else np.nan
    plddt = pd.to_numeric(frame.get("plddt", pd.Series(dtype=float)), errors="coerce")
    chain = str(frame["chain_id"].dropna().iloc[0]) if "chain_id" in frame and frame["chain_id"].notna().any() else ""
    return {
        "missing_fraction": missing_fraction if truth else np.nan,
        "mean_plddt": float(plddt.mean()) if plddt.notna().any() else np.nan,
        "chain_id": chain,
        "prediction": str(path),
    }


def _msa_metadata(workspace: Workspace, target_id: str) -> tuple[float, float]:
    """Return MSA depth and Neff when an A3M is available; otherwise NaN."""
    candidates = list(workspace.msa_root.glob(f"**/{target_id}*.a3m")) if workspace.msa_root.exists() else []
    if not candidates:
        return np.nan, np.nan
    try:
        text = candidates[0].read_text(encoding="utf-8", errors="ignore")
        depth = float(sum(line.startswith(">") for line in text.splitlines()))
        return depth, np.nan
    except OSError:
        return np.nan, np.nan


def build_manifest(project_root: Path, output: Path, selected_workspaces: set[str] | None = None, progress: bool = True) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    workspaces = discover_workspaces(project_root, selected_workspaces)
    total = sum(len(_target_ids(workspace)) for workspace in workspaces)
    done = 0
    started = time.monotonic()
    for workspace in workspaces:
        metadata = _read_table(workspace.target_manifest)
        metadata = metadata if metadata is not None else pd.DataFrame()
        if "target_id" in metadata:
            duplicate_count = int(metadata["target_id"].duplicated(keep="first").sum())
            metadata = metadata.drop_duplicates("target_id", keep="first")
            metadata_by_id = metadata.set_index("target_id", drop=False).to_dict("index")
        else:
            duplicate_count = 0
            metadata_by_id = {}
        ids = sorted(set(_target_ids(workspace)) | {path.stem for path in workspace.truth_dir.glob("*.tsv")})
        for target_id in ids:
            meta = metadata_by_id.get(target_id, {})
            truth_path = workspace.truth_dir / f"{target_id}.tsv"
            truth_info = _structure_metadata(truth_path, truth=True)
            model_paths = {model: directory / f"{target_id}.tsv" for model, directory in workspace.model_dirs.items()}
            model_info = {model: _structure_metadata(path) for model, path in model_paths.items()}
            target_parts = str(target_id).rsplit("_", 1)
            sequence = _metadata_value(meta, "sequence", "seqres", default="")
            sequence_length = _metadata_value(meta, "sequence_length", default=(len(str(sequence)) if sequence else ""))
            msa_depth, neff = _msa_metadata(workspace, target_id)
            record: dict[str, Any] = {
                "workspace": workspace.name,
                "target_id": target_id,
                "source_root": str(workspace.source_root),
                "dataset_source": workspace.name,
                "sequence": sequence,
                "release_date": meta.get("release_date", ""),
                "sequence_length": sequence_length,
                "pdb_id": _metadata_value(meta, "pdb_id", "entry_id", default=target_parts[0]),
                "chain_id": _metadata_value(meta, "chain_id", "auth_asym_id", "asym_id", default=truth_info["chain_id"] or (target_parts[1] if len(target_parts) > 1 else "")),
                "experimental_method": meta.get("experimental_method", ""),
                "resolution": meta.get("resolution", ""),
                "pdb_resolution": _metadata_value(meta, "pdb_resolution", "resolution", default=""),
                "pdb_missing_fraction": truth_info["missing_fraction"],
                "af2_mean_plddt": model_info["af2"]["mean_plddt"],
                "msa_depth": msa_depth,
                "neff": neff,
                "scop_class": meta.get("scop_class", "unknown"),
                "cath_class": meta.get("cath_class", "unknown"),
                "family_id": _metadata_value(meta, "family_id", "scop_family", "cath_family", default="unknown"),
                "superfamily_id": _metadata_value(meta, "superfamily_id", "scop_superfamily", "cath_superfamily", default="unknown"),
                "fold_id": _metadata_value(meta, "fold_id", "scop_fold", "cath_fold", default="unknown"),
                "domain_start": _metadata_value(meta, "domain_start", "residue_start", default=""),
                "domain_end": _metadata_value(meta, "domain_end", "residue_end", default=""),
                "truth_dssp": str(truth_path.exists()),
                "truth_dssp_path": str(truth_path) if truth_path.exists() else "",
                "duplicate_manifest_rows": duplicate_count,
            }
            for model, path in model_paths.items():
                record[f"{model}_dssp"] = str(path.exists())
                record[f"{model}_dssp_path"] = str(path) if path.exists() else ""
                record[f"{model}_prediction"] = model_info[model]["prediction"]
            records.append(record)
            done += 1
            if progress and (done == 1 or done % 100 == 0 or done == total):
                _progress("manifest", done=done, total=max(total, 1), started=started)
    result = pd.DataFrame(records)
    partial = output.with_suffix(output.suffix + ".partial")
    result.to_csv(partial, sep="\t", index=False)
    _atomic_replace(partial, output)
    return result


def apply_family_annotations(manifest: pd.DataFrame, annotation_path: Path) -> pd.DataFrame:
    """Merge versioned SCOPe/CATH domain annotations into a target manifest.

    The annotation table is deliberately narrow: ``target_id`` is required;
    ``workspace`` is optional for globally unique IDs.  All other supplied
    columns override the manifest, while missing values remain unchanged.
    """
    annotations = pd.read_csv(annotation_path, sep="\t", dtype=str).fillna("")
    if "target_id" not in annotations.columns:
        raise ValueError("family annotation TSV requires target_id")
    key = ["workspace", "target_id"] if "workspace" in annotations.columns and "workspace" in manifest.columns else ["target_id"]
    if annotations.duplicated(key).any():
        raise ValueError(f"family annotation TSV contains duplicate keys: {key}")
    allowed = {
        "family_id", "superfamily_id", "fold_id", "class_id", "scop_class",
        "cath_class", "domain_start", "domain_end", "domain_id",
        "annotation_source", "annotation_version", "domain_boundary_source",
    }
    value_columns = [column for column in annotations.columns if column in allowed]
    if not value_columns:
        raise ValueError("family annotation TSV has no recognized annotation columns")
    merged = manifest.copy()
    left = merged.reset_index(drop=False).rename(columns={"index": "_manifest_index"})
    right = annotations[key + value_columns].copy()
    right = right.rename(columns={column: f"_annotation_{column}" for column in value_columns})
    left = left.merge(right, on=key, how="left", validate="many_to_one")
    for column in value_columns:
        annotation_column = f"_annotation_{column}"
        if column not in left:
            left[column] = "unknown"
        value = left[annotation_column].astype(str)
        present = value.ne("") & value.ne("nan")
        left.loc[present, column] = value[present]
        left = left.drop(columns=[annotation_column])
    return left.sort_values("_manifest_index").drop(columns=["_manifest_index"]).reset_index(drop=True)


def _iter_target_records(workspace: Workspace, thresholds: Iterable[float | None]) -> Iterable[dict[str, Any]]:
    for target_id in _target_ids(workspace):
        truth = _target_table(workspace.truth_dir, target_id)
        if truth is None:
            continue
        for model, directory in workspace.model_dirs.items():
            prediction = _target_table(directory, target_id)
            if prediction is None:
                continue
            merged = _merge_prediction_tables(truth, prediction)
            for threshold in thresholds:
                for scheme in SCHEMES:
                    scheme_frame = merged.rename(columns={f"truth_{scheme}": "truth_label", f"pred_{scheme}": "pred_label"})
                    metrics = _target_metrics_from_merged(scheme_frame, scheme, threshold)
                    yield {
                        "workspace": workspace.name,
                        "target_id": target_id,
                        "model": model,
                        "scheme": scheme,
                        "threshold": _threshold_name(threshold),
                        **metrics,
                    }


def run_threshold_sweep(project_root: Path, output: Path, selected_workspaces: set[str] | None = None, resume: bool = True, progress: bool = True) -> pd.DataFrame:
    workspaces = discover_workspaces(project_root, selected_workspaces)
    tasks = [(workspace.name, target_id, model) for workspace in workspaces for target_id in _target_ids(workspace) for model in MODEL_NAMES]
    total = len(tasks)
    partial = output.with_suffix(output.suffix + ".partial")
    checkpoint_path = output.with_suffix(output.suffix + ".checkpoint.json")
    completed: set[str] = set()
    if resume and partial.exists() and checkpoint_path.exists():
        try:
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            completed = set(payload.get("completed_tasks", []))
        except (OSError, ValueError, TypeError):
            completed = set()
        # The append and checkpoint writes are intentionally separate. If a
        # process died between them, derive the durable task keys from the
        # partial TSV to avoid duplicating a completed batch on resume.
        try:
            durable = pd.read_csv(partial, sep="\t", usecols=["workspace", "target_id", "model"])
            completed.update(
                durable.drop_duplicates().astype(str).apply(lambda row: "\t".join(row.tolist()), axis=1).tolist()
            )
        except (OSError, ValueError, KeyError, pd.errors.EmptyDataError):
            pass
    elif not resume and partial.exists():
        partial.unlink()
    if resume and output.exists() and not partial.exists() and not checkpoint_path.exists():
        return pd.read_csv(output, sep="\t")
    partial.parent.mkdir(parents=True, exist_ok=True)
    header_needed = not partial.exists() or partial.stat().st_size == 0
    started = time.monotonic()
    done = len(completed)
    batch: list[dict[str, Any]] = []
    workspace_map = {workspace.name: workspace for workspace in workspaces}
    for workspace_name, target_id, model in tasks:
        task_key = f"{workspace_name}\t{target_id}\t{model}"
        if task_key in completed:
            continue
        workspace = workspace_map[workspace_name]
        truth = _target_table(workspace.truth_dir, target_id)
        prediction = _target_table(workspace.model_dirs[model], target_id) if truth is not None else None
        if truth is not None and prediction is not None:
            merged = _merge_prediction_tables(truth, prediction)
            for threshold in THRESHOLDS:
                for scheme in SCHEMES:
                    scheme_frame = merged.rename(columns={f"truth_{scheme}": "truth_label", f"pred_{scheme}": "pred_label"})
                    batch.append({"workspace": workspace_name, "target_id": target_id, "model": model, "scheme": scheme, "threshold": _threshold_name(threshold), **_target_metrics_from_merged(scheme_frame, scheme, threshold)})
        completed.add(task_key)
        done += 1
        if len(completed) % 25 == 0 or done == total:
            batch_frame = pd.DataFrame(batch)
            if not batch_frame.empty:
                batch_frame.to_csv(partial, sep="\t", index=False, mode="a", header=header_needed)
                header_needed = False
                batch.clear()
            checkpoint_path.write_text(json.dumps({"version": 1, "total_tasks": total, "completed_tasks": sorted(completed), "updated_at": time.time()}), encoding="utf-8")
            if progress:
                _progress("threshold sweep", done=done, total=max(total, 1), started=started)
    if batch:
        pd.DataFrame(batch).to_csv(partial, sep="\t", index=False, mode="a", header=header_needed)
    if partial.exists():
        _atomic_replace(partial, output)
    checkpoint_path.unlink(missing_ok=True)
    return pd.read_csv(output, sep="\t") if output.exists() else pd.DataFrame()


def _available_target_sets(project_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for workspace in discover_workspaces(project_root):
        ids = set(_target_ids(workspace))
        truth = {path.stem for path in workspace.truth_dir.glob("*.tsv")}
        sets = {"truth": ids & truth}
        for model, directory in workspace.model_dirs.items():
            sets[model] = sets["truth"] & {path.stem for path in directory.glob("*.tsv")}
        paired = set.intersection(*(set(values) for values in sets.values())) if sets else set()
        rows.append({"workspace": workspace.name, "truth_targets": len(sets["truth"]), **{f"{model}_targets": len(sets[model]) for model in MODEL_NAMES}, "paired_targets": len(paired)})
    return pd.DataFrame(rows)


def build_analysis_sets(manifest: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Materialize fixed membership tables used by all downstream rounds."""
    rows: list[dict[str, Any]] = []
    membership: list[dict[str, Any]] = []
    for workspace, group in manifest.groupby("workspace", dropna=False):
        group = group.drop_duplicates("target_id")
        truth = group["truth_dssp"].astype(str).str.lower().eq("true")
        af2 = group["af2_dssp"].astype(str).str.lower().eq("true")
        msa = group["msa_dssp"].astype(str).str.lower().eq("true")
        esmfold = group["esmfold_dssp"].astype(str).str.lower().eq("true")
        definitions = {
            "main_all": np.ones(len(group), dtype=bool),
            "truth_overlap": truth & af2,
            "paired_3model": truth & af2 & msa & esmfold,
            "ceiling_homologs": truth & group["family_id"].fillna("unknown").astype(str).ne("unknown"),
        }
        for set_name, mask in definitions.items():
            selected = group.loc[mask]
            rows.append({"set_name": set_name, "workspace": workspace, "n_targets": int(len(selected)), "status": ("ready" if len(selected) else "pending_external_annotations") if set_name == "ceiling_homologs" else "ready"})
            for _, record in selected.iterrows():
                membership.append({"set_name": set_name, "workspace": workspace, "target_id": record["target_id"], "family_id": record.get("family_id", "unknown"), "superfamily_id": record.get("superfamily_id", "unknown"), "domain_start": record.get("domain_start", ""), "domain_end": record.get("domain_end", ""), "truth_dssp": record["truth_dssp"], "af2_dssp": record["af2_dssp"], "msa_dssp": record["msa_dssp"], "esmfold_dssp": record["esmfold_dssp"]})
    sets = pd.DataFrame(rows)
    members = pd.DataFrame(membership)
    output_dir.mkdir(parents=True, exist_ok=True)
    sets.to_csv(output_dir / "analysis_sets.tsv", sep="\t", index=False)
    members.to_csv(output_dir / "analysis_set_membership.tsv", sep="\t", index=False)
    return sets, members


def _aggregate_metric(rows: pd.DataFrame, metric: str, weights: str = "valid_residues") -> float:
    if rows.empty:
        return float("nan")
    values = pd.to_numeric(rows[metric], errors="coerce").to_numpy(dtype=float)
    if weights in rows:
        weights_array = pd.to_numeric(rows[weights], errors="coerce").fillna(0).to_numpy(dtype=float)
    else:
        weights_array = np.ones(len(rows), dtype=float)
    valid = np.isfinite(values) & (weights_array > 0)
    if not valid.any():
        return float("nan")
    return float(np.average(values[valid], weights=weights_array[valid]))


def _bootstrap(rows: pd.DataFrame, metric: str, repetitions: int, seed: int) -> tuple[float, float, float]:
    valid = rows[pd.to_numeric(rows[metric], errors="coerce").notna()].reset_index(drop=True)
    if valid.empty:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(repetitions):
        sample = valid.iloc[rng.integers(0, len(valid), size=len(valid))]
        values.append(_aggregate_metric(sample, metric))
    return (_aggregate_metric(valid, metric), float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975)))


def run_summary_statistics(sweep: pd.DataFrame, manifest: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Write residue-weighted, target-macro, median and family-macro estimates."""
    manifest = manifest.copy()
    if "family_id" not in manifest:
        manifest["family_id"] = "unknown"
    data = sweep.merge(manifest[["workspace", "target_id", "family_id"]], on=["workspace", "target_id"], how="left")
    records: list[dict[str, Any]] = []
    for keys, group in data.groupby(["workspace", "model", "scheme", "threshold"], dropna=False):
        workspace, model, scheme, threshold = keys
        for metric in ("coverage", "exact", "sov", "mcc"):
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            family_values = group.assign(_metric=pd.to_numeric(group[metric], errors="coerce")).dropna(subset=["_metric"])
            family_values = family_values[family_values["family_id"].fillna("unknown").astype(str).ne("unknown")]
            family_macro = float(family_values.groupby("family_id", dropna=False)["_metric"].mean().mean()) if not family_values.empty else np.nan
            records.append({"workspace": workspace, "model": model, "scheme": scheme, "threshold": threshold, "metric": metric, "summary_stat": "residue_weighted", "estimate": _aggregate_metric(group, metric), "n_targets": int(group["target_id"].nunique()), "n_families": int(family_values["family_id"].nunique()), "family_macro_status": "available" if not family_values.empty else "pending_family_annotations"})
            records.append({"workspace": workspace, "model": model, "scheme": scheme, "threshold": threshold, "metric": metric, "summary_stat": "target_macro", "estimate": float(values.mean()) if not values.empty else np.nan, "n_targets": int(values.size), "n_families": int(family_values["family_id"].nunique()), "family_macro_status": "available" if not family_values.empty else "pending_family_annotations"})
            records.append({"workspace": workspace, "model": model, "scheme": scheme, "threshold": threshold, "metric": metric, "summary_stat": "target_median", "estimate": float(values.median()) if not values.empty else np.nan, "n_targets": int(values.size), "n_families": int(family_values["family_id"].nunique()), "family_macro_status": "available" if not family_values.empty else "pending_family_annotations"})
            records.append({"workspace": workspace, "model": model, "scheme": scheme, "threshold": threshold, "metric": metric, "summary_stat": "family_macro", "estimate": family_macro, "n_targets": int(values.size), "n_families": int(family_values["family_id"].nunique()), "family_macro_status": "available" if not family_values.empty else "pending_family_annotations"})
    result = pd.DataFrame(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, sep="\t", index=False)
    return result


def write_run_metadata(output_dir: Path, *, seed: int, bootstrap_repetitions: int, selected_workspaces: set[str] | None, reference_cutoff: str) -> Path:
    path = output_dir / "round1_run_metadata.json"
    payload = {"version": 2, "created_at_utc": pd.Timestamp.utcnow().isoformat(), "seed": seed, "bootstrap_repetitions": bootstrap_repetitions, "selected_workspaces": sorted(selected_workspaces) if selected_workspaces else "all_discovered", "schemes": list(SCHEMES), "thresholds": [_threshold_name(value) for value in THRESHOLDS], "paired_threshold": "plddt_50", "bootstrap_unit": "target", "reference_cutoff": reference_cutoff, "python": platform.python_version(), "pandas": pd.__version__}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def run_paired_and_bootstrap(project_root: Path, sweep: pd.DataFrame, paired_output: Path, ci_output: Path, repetitions: int = 1000, seed: int = 20260824, selected_workspaces: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for workspace in discover_workspaces(project_root, selected_workspaces):
        truth_ids = set(_target_ids(workspace)) & {path.stem for path in workspace.truth_dir.glob("*.tsv")}
        paired_ids = set.intersection(*(truth_ids, *[{path.stem for path in directory.glob("*.tsv")} for directory in workspace.model_dirs.values()])) if truth_ids else set()
        subset = sweep[(sweep["workspace"] == workspace.name) & (sweep["threshold"] == "plddt_50")]
        for target_id in sorted(paired_ids):
            target = subset[subset["target_id"] == target_id]
            for scheme in SCHEMES:
                scheme_rows = target[target["scheme"] == scheme].set_index("model")
                if not all(model in scheme_rows.index for model in MODEL_NAMES):
                    continue
                for metric in ("exact", "sov", "mcc", "coverage"):
                    values = {model: _finite(scheme_rows.loc[model, metric]) for model in MODEL_NAMES}
                    if any(value is None for value in values.values()):
                        continue
                    rows.append({"workspace": workspace.name, "target_id": target_id, "scheme": scheme, "threshold": "plddt_50", "metric": metric, **values, "msa_minus_af2": values["msa"] - values["af2"], "esmfold_minus_af2": values["esmfold"] - values["af2"], "msa_minus_esmfold": values["msa"] - values["esmfold"]})
    paired = pd.DataFrame(rows)
    paired_output.parent.mkdir(parents=True, exist_ok=True)
    paired.to_csv(paired_output, sep="\t", index=False)
    ci_rows: list[dict[str, Any]] = []
    for (workspace, scheme, metric), group in paired.groupby(["workspace", "scheme", "metric"], dropna=False):
        for model in MODEL_NAMES:
            mean, low, high = _bootstrap(group.rename(columns={model: "value"}), "value", repetitions, seed)
            ci_rows.append({"workspace": workspace, "scheme": scheme, "metric": metric, "model": model, "threshold": "plddt_50", "estimate": mean, "ci_low": low, "ci_high": high, "n_targets": int(group["target_id"].nunique())})
        for delta_name in ("msa_minus_af2", "esmfold_minus_af2", "msa_minus_esmfold"):
            mean, low, high = _bootstrap(group.rename(columns={delta_name: "value"}), "value", repetitions, seed)
            ci_rows.append({"workspace": workspace, "scheme": scheme, "metric": delta_name, "model": "delta", "threshold": "plddt_50", "estimate": mean, "ci_low": low, "ci_high": high, "n_targets": int(group["target_id"].nunique())})
    ci = pd.DataFrame(ci_rows)
    ci_output.parent.mkdir(parents=True, exist_ok=True)
    ci.to_csv(ci_output, sep="\t", index=False)
    return paired, ci


def run_stratification(project_root: Path, sweep: pd.DataFrame, output: Path, selected_workspaces: set[str] | None = None) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for workspace in discover_workspaces(project_root, selected_workspaces):
        metadata = _read_table(workspace.target_manifest)
        if metadata is None or "target_id" not in metadata:
            continue
        wanted = ("target_id", "sequence_length", "release_date", "experimental_method", "resolution", "scop_class", "cath_class")
        metadata = metadata[[column for column in wanted if column in metadata]].copy()
        for column in ("scop_class", "cath_class"):
            if column not in metadata:
                metadata[column] = "unknown"
            metadata[column] = metadata[column].fillna("unknown").replace("", "unknown")
        metadata["sequence_length"] = pd.to_numeric(metadata.get("sequence_length"), errors="coerce")
        metadata["length_bin"] = pd.cut(metadata["sequence_length"], bins=[0, 100, 150, 300, 500, np.inf], labels=["<100", "100-149", "150-299", "300-499", ">=500"], right=False)
        subset = sweep[(sweep["workspace"] == workspace.name) & (sweep["threshold"] == "plddt_50")].merge(metadata, on="target_id", how="left")
        for (model, scheme, length_bin), group in subset.groupby(["model", "scheme", "length_bin"], dropna=False, observed=False):
            records.append({"workspace": workspace.name, "stratum": "length", "stratum_value": str(length_bin), "model": model, "scheme": scheme, "threshold": "plddt_50", "n_targets": int(group["target_id"].nunique()), "valid_residues": int(pd.to_numeric(group["valid_residues"], errors="coerce").sum()), "coverage": _aggregate_metric(group, "coverage"), "exact": _aggregate_metric(group, "exact"), "sov": _aggregate_metric(group, "sov"), "mcc": _aggregate_metric(group, "mcc")})
        for column in ("experimental_method", "release_date"):
            if column not in subset:
                continue
            for (model, scheme, value), group in subset.groupby(["model", "scheme", column], dropna=False):
                records.append({"workspace": workspace.name, "stratum": column, "stratum_value": str(value), "model": model, "scheme": scheme, "threshold": "plddt_50", "n_targets": int(group["target_id"].nunique()), "valid_residues": int(pd.to_numeric(group["valid_residues"], errors="coerce").sum()), "coverage": _aggregate_metric(group, "coverage"), "exact": _aggregate_metric(group, "exact"), "sov": _aggregate_metric(group, "sov"), "mcc": _aggregate_metric(group, "mcc")})
        for column in ("scop_class", "cath_class"):
            for (model, scheme, value), group in subset.groupby(["model", "scheme", column], dropna=False):
                records.append({"workspace": workspace.name, "stratum": column, "stratum_value": str(value), "model": model, "scheme": scheme, "threshold": "plddt_50", "n_targets": int(group["target_id"].nunique()), "valid_residues": int(pd.to_numeric(group["valid_residues"], errors="coerce").sum()), "coverage": _aggregate_metric(group, "coverage"), "exact": _aggregate_metric(group, "exact"), "sov": _aggregate_metric(group, "sov"), "mcc": _aggregate_metric(group, "mcc")})
    result = pd.DataFrame(records)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, sep="\t", index=False)
    return result


def run_leakage_audit(project_root: Path, manifest: pd.DataFrame, output: Path, reference_cutoff: str = "2022-12-31") -> pd.DataFrame:
    result = manifest.copy()
    result["release_date"] = pd.to_datetime(result["release_date"], errors="coerce")
    cutoff = pd.Timestamp(reference_cutoff)
    result["test_after_reference_cutoff"] = result["release_date"].gt(cutoff)
    result["reference_data_audit"] = "not_available_in_local_manifest"
    result["template_audit"] = "not_available_in_local_manifest"
    result["leakage_status"] = np.where(result["test_after_reference_cutoff"], "time_split_candidate", "pre_cutoff")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, sep="\t", index=False)
    summary = result.groupby(["workspace", "leakage_status"], dropna=False).size().rename("targets").reset_index()
    summary.to_csv(output.with_name("leakage_audit_summary.tsv"), sep="\t", index=False)
    return result


def write_round1_summary(root: Path, outputs: dict[str, Path]) -> Path:
    summary = root / "round1_summary.md"
    lines = ["# Round-1 Analysis Summary", "", "This report was generated from existing per-residue DSSP TSV outputs.", "", "## Outputs", ""]
    for name, path in outputs.items():
        lines.append(f"- `{name}`: `{path}`")
    family_status = "unknown (provide --family-annotations to enable family-macro and homolog membership)"
    manifest_path = outputs.get("manifest")
    if manifest_path and Path(manifest_path).exists():
        try:
            manifest = pd.read_csv(manifest_path, sep="\t", usecols=["family_id"], dtype=str)
            if manifest["family_id"].fillna("unknown").ne("unknown").any():
                family_status = "available from supplied annotation table"
        except (OSError, ValueError, pd.errors.EmptyDataError):
            pass
    lines += ["", "## Scope", "", "- Models: AF2, MSA-ColabFold, ESMFold", "- Schemes: Q3, Q5, Q8", "- Thresholds: unmasked, pLDDT 30/50/70/90", "- Paired comparison threshold: pLDDT 50", "- Summary statistics: residue-weighted, target-macro, target-median and family-macro", "- Bootstrap unit: target", f"- SCOP/CATH family annotations: {family_status}", "- Leakage/reference database audit: requires database provenance metadata"]
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_round1(project_root: Path, output_dir: Path, bootstrap_repetitions: int = 1000, seed: int = 20260824, reference_cutoff: str = "2022-12-31", selected_workspaces: set[str] | None = None, resume: bool = True, progress: bool = True, family_annotations: Path | None = None) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if family_annotations is not None and not family_annotations.is_file():
        raise FileNotFoundError(
            f"Family annotation TSV does not exist: {family_annotations}. "
            "Replace the example path with an actual SCOPe/CATH annotation file."
        )
    manifest_path = output_dir / "unified_target_manifest.tsv"
    sweep_path = output_dir / "plddt_threshold_sweep.tsv"
    paired_path = output_dir / "paired_model_comparison.tsv"
    ci_path = output_dir / "bootstrap_confidence_intervals.tsv"
    stats_path = output_dir / "summary_statistics.tsv"
    sets_path = output_dir / "analysis_sets.tsv"
    membership_path = output_dir / "analysis_set_membership.tsv"
    metadata_path = output_dir / "round1_run_metadata.json"
    strat_path = output_dir / "class_length_stratification.tsv"
    leakage_path = output_dir / "leakage_audit.tsv"
    if progress:
        print("[round1] stage=manifest start", flush=True)
    required_manifest_columns = {"sequence", "dataset_source", "pdb_id", "chain_id", "pdb_missing_fraction", "af2_mean_plddt", "msa_depth", "neff", "family_id"}
    # Family annotations are merged after loading the cached manifest, so adding
    # annotations does not require rebuilding the expensive source manifest.
    if resume and selected_workspaces is None and manifest_path.exists():
        try:
            cached_columns = set(pd.read_csv(manifest_path, sep="\t", nrows=0).columns)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            cached_columns = set()
        manifest = pd.read_csv(manifest_path, sep="\t") if required_manifest_columns.issubset(cached_columns) else build_manifest(project_root, manifest_path, selected_workspaces, progress=progress)
    else:
        manifest = build_manifest(project_root, manifest_path, selected_workspaces, progress=progress)
    if family_annotations is not None:
        manifest = apply_family_annotations(manifest, family_annotations)
        manifest.to_csv(manifest_path, sep="\t", index=False)
    if progress:
        print("[round1] stage=manifest complete", flush=True)
    sweep = run_threshold_sweep(project_root, sweep_path, selected_workspaces, resume=resume, progress=progress)
    if progress:
        print("[round1] stage=threshold_sweep complete", flush=True)
        print("[round1] stage=paired_bootstrap start", flush=True)
    run_paired_and_bootstrap(project_root, sweep, paired_path, ci_path, bootstrap_repetitions, seed, selected_workspaces)
    run_summary_statistics(sweep, manifest, stats_path)
    sets, members = build_analysis_sets(manifest, output_dir)
    if progress:
        print("[round1] stage=paired_bootstrap complete", flush=True)
        print("[round1] stage=stratification start", flush=True)
    run_stratification(project_root, sweep, strat_path, selected_workspaces)
    if progress:
        print("[round1] stage=stratification complete", flush=True)
        print("[round1] stage=leakage_audit start", flush=True)
    run_leakage_audit(project_root, manifest, leakage_path, reference_cutoff)
    if progress:
        print("[round1] stage=leakage_audit complete", flush=True)
    metadata_path = write_run_metadata(output_dir, seed=seed, bootstrap_repetitions=bootstrap_repetitions, selected_workspaces=selected_workspaces, reference_cutoff=reference_cutoff)
    if family_annotations is not None:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["family_annotations"] = str(family_annotations.resolve())
        metadata["family_annotation_rows"] = int(pd.read_csv(family_annotations, sep="\t", dtype=str).shape[0])
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    summary_path = write_round1_summary(output_dir, {"manifest": manifest_path, "threshold_sweep": sweep_path, "paired": paired_path, "bootstrap": ci_path, "summary_statistics": stats_path, "analysis_sets": sets_path, "analysis_set_membership": membership_path, "stratification": strat_path, "leakage_audit": leakage_path, "run_metadata": metadata_path})
    # Keep the original public return keys stable; newly generated artifacts are
    # listed in round1_summary.md and remain addressable by their conventional names.
    return {"manifest": str(manifest_path), "threshold_sweep": str(sweep_path), "paired": str(paired_path), "bootstrap": str(ci_path), "stratification": str(strat_path), "leakage_audit": str(leakage_path), "summary": str(summary_path)}
