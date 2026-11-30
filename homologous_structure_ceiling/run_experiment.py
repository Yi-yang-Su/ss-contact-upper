#!/usr/bin/env python3
"""Homologous-structure secondary-structure/contact ceiling experiment.

The implementation is intentionally independent of the main benchmark runner.
It consumes an annotation TSV plus domain structures/DSSP tables, constructs
family-level homolog pairs, evaluates sequence and structure-informed residue
correspondences, and writes family-bootstrap summaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

try:
    from Bio.PDB import PDBParser, PDBIO, Select
    from Bio.PDB.Polypeptide import is_aa, protein_letters_3to1
except Exception as exc:  # pragma: no cover - reported at runtime
    raise RuntimeError("Biopython is required for structure parsing") from exc


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "src"))
from ss_upper_limit.secondary_metrics import information_index_from_confusion, qseg_score
from ss_upper_limit.sov import compute_sov99
from ss_upper_limit.constants import Q3_STATES, Q5_STATES, Q8_STATES, Q8_TO_Q3 as _CANONICAL_Q8_TO_Q3, Q8_TO_Q5 as _CANONICAL_Q8_TO_Q5
Q8_TO_Q3 = {**_CANONICAL_Q8_TO_Q3, " ": "C", "-": "C"}
Q8_TO_Q5 = {**_CANONICAL_Q8_TO_Q5, " ": "C", "-": "C"}
IDENTITY_BINS = (0, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100.0001)
SCHEMES = ("q3", "q5", "q8")


def _clean(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return default if text.lower() in {"", "nan", "none", "na", ".", "?"} else text


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _temporal_group(release_date: str, cutoff: str) -> str:
    """Classify a release date without treating missing dates as post-cutoff."""
    value = _clean(release_date)
    if not value:
        return "unknown"
    return "pre_cutoff" if value <= cutoff else "post_cutoff"


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        cfg = tomllib.load(handle)
    cfg["config_path"] = str(path.resolve())
    root = _resolve(path.parent, cfg.get("project_root", "."))
    cfg["project_root"] = str(root)
    for key in ("annotation_tsv", "target_manifest", "dssp_dir", "structure_dir", "output_dir", "release_date_tsv"):
        if key in cfg and _clean(cfg[key]):
            cfg[key] = str(_resolve(root, cfg[key]))
    return cfg


@dataclass(frozen=True)
class Domain:
    domain_id: str
    target_id: str
    family_id: str
    superfamily_id: str
    class_id: str
    dataset: str
    sequence: str
    release_date: str
    dssp_path: Path
    structure_path: Path
    labels: dict[str, tuple[str | None, ...]]


@dataclass
class StructureData:
    sequence: str
    ca: np.ndarray
    contact_atom: np.ndarray
    source_indices: np.ndarray | None = None


def _read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _read_labels(path: Path, length: int) -> dict[str, tuple[str | None, ...]]:
    rows = _read_tsv(path)
    arrays: dict[str, list[str | None]] = {scheme: [None] * length for scheme in SCHEMES}
    for row in rows:
        # A DSSP row can be present for a residue that was not actually
        # modelled (for example, a missing/disordered segment represented in
        # the project tables).  Do not turn such a row into a false structural
        # label; leave it as None so the pair-level valid-residue mask excludes
        # it from both the SS and contact-aligned summaries.
        if _clean(row.get("modeled"), "true").lower() in {"false", "0", "no", "n"}:
            continue
        try:
            index = int(row.get("seq_index", "0")) - 1
        except ValueError:
            continue
        if index < 0 or index >= length:
            continue
        raw = _clean(row.get("raw_dssp")) or _clean(row.get("q8"), "C")
        raw = raw if raw in Q8_TO_Q3 else "C"
        q8 = raw if raw in {"H", "G", "I", "E", "B", "T", "S", "C"} else "C"
        arrays["q8"][index] = q8
        arrays["q3"][index] = Q8_TO_Q3.get(q8, "C")
        arrays["q5"][index] = Q8_TO_Q5.get(q8, "C")
    return {key: tuple(value) for key, value in arrays.items()}


def _load_domains(cfg: dict[str, Any], max_domains: int | None = None) -> tuple[dict[str, Domain], dict[str, Any]]:
    root = Path(cfg["project_root"])
    annotations = _read_tsv(Path(cfg["annotation_tsv"]))
    targets = {row.get("target_id", ""): row for row in _read_tsv(Path(cfg["target_manifest"]))}
    release_dates: dict[str, str] = {}
    release_date_path = _clean(cfg.get("release_date_tsv"))
    if release_date_path and Path(release_date_path).exists():
        for row in _read_tsv(Path(release_date_path)):
            release_date = _clean(row.get("release_date"))
            if not release_date:
                continue
            for key in (row.get("target_id"), row.get("domain_id"), row.get("pdb_id"), row.get("entry_id")):
                token = _clean(key)
                if token:
                    release_dates[token] = release_date
    dssp_dir = Path(cfg["dssp_dir"])
    structure_dir = Path(cfg["structure_dir"])
    requested_limit = int(cfg.get("max_domains", 0)) if max_domains is None else int(max_domains)
    # Select the pilot rows before opening any DSSP files.  Selection is
    # round-robin within families, so a small pilot still contains homolog
    # pairs instead of one member from many unrelated families.
    annotation_by_family: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in annotations:
        family_id = _clean(row.get(cfg.get("family_column", "family_id")))
        target_id = _clean(row.get("target_id"))
        if family_id and target_id and target_id in targets:
            annotation_by_family[family_id].append(row)
    eligible_families = {family: sorted(rows, key=lambda item: _clean(item.get("domain_id"), _clean(item.get("target_id")))) for family, rows in annotation_by_family.items() if len(rows) >= int(cfg.get("min_family_size", 2))}
    selected_annotations: list[dict[str, str]] = []
    if requested_limit <= 0:
        selected_annotations = [row for family in sorted(eligible_families) for row in eligible_families[family]]
    else:
        # Take two members per family first.  A naive one-row round-robin
        # would leave every family with size one and produce no homolog pairs.
        families = list(sorted(eligible_families))
        for family in families:
            if len(selected_annotations) + 2 > requested_limit:
                break
            selected_annotations.extend(eligible_families[family][:2])
        if len(selected_annotations) < requested_limit:
            for family in families:
                extra = eligible_families[family][2:]
                room = requested_limit - len(selected_annotations)
                if room <= 0:
                    break
                selected_annotations.extend(extra[:room])
    domains: list[Domain] = []
    skipped: defaultdict[str, int] = defaultdict(int)
    for row in selected_annotations:
        target_id = _clean(row.get("target_id"))
        domain_id = _clean(row.get("domain_id"), target_id)
        family_id = _clean(row.get(cfg.get("family_column", "family_id")))
        target = targets.get(target_id, {})
        sequence = "".join(_clean(target.get("sequence")).split()).upper()
        if not target_id or not domain_id or not family_id or not sequence:
            skipped["missing_target_or_sequence"] += 1
            continue
        dssp_path = Path(_clean(row.get("dssp_path"))) if _clean(row.get("dssp_path")) else dssp_dir / f"{domain_id}.tsv"
        if not dssp_path.is_absolute():
            dssp_path = _resolve(root, dssp_path)
        structure_path = Path(_clean(row.get("structure_path"))) if _clean(row.get("structure_path")) else structure_dir / f"{domain_id}.pdb"
        if not structure_path.is_absolute():
            structure_path = _resolve(root, structure_path)
        if not dssp_path.exists():
            skipped["missing_dssp"] += 1
            continue
        if not structure_path.exists():
            skipped["missing_structure"] += 1
            continue
        try:
            labels = _read_labels(dssp_path, len(sequence))
        except Exception:
            skipped["bad_dssp"] += 1
            continue
        release_date = _clean(target.get("release_date"))
        if not release_date:
            for key in (domain_id, target_id, domain_id[:4].upper(), target_id[:4].upper()):
                release_date = release_dates.get(key, "")
                if release_date:
                    break
        domains.append(Domain(domain_id, target_id, family_id, _clean(row.get("superfamily_id"), "unknown"), _clean(row.get("class_id"), "unknown"), _clean(row.get("dataset"), cfg.get("dataset_name", "unknown")), sequence, release_date, dssp_path, structure_path, labels))

    grouped: defaultdict[str, list[Domain]] = defaultdict(list)
    for domain in domains:
        grouped[domain.family_id].append(domain)
    grouped = defaultdict(list, {family: members for family, members in grouped.items() if len(members) >= int(cfg.get("min_family_size", 2))})
    all_domains = [member for family in sorted(grouped) for member in sorted(grouped[family], key=lambda item: item.domain_id)]
    limit = requested_limit
    result = {domain.domain_id: domain for domain in all_domains}
    cutoff = str(cfg.get("temporal_cutoff", "2022-12-31"))
    metadata = {"annotation_rows": len(annotations), "target_manifest_rows": len(targets), "usable_domains": len(result), "usable_families": len({domain.family_id for domain in result.values()}), "skipped": dict(skipped), "max_domains": limit, "release_date_tsv": release_date_path or "", "temporal_groups": pd.Series([_temporal_group(domain.release_date, cutoff) for domain in result.values()]).value_counts().to_dict()}
    return result, metadata


def _aa3_to_1(name: str) -> str:
    token = name.upper()
    if token in protein_letters_3to1:
        return protein_letters_3to1[token]
    return "X"


def _load_structure(path: Path) -> StructureData:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(path.stem, str(path))
    model = next(structure.get_models())
    chain = next(model.get_chains())
    residues = [residue for residue in chain if is_aa(residue, standard=False)]
    sequence: list[str] = []
    ca: list[list[float]] = []
    contact: list[list[float]] = []
    nan = [float("nan")] * 3
    for residue in residues:
        sequence.append(_aa3_to_1(residue.get_resname()))
        ca.append(list(residue["CA"].coord) if "CA" in residue else nan)
        atom_name = "CA" if residue.get_resname().upper() == "GLY" else "CB"
        contact.append(list(residue[atom_name].coord) if atom_name in residue else (list(residue["CA"].coord) if "CA" in residue else nan))
    return StructureData("".join(sequence), np.asarray(ca, dtype=float), np.asarray(contact, dtype=float), np.arange(len(sequence), dtype=int))


def _align(a: str, b: str, local: bool = False) -> tuple[str, str]:
    match, mismatch, gap = 2.0, -1.0, -2.0
    n, m = len(a), len(b)
    score = np.zeros((n + 1, m + 1), dtype=float)
    trace = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1 diag, 2 up, 3 left, 0 stop
    if not local:
        score[1:, 0] = np.arange(1, n + 1) * gap
        score[0, 1:] = np.arange(1, m + 1) * gap
        trace[1:, 0] = 2
        trace[0, 1:] = 3
    best = (0.0, n, m) if not local else (0.0, 0, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [(score[i - 1, j - 1] + (match if a[i - 1] == b[j - 1] else mismatch), 1), (score[i - 1, j] + gap, 2), (score[i, j - 1] + gap, 3)]
            if local:
                choices.append((0.0, 0))
            value, step = max(choices, key=lambda item: item[0])
            score[i, j], trace[i, j] = value, step
            if local and value > best[0]:
                best = (value, i, j)
    i, j = (best[1], best[2]) if local else (n, m)
    out_a: list[str] = []
    out_b: list[str] = []
    while i or j:
        step = int(trace[i, j])
        if local and (step == 0 or score[i, j] <= 0):
            break
        if step == 1:
            out_a.append(a[i - 1]); out_b.append(b[j - 1]); i -= 1; j -= 1
        elif step == 2:
            out_a.append(a[i - 1]); out_b.append("-"); i -= 1
        elif step == 3:
            out_a.append("-"); out_b.append(b[j - 1]); j -= 1
        else:
            break
    return "".join(reversed(out_a)), "".join(reversed(out_b))


def _alignment_pairs(aligned_a: str, aligned_b: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    ia = ib = 0
    for aa, bb in zip(aligned_a, aligned_b):
        if aa != "-" and bb != "-":
            pairs.append((ia, ib))
        if aa != "-":
            ia += 1
        if bb != "-":
            ib += 1
    return pairs


def _identity(a: str, b: str) -> float:
    return 100.0 * sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan")


def _map_structure_to_sequence(sequence: str, structure: StructureData) -> StructureData:
    aligned_seq, aligned_struct = _align(sequence, structure.sequence)
    pairs = _alignment_pairs(aligned_seq, aligned_struct)
    ca = np.full((len(sequence), 3), np.nan, dtype=float)
    contact = np.full((len(sequence), 3), np.nan, dtype=float)
    source_indices = np.full(len(sequence), -1, dtype=int)
    for i, j in pairs:
        if j < len(structure.ca):
            ca[i] = structure.ca[j]
            contact[i] = structure.contact_atom[j]
            source_indices[i] = j
    return StructureData(sequence, ca, contact, source_indices)


def _valid_coord(coord: np.ndarray) -> bool:
    return bool(np.isfinite(coord).all())


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(source) < 3:
        return np.eye(3), np.zeros(3)
    src_centroid = source.mean(axis=0)
    tgt_centroid = target.mean(axis=0)
    src = source - src_centroid
    tgt = target - tgt_centroid
    covariance = src.T @ tgt
    u, _, vt = np.linalg.svd(covariance)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    translation = tgt_centroid - src_centroid @ rotation
    return rotation, translation


def _transform(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return points @ rotation + translation


def _structure_refined_pairs(left: StructureData, right: StructureData, iterations: int = 3) -> list[tuple[int, int]]:
    aligned_left, aligned_right = _align(left.sequence, right.sequence)
    seed = _alignment_pairs(aligned_left, aligned_right)
    usable = [(i, j) for i, j in seed if _valid_coord(left.ca[i]) and _valid_coord(right.ca[j])]
    rotation, translation = _kabsch(right.ca[[j for _, j in usable]], left.ca[[i for i, _ in usable]]) if len(usable) >= 3 else (np.eye(3), np.zeros(3))
    pairs = seed
    for _ in range(max(1, iterations)):
        transformed = _transform(right.ca, rotation, translation)
        n, m = len(left.sequence), len(right.sequence)
        score = np.full((n + 1, m + 1), -1e9, dtype=float)
        trace = np.zeros((n + 1, m + 1), dtype=np.int8)
        score[0, :] = np.arange(m + 1) * -2.5
        score[:, 0] = np.arange(n + 1) * -2.5
        trace[0, 1:] = 3; trace[1:, 0] = 2
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if _valid_coord(left.ca[i - 1]) and _valid_coord(transformed[j - 1]):
                    distance = float(np.linalg.norm(left.ca[i - 1] - transformed[j - 1]))
                    geom = 4.0 - min(distance, 12.0) / 3.0
                else:
                    geom = 0.5
                aa = 1.0 if left.sequence[i - 1] == right.sequence[j - 1] else -0.5
                options = [(score[i - 1, j - 1] + geom + aa, 1), (score[i - 1, j] - 2.5, 2), (score[i, j - 1] - 2.5, 3)]
                score[i, j], trace[i, j] = max(options, key=lambda item: item[0])
        i, j = n, m
        new_pairs: list[tuple[int, int]] = []
        while i or j:
            step = int(trace[i, j])
            if step == 1:
                new_pairs.append((i - 1, j - 1)); i -= 1; j -= 1
            elif step == 2:
                i -= 1
            elif step == 3:
                j -= 1
            else:
                break
        pairs = list(reversed(new_pairs))
        usable = [(i, j) for i, j in pairs if _valid_coord(left.ca[i]) and _valid_coord(right.ca[j])]
        if len(usable) >= 3:
            rotation, translation = _kabsch(right.ca[[j for _, j in usable]], left.ca[[i for i, _ in usable]])
    return pairs


def _normalized_structure_path(domain: Domain, cfg: dict[str, Any]) -> Path:
    # Biopython collapses duplicate atom records that occur in some exported
    # CATH PDBs, whereas USalign counts each duplicate CA as a new residue.
    # Write the parser-normalized first model/chain once per domain before
    # external alignment so residue indices match _load_structure.
    directory = Path(cfg["output_dir"]) / "normalized_structures"
    directory.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(char if char.isalnum() or char in "._-" else "_" for char in domain.domain_id)
    target = directory / (safe_id + ".pdb")
    if target.exists():
        return target
    parsed = PDBParser(QUIET=True).get_structure(safe_id, str(domain.structure_path))
    first_model = next(parsed.get_models())
    first_chain = next(first_model.get_chains())
    model_id, chain_id = first_model.id, first_chain.id
    class FirstModelFirstChain(Select):
        def accept_model(self, model):
            return int(model.id == model_id)
        def accept_chain(self, chain):
            return int(chain.id == chain_id)
    temporary = directory / (safe_id + "." + str(os.getpid()) + ".tmp.pdb")
    writer = PDBIO()
    writer.set_structure(parsed)
    writer.save(str(temporary), select=FirstModelFirstChain())
    os.replace(temporary, target)
    return target


def _external_pairs(left: Domain, right: Domain, cfg: dict[str, Any], left_structure: StructureData | None = None, right_structure: StructureData | None = None) -> list[tuple[int, int]]:
    command = list(cfg.get("structure_alignment_command") or [])
    if not command:
        raise RuntimeError("structure_alignment_command is empty")
    left_path = _normalized_structure_path(left, cfg)
    right_path = _normalized_structure_path(right, cfg)
    rendered = [str(token).format(query_structure=left_path, reference_structure=right_path) for token in command]
    completed = subprocess.run(rendered, check=True, capture_output=True, text=True)
    text = completed.stdout
    records: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if current:
                records.append("".join(current)); current = []
        elif line.strip() and set(line.strip()) <= set("-ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"):
            current.append(line.strip())
    if current:
        records.append("".join(current))
    # US-align/TM-align default text output often has a three-line block
    # (sequence, symbols, sequence) instead of FASTA.  Recover that block
    # after the explanatory marker when -outfmt 1 was not requested.
    if len(records) < 2:
        lines = [line.rstrip("\r\n") for line in text.splitlines() if line.strip()]
        for index in range(1, len(lines) - 1):
            symbol = lines[index]
            if len(symbol.strip()) < 10 or not set(symbol) <= set(":.+- "):
                continue
            first, second = lines[index - 1].strip(), lines[index + 1].strip()
            alphabet = set("-ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
            if len(first) == len(symbol) == len(second) and set(first) <= alphabet and set(second) <= alphabet:
                records = [first, second]
                break
    if len(records) < 2:
        raise RuntimeError("could not parse two aligned sequences from structure-alignment output")
    raw_pairs = _alignment_pairs(records[0], records[1])
    if left_structure is None or right_structure is None or left_structure.source_indices is None or right_structure.source_indices is None:
        raise RuntimeError("external structural alignment needs domain-to-PDB residue maps")
    left_index = {int(raw): idx for idx, raw in enumerate(left_structure.source_indices) if raw >= 0}
    right_index = {int(raw): idx for idx, raw in enumerate(right_structure.source_indices) if raw >= 0}
    return [(left_index[i], right_index[j]) for i, j in raw_pairs if i in left_index and j in right_index]


def _sov(truth: list[str], prediction: list[str], states: set[str]) -> float:
    if not truth:
        return float("nan")
    total = 0.0
    denominator = 0
    start = 0
    while start < len(truth):
        state = truth[start]
        end = start + 1
        while end < len(truth) and truth[end] == state:
            end += 1
        segment = set(range(start, end))
        predicted = [idx for idx, label in enumerate(prediction) if label == state]
        best = 0.0
        for pstart in predicted:
            pend = pstart + 1
            while pend < len(prediction) and prediction[pend] == state:
                pend += 1
            pseg = set(range(pstart, pend))
            overlap = len(segment & pseg)
            if overlap:
                maxov = max(len(segment), len(pseg))
                delta = min(maxov - overlap, overlap, len(segment) // 2, len(pseg) // 2)
                best = max(best, (overlap + delta) / maxov)
        total += best * len(segment)
        denominator += len(segment)
        start = end
    return total / denominator if denominator else float("nan")


def _mcc(tp: int, fp: int, fn: int, tn: int) -> float:
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denominator if denominator else float("nan")


def _average_precision(truth: list[bool], prediction_distance: np.ndarray) -> float:
    """Average precision using negative transferred C-alpha distances as scores."""
    labels = np.asarray(truth, dtype=bool)
    distances = np.asarray(prediction_distance, dtype=float)
    valid = np.isfinite(distances)
    labels, distances = labels[valid], distances[valid]
    positives = int(labels.sum())
    if positives == 0 or labels.size == 0:
        return float("nan")
    order = np.argsort(distances, kind="mergesort")
    ranked = labels[order].astype(float)
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(np.sum(precision * ranked) / positives)


def _binary_metrics(truth: list[bool], prediction: list[bool]) -> dict[str, Any]:
    tp = sum(a and b for a, b in zip(truth, prediction))
    fp = sum((not a) and b for a, b in zip(truth, prediction))
    fn = sum(a and (not b) for a, b in zip(truth, prediction))
    tn = sum((not a) and (not b) for a, b in zip(truth, prediction))
    union = tp + fp + fn
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if math.isfinite(precision) and math.isfinite(recall) and precision + recall else float("nan")
    return {"candidate_pairs": len(truth), "true_contacts": tp + fn, "predicted_contacts": tp + fp, "shared_contacts": tp, "contact_precision": precision, "contact_recall": recall, "contact_f1": f1, "contact_jaccard": tp / union if union else float("nan"), "contact_mcc": _mcc(tp, fp, fn, tn)}


def _contact_rows(query: StructureData, predictor: StructureData, mapping: list[tuple[int, int]], cfg: dict[str, Any], direction: str) -> dict[str, Any]:
    min_sep = int(cfg.get("contact_min_sequence_separation", 6))
    short_max = int(cfg.get("contact_short_max", 12))
    medium_max = int(cfg.get("contact_medium_max", 24))
    cutoff = float(cfg.get("contact_distance_cutoff", 8.0))
    if len(mapping) < 2:
        return {"direction": direction}
    q_indices = np.asarray([item[0] for item in mapping], dtype=int)
    r_indices = np.asarray([item[1] for item in mapping], dtype=int)
    upper_i, upper_j = np.triu_indices(len(mapping), k=1)
    q_sep = np.abs(q_indices[upper_j] - q_indices[upper_i])
    r_sep = np.abs(r_indices[upper_j] - r_indices[upper_i])
    valid = (q_sep >= min_sep) & (r_sep >= min_sep)
    valid &= np.isfinite(query.contact_atom[q_indices[upper_i]]).all(axis=1)
    valid &= np.isfinite(query.contact_atom[q_indices[upper_j]]).all(axis=1)
    valid &= np.isfinite(predictor.contact_atom[r_indices[upper_i]]).all(axis=1)
    valid &= np.isfinite(predictor.contact_atom[r_indices[upper_j]]).all(axis=1)
    upper_i, upper_j, q_sep = upper_i[valid], upper_j[valid], q_sep[valid]
    truth_distance = np.linalg.norm(query.contact_atom[q_indices[upper_i]] - query.contact_atom[q_indices[upper_j]], axis=1)
    prediction_distance = np.linalg.norm(predictor.contact_atom[r_indices[upper_i]] - predictor.contact_atom[r_indices[upper_j]], axis=1)
    truth_contact = truth_distance <= cutoff
    prediction_contact = prediction_distance <= cutoff
    ranges = {"all": np.ones(len(q_sep), dtype=bool), "short": q_sep < short_max, "medium": (q_sep >= short_max) & (q_sep < medium_max), "long": q_sep >= medium_max}
    output: dict[str, Any] = {"direction": direction}
    for range_name, range_mask in ranges.items():
        truth = truth_contact[range_mask].tolist()
        prediction = prediction_contact[range_mask].tolist()
        metrics = _binary_metrics(truth, prediction)
        for key, value in metrics.items():
            output[f"{range_name}_{key}"] = value
        output[f"{range_name}_contact_ap"] = _average_precision(truth, prediction_distance[range_mask])
        distances = np.argsort(prediction_distance[range_mask])
        target_length = max(1, len(mapping))
        for fraction in (0.1, 0.2, 0.5, 1.0):
            label = f"top_l{int(round(1 / fraction))}" if fraction < 1 else "top_l"
            requested = max(1, int(round(target_length * fraction)))
            top = distances[: min(requested, len(distances))]
            output[f"{range_name}_{label}_requested"] = requested
            output[f"{range_name}_{label}_evaluated"] = len(top)
            output[f"{range_name}_{label}_precision"] = float(np.mean(truth_contact[range_mask][top])) if len(top) else float("nan")
    return output


def _identity_bin(value: float) -> str:
    if not math.isfinite(value):
        return "unknown"
    for low, high in zip(IDENTITY_BINS[:-1], IDENTITY_BINS[1:]):
        if low <= value < high:
            return f"{int(low)}-{int(min(high, 100))}%"
    return "unknown"


def _evaluate_pair(left: Domain, right: Domain, cfg: dict[str, Any], structure_cache: dict[str, StructureData], pair_kind: str = "family") -> list[dict[str, Any]]:
    def structure(domain: Domain) -> StructureData:
        if domain.domain_id not in structure_cache:
            structure_cache[domain.domain_id] = _map_structure_to_sequence(domain.sequence, _load_structure(domain.structure_path))
        return structure_cache[domain.domain_id]

    left_structure, right_structure = structure(left), structure(right)
    results: list[dict[str, Any]] = []
    base = {"pair_id": f"{left.family_id}/{left.domain_id}/{right.domain_id}", "pair_kind": pair_kind, "family_id": left.family_id, "superfamily_id": left.superfamily_id, "class_id": left.class_id, "dataset": left.dataset, "query_id": left.domain_id, "reference_id": right.domain_id}
    for method in cfg.get("alignment_methods", ["needleman_wunsch"]):
        if method == "needleman_wunsch":
            aa, bb = _align(left.sequence, right.sequence)
            mapping = _alignment_pairs(aa, bb)
        elif method == "smith_waterman":
            aa, bb = _align(left.sequence, right.sequence, local=True)
            mapping = _alignment_pairs(aa, bb)
        elif method == "structure_refined_proxy":
            mapping = _structure_refined_pairs(left_structure, right_structure, int(cfg.get("structure_refined_iterations", 3)))
        elif method in {"usalign", "foldseek", "external"}:
            mapping = _external_pairs(left, right, cfg, left_structure, right_structure)
        else:
            raise ValueError(f"unknown alignment method: {method}")
        if not mapping:
            continue
        left_idx, right_idx = zip(*mapping)
        identity = 100.0 * sum(left.sequence[i] == right.sequence[j] for i, j in mapping) / len(mapping)
        coverage = len(mapping) / max(1, min(len(left.sequence), len(right.sequence)))
        for direction, truth_domain, predictor_domain, truth_structure, predictor_structure, truth_index, predictor_index, directional_mapping in (
            ("reference_to_query", left, right, left_structure, right_structure, left_idx, right_idx, mapping),
            ("query_to_reference", right, left, right_structure, left_structure, right_idx, left_idx, [(j, i) for i, j in mapping]),
        ):
            row = dict(base)
            row.update({"alignment_method": method, "direction": direction, "sequence_identity": identity, "identity_bin": _identity_bin(identity), "alignment_coverage": coverage, "aligned_residues": len(mapping)})
            for scheme in SCHEMES:
                truth_labels = [truth_domain.labels[scheme][i] for i in truth_index]
                pred_labels = [predictor_domain.labels[scheme][i] for i in predictor_index]
                valid = [(a, b) for a, b in zip(truth_labels, pred_labels) if a is not None and b is not None]
                truth = [a for a, _ in valid]; prediction = [b for _, b in valid]
                row[f"{scheme}_valid_residues"] = len(valid)
                row[f"{scheme}_exact"] = sum(a == b for a, b in valid) / len(valid) if valid else float("nan")
                states = {"q3": Q3_STATES, "q5": Q5_STATES, "q8": Q8_STATES}[scheme]
                sov_metric = cfg.get("sov_metric", "custom_best_overlap")
                if sov_metric == "sov99":
                    sov_value = float(compute_sov99(truth, prediction, states=states)["overall"]) if valid else float("nan")
                elif sov_metric == "custom_best_overlap":
                    sov_value = _sov(truth, prediction, set(truth)) if valid else float("nan")
                else:
                    raise ValueError(f"unknown SOV metric: {sov_metric}")
                row[f"{scheme}_sov"] = sov_value
                confusion = pd.crosstab(pd.Categorical(truth, categories=states), pd.Categorical(prediction, categories=states), dropna=False).reindex(index=states, columns=states, fill_value=0)
                row[f"{scheme}_qinf"] = information_index_from_confusion(confusion)["information_index"]
                # Preserve alignment gaps as invalid positions so Qseg context does not bridge insertions/deletions.
                seg_truth, seg_prediction, seg_valid = [], [], []
                previous = None
                for ti, pi in directional_mapping:
                    if previous is not None and (ti != previous[0] + 1 or pi != previous[1] + 1):
                        seg_truth.append(None); seg_prediction.append(None); seg_valid.append(False)
                    tv = truth_domain.labels[scheme][ti]; pv = predictor_domain.labels[scheme][pi]
                    seg_truth.append(tv); seg_prediction.append(pv); seg_valid.append(tv is not None and pv is not None)
                    previous = (ti, pi)
                row[f"{scheme}_qseg"] = qseg_score(seg_truth, seg_prediction, seg_valid, states)["qseg"]
            row.update(_contact_rows(truth_structure, predictor_structure, directional_mapping, cfg, direction))
            results.append(row)
    return results


def _write_tsv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    columns: list[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    domains, metadata = _load_domains(cfg, args.max_domains)
    domain_rows = []
    for domain in domains.values():
        domain_rows.append({"domain_id": domain.domain_id, "target_id": domain.target_id, "family_id": domain.family_id, "superfamily_id": domain.superfamily_id, "class_id": domain.class_id, "dataset": domain.dataset, "sequence": domain.sequence, "sequence_length": len(domain.sequence), "release_date": domain.release_date, "dssp_path": str(domain.dssp_path), "structure_path": str(domain.structure_path), "temporal_group": _temporal_group(domain.release_date, str(cfg.get("temporal_cutoff", "2022-12-31")))})
    _write_tsv(output / "domain_manifest.tsv", domain_rows)
    by_family: defaultdict[str, list[Domain]] = defaultdict(list)
    for domain in domains.values():
        by_family[domain.family_id].append(domain)
    rng = np.random.default_rng(int(cfg.get("pair_seed", 1)))
    pair_rows = []
    temporal_pairing = bool(cfg.get("temporal_pairing", False))
    cutoff = str(cfg.get("temporal_cutoff", "2022-12-31"))
    for family_id in sorted(by_family):
        members = sorted(by_family[family_id], key=lambda item: item.domain_id)
        if temporal_pairing:
            pre = [item for item in members if _temporal_group(item.release_date, cutoff) == "pre_cutoff"]
            post = [item for item in members if _temporal_group(item.release_date, cutoff) == "post_cutoff"]
            combinations = [(query, reference) for query in post for reference in pre]
        else:
            combinations = list(itertools.combinations(members, 2))
        rng.shuffle(combinations)
        limit = int(args.max_pairs_per_family if args.max_pairs_per_family is not None else cfg.get("max_pairs_per_family", 0))
        if limit > 0:
            combinations = combinations[:limit]
        for left, right in combinations:
            pair_kind = "temporal_cross_era" if temporal_pairing else "family"
            pair_rows.append({"pair_id": f"{family_id}/{left.domain_id}/{right.domain_id}", "pair_kind": pair_kind, "family_id": family_id, "superfamily_id": left.superfamily_id, "class_id": left.class_id, "dataset": left.dataset, "query_id": left.domain_id, "reference_id": right.domain_id, "query_structure": str(left.structure_path), "reference_structure": str(right.structure_path)})
    # Exact-sequence structure replicates estimate a different ceiling: the
    # irreducible disagreement caused by conformational/experimental state.
    by_sequence: defaultdict[str, list[Domain]] = defaultdict(list)
    for domain in domains.values():
        by_sequence[domain.sequence].append(domain)
    replicate_limit = int(args.max_pairs_per_family if args.max_pairs_per_family is not None else cfg.get("max_pairs_per_family", 0))
    for sequence, members in ([] if temporal_pairing else sorted(by_sequence.items(), key=lambda item: hashlib.sha1(item[0].encode()).hexdigest())):
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda item: item.domain_id)
        combinations = list(itertools.combinations(members, 2))
        if replicate_limit > 0:
            combinations = combinations[:replicate_limit]
        replicate_id = "replicate:" + hashlib.sha1(sequence.encode()).hexdigest()[:12]
        for left, right in combinations:
            pair_rows.append({"pair_id": f"{replicate_id}/{left.domain_id}/{right.domain_id}", "pair_kind": "replicate", "family_id": replicate_id, "superfamily_id": left.superfamily_id, "class_id": left.class_id, "dataset": left.dataset, "query_id": left.domain_id, "reference_id": right.domain_id, "query_structure": str(left.structure_path), "reference_structure": str(right.structure_path)})
    _write_tsv(output / "pair_manifest.tsv", pair_rows)
    metadata.update({"pair_count": len(pair_rows), "pair_seed": int(cfg.get("pair_seed", 1)), "max_pairs_per_family": int(args.max_pairs_per_family if args.max_pairs_per_family is not None else cfg.get("max_pairs_per_family", 0)), "temporal_groups": pd.Series([_temporal_group(domain.release_date, str(cfg.get("temporal_cutoff", "2022-12-31"))) for domain in domains.values()]).value_counts().to_dict()})
    (output / "prepare_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def run_metrics(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    output = Path(cfg["output_dir"])
    pair_path = output / "pair_manifest.tsv"
    if not pair_path.exists():
        prepare(cfg, args)
    domains, domain_meta = _load_domains(cfg, args.max_domains)
    pairs = _read_tsv(pair_path)
    cache: dict[str, StructureData] = {}
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for index, pair in enumerate(pairs, start=1):
        left, right = domains.get(pair["query_id"]), domains.get(pair["reference_id"])
        if left is None or right is None:
            errors.append({"pair_id": pair.get("pair_id", ""), "error": "domain_not_loaded"})
            continue
        try:
            rows.extend(_evaluate_pair(left, right, cfg, cache, pair.get("pair_kind", "family")))
        except Exception as exc:
            errors.append({"pair_id": pair.get("pair_id", ""), "error": repr(exc)})
        if args.progress and (index == 1 or index % 100 == 0 or index == len(pairs)):
            print(f"[ceiling] pairs {index}/{len(pairs)} metrics_rows={len(rows)} errors={len(errors)}", flush=True)
    _write_tsv(output / "pair_metrics.tsv", rows)
    _write_tsv(output / "pair_errors.tsv", errors)
    metadata = {"pair_manifest_rows": len(pairs), "metric_rows": len(rows), "errors": len(errors), "domain_cache": len(cache), "domain_metadata": domain_meta, "alignment_methods": cfg.get("alignment_methods", []), "sov_metric": cfg.get("sov_metric", "custom_best_overlap")}
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _numeric_mean(frame: pd.DataFrame, column: str) -> float:
    if column not in frame:
        return float("nan")
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    return float(values.mean()) if not values.empty else float("nan")


def summarize(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    output = Path(cfg["output_dir"])
    path = output / "pair_metrics.tsv"
    if not path.exists():
        run_metrics(cfg, args)
    frame = pd.read_csv(path, sep="\t")
    if frame.empty:
        raise RuntimeError(f"No metric rows in {path}")
    if "pair_kind" not in frame.columns:
        frame["pair_kind"] = "family"
    numeric = [column for column in frame.columns if column.startswith(("q3_", "q5_", "q8_", "all_", "short_", "medium_", "long_")) and column not in {"q3_valid_residues", "q5_valid_residues", "q8_valid_residues"}]
    identity_rows = []
    for keys, group in frame.groupby(["dataset", "pair_kind", "alignment_method", "identity_bin"], dropna=False):
        dataset, pair_kind, method, identity_bin = keys
        row = {"dataset": dataset, "pair_kind": pair_kind, "alignment_method": method, "identity_bin": identity_bin, "n_pairs": int(group["pair_id"].nunique()), "n_families": int(group["family_id"].nunique()), "n_rows": len(group)}
        for column in numeric:
            row[column + "_mean"] = _numeric_mean(group, column)
        identity_rows.append(row)
    _write_tsv(output / "ceiling_by_identity.tsv", identity_rows)
    cutoff_rows = []
    for keys, group in frame.groupby(["dataset", "pair_kind", "alignment_method"], dropna=False):
        dataset, pair_kind, method = keys
        for cutoff in (30, 50, 70, 90):
            subset = group[pd.to_numeric(group["sequence_identity"], errors="coerce") < cutoff]
            row = {"dataset": dataset, "pair_kind": pair_kind, "alignment_method": method, "identity_cutoff": f"<{cutoff}%", "n_pairs": int(subset["pair_id"].nunique()), "n_families": int(subset["family_id"].nunique()), "n_rows": len(subset)}
            for column in ("q3_exact", "q5_exact", "q8_exact", "q3_sov", "q5_sov", "q8_sov", "q3_qinf", "q5_qinf", "q8_qinf", "q3_qseg", "q5_qseg", "q8_qseg", "all_contact_f1", "all_contact_mcc", "long_contact_f1", "all_top_l10_precision"):
                row[column] = _numeric_mean(subset, column)
            cutoff_rows.append(row)
    _write_tsv(output / "ceiling_by_identity_cutoff.tsv", cutoff_rows)
    family_rows = []
    for keys, group in frame.groupby(["dataset", "pair_kind", "alignment_method", "family_id"], dropna=False):
        dataset, pair_kind, method, family_id = keys
        row = {"dataset": dataset, "pair_kind": pair_kind, "alignment_method": method, "family_id": family_id, "n_pairs": int(group["pair_id"].nunique()), "n_rows": len(group)}
        for column in numeric:
            row[column + "_mean"] = _numeric_mean(group, column)
        family_rows.append(row)
    _write_tsv(output / "ceiling_by_family.tsv", family_rows)
    repetitions = int(args.bootstrap if args.bootstrap is not None else cfg.get("bootstrap_repetitions", 1000))
    rng = np.random.default_rng(int(cfg.get("pair_seed", 1)) + 9176)
    bootstrap_rows = []
    selected_metrics = ["q3_exact", "q5_exact", "q8_exact", "q3_sov", "q5_sov", "q8_sov", "all_contact_ap", "long_contact_ap", "all_contact_f1", "all_contact_mcc", "all_contact_jaccard", "short_contact_f1", "medium_contact_f1", "long_contact_f1", "all_top_l10_precision", "long_top_l10_precision"]
    for (dataset, pair_kind, method), group in frame.groupby(["dataset", "pair_kind", "alignment_method"], dropna=False):
        families = group["family_id"].dropna().unique().tolist()
        for metric in selected_metrics:
            if metric not in group:
                continue
            estimate = _numeric_mean(group, metric)
            if not families or not math.isfinite(estimate):
                continue
            family_values = group.groupby("family_id")[metric].mean().reindex(families).to_numpy(dtype=float)
            family_values = family_values[np.isfinite(family_values)]
            if family_values.size == 0:
                continue
            values = []
            for _ in range(repetitions):
                values.append(float(np.mean(rng.choice(family_values, size=len(family_values), replace=True))))
            bootstrap_rows.append({"dataset": dataset, "pair_kind": pair_kind, "alignment_method": method, "metric": metric, "estimate": estimate, "ci_low": float(np.nanquantile(values, 0.025)), "ci_high": float(np.nanquantile(values, 0.975)), "bootstrap_unit": "family", "n_families": len(families), "n_rows": len(group)})
    _write_tsv(output / "bootstrap_ci.tsv", bootstrap_rows)
    summary = output / "ceiling_summary.md"
    temporal_note = "Temporal groups: unavailable"
    domain_manifest = output / "domain_manifest.tsv"
    if domain_manifest.exists():
        domain_frame = pd.read_csv(domain_manifest, sep="\t")
        if "temporal_group" in domain_frame.columns:
            counts = domain_frame["temporal_group"].fillna("unknown").value_counts().to_dict()
            temporal_note = "Temporal groups: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
    lines = ["# Homologous-structure ceiling summary", "", f"Input metric rows: {len(frame)}", temporal_note, "", "The contact ceiling is directional at pair level and should be interpreted through the family-bootstrap intervals.", "", "## Main estimates", "", "| Alignment | Identity bin | Pairs | Q3 | Q5 | Q8 | Contact F1 all | Contact MCC all | Long F1 | Top-L/10 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in sorted(identity_rows, key=lambda item: (str(item["pair_kind"]), str(item["alignment_method"]), str(item["identity_bin"]))):
        lines.append("| {pair_kind} / {alignment_method} | {identity_bin} | {n_pairs} | {q3:.4f} | {q5:.4f} | {q8:.4f} | {f1:.4f} | {mcc:.4f} | {longf1:.4f} | {top:.4f} |".format(pair_kind=row["pair_kind"], alignment_method=row["alignment_method"], identity_bin=row["identity_bin"], n_pairs=row["n_pairs"], q3=row.get("q3_exact_mean", float("nan")), q5=row.get("q5_exact_mean", float("nan")), q8=row.get("q8_exact_mean", float("nan")), f1=row.get("all_contact_f1_mean", float("nan")), mcc=row.get("all_contact_mcc_mean", float("nan")), longf1=row.get("long_contact_f1_mean", float("nan")), top=row.get("all_top_l10_precision_mean", float("nan"))))
    lines += ["", "## Caveat", "", "`structure_refined_proxy` is an internal Kabsch/coordinate-DP refinement, not a replacement for US-align/TM-align/Foldseek. Use an external structure aligner for the final theoretical ceiling.", ""]
    summary.write_text("\n".join(lines), encoding="utf-8")
    return {"metric_rows": len(frame), "identity_rows": len(identity_rows), "cutoff_rows": len(cutoff_rows), "family_rows": len(family_rows), "bootstrap_rows": len(bootstrap_rows), "summary": str(summary)}


def _read_contact(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, sep="\t")
    wanted = ["target_id", "true_contact_recall", "predicted_contact_precision", "contact_mcc", "contact_qinf", "top_l10_precision", "top_l5_precision", "top_l2_precision", "top_l_precision"]
    return frame[[column for column in wanted if column in frame.columns]].copy()


def _read_secondary(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, sep="\t")
    # The round-1 file is a concatenation of all workspaces; this function is
    # used for the main workspace contact intersection only.
    if "workspace" in frame.columns:
        frame = frame[frame["workspace"] == "main_run"]
    frame = frame[(frame.get("threshold", "") == "plddt_50") & (frame.get("scheme", "").isin(["q3", "q5", "q8"])) & (frame.get("metric", "").isin(["exact", "sov", "mcc"]))].copy()
    if frame.empty:
        return frame
    pivot = frame.pivot_table(index="target_id", columns=["scheme", "metric"], values=["af2", "msa", "esmfold"], aggfunc="first")
    pivot.columns = ["_".join(str(part) for part in column if str(part) != "nan") for column in pivot.columns]
    return pivot.reset_index()


def model_delta(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    root = Path(cfg["project_root"])
    workspace_specs = [("main_run", root), ("ready_run", root / "ready_run"), ("casp13_run", root / "benchmarks/casp13_run"), ("casp13_full_run", root / "benchmarks/casp13_full_run"), ("casp14_run", root / "benchmarks/casp14_run"), ("casp14_full_run", root / "benchmarks/casp14_full_run"), ("casp15_run", root / "benchmarks/casp15_run"), ("casp16_run", root / "benchmarks/casp16_run"), ("caths35_run", root / "benchmarks/caths35_run"), ("cb513_run", root / "benchmarks/cb513_run"), ("cb513_unique_run", root / "benchmarks/cb513_unique_run"), ("pdb_timesplit_nr25_run", root / "benchmarks/pdb_timesplit_nr25_run"), ("ts115_run", root / "benchmarks/ts115_run")]
    records = []
    for name, source in workspace_specs:
        if not source.exists():
            continue
        secondary = _read_secondary(root / "outputs/analysis/round1/paired_model_comparison.tsv") if name == "main_run" else pd.DataFrame()
        if name != "main_run":
            # Round-1 can be rerun for selected workspaces; otherwise use the
            # per-workspace aggregate JSON for a clearly labeled fallback.
            secondary = pd.DataFrame()
        if name == "main_run" and not secondary.empty:
            for scheme in ("q3", "q5", "q8"):
                for metric in ("exact", "sov", "mcc"):
                    columns = [f"{model}_{scheme}_{metric}" for model in ("af2", "msa", "esmfold")]
                    if not all(column in secondary.columns for column in columns):
                        continue
                    complete = secondary[columns].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
                    if not complete.any():
                        continue
                    row = {"workspace": name, "domain": "secondary", "metric": f"{scheme}_{metric}", "n_targets": int(complete.sum())}
                    for model, column in zip(("af2", "msa", "esmfold"), columns):
                        row[model] = float(pd.to_numeric(secondary.loc[complete, column], errors="coerce").mean())
                    row["msa_minus_af2"] = row["msa"] - row["af2"]
                    row["esmfold_minus_af2"] = row["esmfold"] - row["af2"]
                    row["esmfold_minus_msa"] = row["esmfold"] - row["msa"]
                    records.append(row)
        contact_paths = {"af2": source / "outputs/phase5/reports/contact/pairwise_metrics.tsv", "msa": root / "msa_runs" / name / "outputs/phase5/reports/contact/pairwise_metrics.tsv", "esmfold": root / "esmfold_runs" / name / "outputs/phase5/reports/contact/pairwise_metrics.tsv"}
        contacts = {model: _read_contact(path) for model, path in contact_paths.items()}
        if not contacts["af2"].empty and not contacts["msa"].empty:
            merged = contacts["af2"].rename(columns={column: f"af2_{column}" for column in contacts["af2"].columns if column != "target_id"})
            for model in ("msa", "esmfold"):
                if not contacts[model].empty:
                    merged = merged.merge(contacts[model].rename(columns={column: f"{model}_{column}" for column in contacts[model].columns if column != "target_id"}), on="target_id", how="inner")
            if not merged.empty:
                for metric in ["true_contact_recall", "predicted_contact_precision", "contact_mcc", "contact_qinf", "top_l10_precision", "top_l5_precision", "top_l2_precision", "top_l_precision"]:
                    row = {"workspace": name, "domain": "contact", "metric": metric, "n_targets": len(merged)}
                    for model in ("af2", "msa", "esmfold"):
                        column = f"{model}_{metric}"
                        row[model] = _numeric_mean(merged, column)
                    row["msa_minus_af2"] = row["msa"] - row["af2"] if math.isfinite(row["msa"]) and math.isfinite(row["af2"]) else float("nan")
                    row["esmfold_minus_af2"] = row["esmfold"] - row["af2"] if math.isfinite(row["esmfold"]) and math.isfinite(row["af2"]) else float("nan")
                    row["esmfold_minus_msa"] = row["esmfold"] - row["msa"] if math.isfinite(row["esmfold"]) and math.isfinite(row["msa"]) else float("nan")
                    records.append(row)
    output = Path(cfg["output_dir"])
    _write_tsv(output / "model_information_flow.tsv", records)
    q = [row for row in records if row["workspace"] == "main_run"]
    lines = ["# ColabFold / ESMFold information-flow audit", "", "## Controlled run configuration", "", "* single-sequence ColabFold: `--msa-mode single_sequence`, AlphaFold2-PTM weights, one model, one recycle; the input is the query sequence and ColabFold constructs a one-sequence MSA feature.", "* MSA ColabFold: `--msa-mode mmseqs2_uniref_env`, AlphaFold2-PTM weights, one model, three recycles; the input is query plus MMseqs2/UniRef environmental homologs, with explicit MSA and deletion features. Templates were disabled in the comparison scripts.", "* ESMFold: `esm.pretrained.esmfold_v1().infer_pdb(sequence, num_recycles=4)`; no external A3M search or template database is passed. Evolutionary/structural information is implicit in the pretrained ESM-2 representations and folding trunk.", "", "The observed single-sequence versus MSA delta is an operational comparison, not a perfectly isolated MSA ablation: the recorded ColabFold runs use one recycle for single-sequence and three recycles for MSA. A strict causal ablation should rerun both modes with the same recycle count, model type, seed count, template setting and target intersection.", "", "## Interpretation", "", "Single-sequence ColabFold still has the query amino-acid identity, residue order/relative-position features, a singleton MSA/deletion representation, and learned AF2 priors. It loses inter-sequence variation, conservation profiles, insertion/deletion statistics and the coevolution signal available to the Evoformer pair representation. Those signals are especially important for selecting long-range residue pairs, so contact metrics should fall faster than local DSSP-derived secondary structure.", "", "ESMFold follows a different data path: sequence -> ESM language-model representations -> folding trunk -> coordinates. It does not create an explicit MSA tensor at inference. Therefore ESMFold can recover some evolutionary prior without runtime homolog retrieval, but it is not equivalent to single-sequence AF2: the representation, training objective, pair-building mechanism, confidence calibration and coordinate head differ.", "", "## Main-run paired model deltas (same target intersection)", ""]
    lines += ["| Metric | AF2 single-sequence | MSA ColabFold | ESMFold | MSA-AF2 | ESM-AF2 | n |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in q:
        lines.append(f"| {row['metric']} | {row['af2']:.4f} | {row['msa']:.4f} | {row['esmfold']:.4f} | {row['msa_minus_af2']:+.4f} | {row['esmfold_minus_af2']:+.4f} | {row['n_targets']} |")
    lines += ["", "The existing aggregate summary additionally shows the main-run Q3/Q5/Q8 exact gains of approximately +0.040/+0.043/+0.042 for MSA over single-sequence AF2, while all-range contact recall/precision gains are approximately +0.138/+0.144. These are different output sensitivities, not evidence that MSA is unnecessary for structure prediction.", ""]
    (output / "model_information_flow.md").write_text("\n".join(lines), encoding="utf-8")
    return {"rows": len(records), "main_rows": len(q), "tsv": str(output / "model_information_flow.tsv"), "markdown": str(output / "model_information_flow.md")}


def run_all(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    result = {"prepare": prepare(cfg, args), "run": run_metrics(cfg, args), "summary": summarize(cfg, args), "model_delta": model_delta(cfg, args)}
    output = Path(cfg["output_dir"])
    result["run_metadata"] = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "config": cfg, "commands": vars(args)}
    (output / "experiment_manifest.json").write_text(json.dumps(result["run_metadata"], indent=2, default=str) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "run", "summarize", "model-delta", "all"])
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.cath_s35.toml"))
    parser.add_argument("--max-domains", type=int, default=None)
    parser.add_argument("--max-pairs-per-family", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output_dir from the TOML config.")
    parser.add_argument("--release-date-tsv", type=Path, default=None, help="Override release_date_tsv from the TOML config.")
    parser.add_argument("--target-manifest", type=Path, default=None, help="Override target_manifest from the TOML config.")
    parser.add_argument("--annotation-tsv", type=Path, default=None, help="Override annotation_tsv from the TOML config.")
    parser.add_argument("--temporal-pairing", action="store_true", help="Evaluate post-cutoff queries only against pre-cutoff references.")
    parser.add_argument("--progress", action="store_true", default=True)
    args = parser.parse_args()
    cfg = load_config(args.config.resolve())
    if args.output_dir is not None:
        cfg["output_dir"] = str(args.output_dir.resolve())
    if args.release_date_tsv is not None:
        cfg["release_date_tsv"] = str(args.release_date_tsv.resolve())
    if args.target_manifest is not None:
        cfg["target_manifest"] = str(args.target_manifest.resolve())
    if args.annotation_tsv is not None:
        cfg["annotation_tsv"] = str(args.annotation_tsv.resolve())
    if args.temporal_pairing:
        cfg["temporal_pairing"] = True
    if args.command == "prepare":
        result = prepare(cfg, args)
    elif args.command == "run":
        result = run_metrics(cfg, args)
    elif args.command == "summarize":
        result = summarize(cfg, args)
    elif args.command == "model-delta":
        result = model_delta(cfg, args)
    else:
        result = run_all(cfg, args)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
