"""Round-2 data preparation: domains, DSSP labels and canonical pairs.

The preparation stage deliberately consumes versioned SCOPe/CATH annotations;
it never invents family assignments.  DSSP can be supplied as the project's
per-residue TSV or generated from a structure when mkdssp is available.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import DSSP_TO_Q8, Q8_TO_Q3, Q8_TO_Q5
from .utils import normalize_sequence


REQUIRED_ANNOTATION_COLUMNS = {"target_id", "family_id"}
LABEL_COLUMNS = ("q3", "q5", "q8")


@dataclass(frozen=True)
class DomainRecord:
    domain_id: str
    target_id: str
    family_id: str
    superfamily_id: str
    dataset: str
    chain_id: str
    sequence: str
    start: int
    end: int
    dssp_path: Path
    structure_path: Path | None
    annotation_source: str
    annotation_version: str


def _text(value: Any, default: str = "") -> str:
    if value is None or pd.isna(value):
        return default
    token = str(value).strip()
    return default if token.lower() in {"", "nan", "none", ".", "?"} else token


def _int(value: Any, name: str) -> int:
    token = _text(value)
    try:
        result = int(token)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {token!r}") from exc
    if result < 1:
        raise ValueError(f"{name} must be >= 1, got {result}")
    return result


def _resolve_path(value: Any, root: Path, required: bool = True) -> Path | None:
    token = _text(value)
    if not token:
        if required:
            raise ValueError("required path is empty")
        return None
    path = Path(token)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if required and not path.exists():
        raise FileNotFoundError(path)
    return path


def _load_dssp(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    if "seq_index" not in frame.columns:
        raise ValueError(f"DSSP TSV missing seq_index: {path}")
    frame["seq_index"] = pd.to_numeric(frame["seq_index"], errors="raise").astype(int)
    for label in LABEL_COLUMNS:
        if label not in frame.columns:
            q8 = frame.get("q8", pd.Series([""] * len(frame)))
            if label == "q8":
                frame[label] = q8
            elif label == "q3":
                frame[label] = q8.map(lambda x: Q8_TO_Q3.get(DSSP_TO_Q8.get(_text(x), "C"), "C"))
            else:
                frame[label] = q8.map(lambda x: Q8_TO_Q5.get(DSSP_TO_Q8.get(_text(x), "C"), "C"))
    return frame.sort_values("seq_index").drop_duplicates("seq_index", keep="last")


def _run_dssp_from_structure(record: DomainRecord, executable: str) -> Path:
    """Generate a project-compatible DSSP TSV from a PDB/mmCIF structure."""
    from Bio.PDB import MMCIFParser, PDBParser
    from Bio.PDB.DSSP import DSSP

    if record.structure_path is None:
        raise ValueError(f"No structure_path or dssp_path for {record.domain_id}")
    parser = MMCIFParser(QUIET=True) if record.structure_path.suffix.lower() in {".cif", ".mmcif"} else PDBParser(QUIET=True)
    structure = parser.get_structure(record.target_id, str(record.structure_path))
    model = next(structure.get_models())
    chain = model[record.chain_id] if record.chain_id in model.child_dict else next(model.get_chains())
    assignments = DSSP(model, str(record.structure_path), dssp=executable)
    rows: list[dict[str, Any]] = []
    for key in assignments.keys():
        chain_key, residue_id = key
        if chain_key != chain.id:
            continue
        seq_index = int(residue_id[1])
        raw = str(assignments[key][2] or " ").strip() or " "
        q8 = DSSP_TO_Q8.get(raw, "C")
        rows.append({"target_id": record.target_id, "source": "pdb", "structure_file": str(record.structure_path), "chain_id": chain.id, "seq_index": seq_index, "raw_dssp": raw, "q8": q8, "q5": Q8_TO_Q5[q8], "q3": Q8_TO_Q3[q8], "modeled": True})
    if not rows:
        raise ValueError(f"DSSP produced no residues for {record.domain_id} chain {record.chain_id}")
    output = record.dssp_path
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, sep="\t", index=False)
    return output


def load_domains(annotation_path: Path, project_root: Path, dssp_output_dir: Path, dssp_executable: str = "mkdssp") -> tuple[list[DomainRecord], dict[str, Any]]:
    annotations = pd.read_csv(annotation_path, sep="\t", dtype=str).fillna("")
    missing = sorted(REQUIRED_ANNOTATION_COLUMNS - set(annotations.columns))
    if missing:
        raise ValueError(f"annotation TSV missing required columns: {', '.join(missing)}")
    key = ["dataset", "domain_id"] if "domain_id" in annotations.columns else ["dataset", "target_id", "family_id"] if "dataset" in annotations.columns else ["target_id", "family_id"]
    if annotations.duplicated(key).any():
        raise ValueError(f"duplicate annotation keys: {key}")
    records: list[DomainRecord] = []
    generated = 0
    for index, row in annotations.iterrows():
        target_id = _text(row["target_id"])
        family_id = _text(row["family_id"])
        if not family_id or family_id == "unknown":
            raise ValueError(f"row {index + 2} has no usable family_id")
        sequence = normalize_sequence(_text(row.get("sequence")))
        start = _int(row.get("domain_start", 1), "domain_start")
        end = _int(row.get("domain_end", len(sequence) or 1), "domain_end")
        if end < start:
            raise ValueError(f"{target_id}: domain_end < domain_start")
        if sequence and end > len(sequence):
            raise ValueError(f"{target_id}: domain boundary {start}-{end} exceeds sequence length {len(sequence)}")
        domain_id = _text(row.get("domain_id"), f"{target_id}:{start}-{end}")
        dssp_path = _resolve_path(row.get("dssp_path"), project_root, required=False)
        if dssp_path is None:
            dssp_path = dssp_output_dir / f"{domain_id.replace('/', '_')}.tsv"
        structure_path = _resolve_path(row.get("structure_path"), project_root, required=False)
        record = DomainRecord(domain_id, target_id, family_id, _text(row.get("superfamily_id"), "unknown"), _text(row.get("dataset"), "scope_cath"), _text(row.get("chain_id"), "A"), sequence, start, end, dssp_path, structure_path, _text(row.get("annotation_source"), "provided"), _text(row.get("annotation_version"), "unknown"))
        if not dssp_path.exists():
            if structure_path is None:
                raise FileNotFoundError(f"{domain_id}: missing dssp_path and structure_path")
            if not shutil.which(dssp_executable):
                raise FileNotFoundError(f"{domain_id}: DSSP file missing and executable {dssp_executable!r} not found")
            _run_dssp_from_structure(record, dssp_executable)
            generated += 1
        records.append(record)
    return records, {"annotation_path": str(annotation_path.resolve()), "annotation_rows": len(records), "dssp_generated": generated, "dssp_executable": dssp_executable, "annotation_key": key}


def _domain_labels(record: DomainRecord) -> tuple[str, str, str, str]:
    table = _load_dssp(record.dssp_path)
    subset = table[(table.seq_index >= record.start) & (table.seq_index <= record.end)].copy()
    if subset.empty:
        raise ValueError(f"{record.domain_id}: no DSSP rows inside domain boundary {record.start}-{record.end}")
    if not record.sequence:
        if "seqres_aa" in subset:
            sequence = "".join(subset.seqres_aa.astype(str))
        else:
            sequence = "X" * (record.end - record.start + 1)
    else:
        sequence = record.sequence[record.start - 1 : record.end]
    expected = len(sequence)
    by_index = subset.set_index("seq_index")
    labels = {label: "".join(_text(by_index.loc[i, label], "C") if i in by_index.index else "C" for i in range(record.start, record.end + 1)) for label in LABEL_COLUMNS}
    available = sum(i in by_index.index for i in range(record.start, record.end + 1))
    if available < max(1, int(expected * 0.5)):
        raise ValueError(f"{record.domain_id}: only {available}/{expected} domain residues have DSSP labels")
    return sequence, labels["q3"], labels["q5"], labels["q8"]


def _align_global(a: str, b: str, local: bool = False) -> tuple[str, str]:
    match, mismatch, gap = 2, -1, -2
    n, m = len(a), len(b)
    score = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[""] * (m + 1) for _ in range(n + 1)]
    if not local:
        for i in range(1, n + 1): score[i][0], trace[i][0] = i * gap, "U"
        for j in range(1, m + 1): score[0][j], trace[0][j] = j * gap, "L"
    best = (0, 0, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            candidates = [(score[i - 1][j - 1] + (match if a[i - 1] == b[j - 1] else mismatch), "D"), (score[i - 1][j] + gap, "U"), (score[i][j - 1] + gap, "L")]
            if local: candidates.append((0, "0"))
            score[i][j], trace[i][j] = max(candidates, key=lambda x: x[0])
            if score[i][j] > best[2]: best = (i, j, score[i][j])
    i, j = best[:2] if local else (n, m)
    out_a: list[str] = []; out_b: list[str] = []
    while i or j:
        step = trace[i][j]
        if local and (step == "0" or score[i][j] == 0): break
        if step == "D": out_a.append(a[i - 1]); out_b.append(b[j - 1]); i -= 1; j -= 1
        elif step == "U": out_a.append(a[i - 1]); out_b.append("-"); i -= 1
        elif step == "L": out_a.append("-"); out_b.append(b[j - 1]); j -= 1
        else: break
    return "".join(reversed(out_a)), "".join(reversed(out_b))


def prepare_round2(annotation_path: Path, output_dir: Path, project_root: Path | None = None, dssp_executable: str = "mkdssp", alignment_methods: tuple[str, ...] = ("needleman_wunsch", "smith_waterman"), max_pairs_per_family: int = 0) -> dict[str, str]:
    root = (project_root or annotation_path.parent).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dssp_dir = output_dir / "dssp"
    records, metadata = load_domains(annotation_path.resolve(), root, dssp_dir, dssp_executable)
    domain_rows: list[dict[str, Any]] = []
    resolved: dict[str, tuple[DomainRecord, tuple[str, str, str, str]]] = {}
    for record in records:
        sequence, q3, q5, q8 = _domain_labels(record)
        resolved[record.domain_id] = (record, (sequence, q3, q5, q8))
        domain_rows.append({"domain_id": record.domain_id, "target_id": record.target_id, "dataset": record.dataset, "family_id": record.family_id, "superfamily_id": record.superfamily_id, "chain_id": record.chain_id, "domain_start": record.start, "domain_end": record.end, "sequence": sequence, "q3": q3, "q5": q5, "q8": q8, "dssp_path": str(record.dssp_path), "structure_path": str(record.structure_path or ""), "annotation_source": record.annotation_source, "annotation_version": record.annotation_version})
    domain_path = output_dir / "domain_manifest.tsv"
    pd.DataFrame(domain_rows).to_csv(domain_path, sep="\t", index=False)
    pair_rows: list[dict[str, Any]] = []
    by_family: dict[str, list[DomainRecord]] = {}
    for record in records: by_family.setdefault(record.family_id, []).append(record)
    for family_id, family_records in sorted(by_family.items()):
        family_records = sorted(family_records, key=lambda r: r.domain_id)
        pairs = [(a, b) for i, a in enumerate(family_records) for b in family_records[i + 1 :]]
        if max_pairs_per_family > 0: pairs = pairs[:max_pairs_per_family]
        for left, right in pairs:
            left_seq, left_q3, left_q5, left_q8 = resolved[left.domain_id][1]
            right_seq, right_q3, right_q5, right_q8 = resolved[right.domain_id][1]
            for method in alignment_methods:
                local = method == "smith_waterman"
                if method not in {"needleman_wunsch", "smith_waterman"}: raise ValueError(f"unsupported built-in alignment method: {method}")
                qa, ra = _align_global(left_seq, right_seq, local=local)
                def align_labels(labels: str, original: str, aligned: str) -> str:
                    index = 0; out = []
                    for char in aligned:
                        if char == "-": out.append("-")
                        else: out.append(labels[index]); index += 1
                    return "".join(out)
                pair_rows.append({"pair_id": f"{family_id}/{left.domain_id}/{right.domain_id}/{method}", "dataset": left.dataset, "family_id": family_id, "superfamily_id": left.superfamily_id, "query_id": left.domain_id, "reference_id": right.domain_id, "alignment_type": "sequence", "alignment_method": method, "query_sequence": qa, "reference_sequence": ra, "query_q3": align_labels(left_q3, left_seq, qa), "reference_q3": align_labels(right_q3, right_seq, ra), "query_q5": align_labels(left_q5, left_seq, qa), "reference_q5": align_labels(right_q5, right_seq, ra), "query_q8": align_labels(left_q8, left_seq, qa), "reference_q8": align_labels(right_q8, right_seq, ra)})
    pair_path = output_dir / "canonical_pairs.tsv"
    pd.DataFrame(pair_rows).to_csv(pair_path, sep="\t", index=False)
    metadata.update({"version": 1, "created_at_utc": pd.Timestamp.utcnow().isoformat(), "alignment_methods": list(alignment_methods), "max_pairs_per_family": max_pairs_per_family, "domain_count": len(domain_rows), "family_count": len(by_family), "pair_count": len(pair_rows), "tool_status": {tool: bool(shutil.which(tool)) for tool in (dssp_executable, "mmseqs", "blastp", "psiblast", "foldseek", "USalign", "TM-align")}, "outputs": {"domain_manifest": str(domain_path), "canonical_pairs": str(pair_path)}})
    metadata_path = output_dir / "round2_prepare_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"domain_manifest": str(domain_path), "canonical_pairs": str(pair_path), "metadata": str(metadata_path)}
