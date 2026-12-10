from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArchiveSpec:
    casp: str
    label: str
    local_path: str
    source_url: str


@dataclass
class ArchiveAudit:
    casp: str
    label: str
    local_path: str
    source_url: str
    exists: bool
    sha256: str | None
    pdb_entries: int
    t_id_entries: int
    h_id_entries: int
    non_th_entries: int
    domain_like_entries: int
    oligomer_like_entries: int
    variant_like_entries: int
    examples: list[str]
    non_th_examples: list[str]


ARCHIVES: tuple[ArchiveSpec, ...] = (
    ArchiveSpec(
        casp="CASP13",
        label="public_whole_targets",
        local_path="external/casp13/casp13.targets.T.public.tar.gz",
        source_url="https://predictioncenter.org/download_area/CASP13/targets/casp13.targets.T.4public.tar.gz",
    ),
    ArchiveSpec(
        casp="CASP13",
        label="invitees_whole_targets",
        local_path="external/casp13/full_from_official/casp13.targets.T.4invitees.tar.gz",
        source_url="https://predictioncenter.org/download_area/CASP13/targets/_4invitees/casp13.targets.T.4invitees.tar.gz",
    ),
    ArchiveSpec(
        casp="CASP13",
        label="invitees_domain_targets",
        local_path="external/casp13/full_from_official/casp13.targets.T-domains.4invitees.tar.gz",
        source_url="https://predictioncenter.org/download_area/CASP13/targets/_4invitees/casp13.targets.T-domains.4invitees.tar.gz",
    ),
    ArchiveSpec(
        casp="CASP14",
        label="public_whole_targets",
        local_path="external/casp14/casp14.targets.T.public.tar.gz",
        source_url="https://predictioncenter.org/download_area/CASP14/targets/casp14.targets.T.public_11.29.2020.tar.gz",
    ),
    ArchiveSpec(
        casp="CASP14",
        label="invitees_whole_targets",
        local_path="external/casp14/full_from_official/casp14.targ.whole.4invitees.tgz",
        source_url="https://predictioncenter.org/download_area/CASP14/targets/_4invitees/casp14.targ.whole.4invitees.tgz",
    ),
    ArchiveSpec(
        casp="CASP14",
        label="invitees_domain_targets",
        local_path="external/casp14/full_from_official/casp14.targ.domains.4invitees.tgz",
        source_url="https://predictioncenter.org/download_area/CASP14/targets/_4invitees/casp14.targ.domains.4invitees.tgz",
    ),
    ArchiveSpec(
        casp="CASP15",
        label="public_ts_domains",
        local_path="external/casp15/casp15.targets.TS-domains.public.tar.gz",
        source_url="https://predictioncenter.org/download_area/CASP15/targets/casp15.targets.TS-domains.public_12.20.2022.tar.gz",
    ),
    ArchiveSpec(
        casp="CASP15",
        label="public_oligo_2022",
        local_path="external/casp15/full_from_official/casp15.targets.oligo.public_12.20.2022.tar.gz",
        source_url="https://predictioncenter.org/download_area/CASP15/targets/casp15.targets.oligo.public_12.20.2022.tar.gz",
    ),
    ArchiveSpec(
        casp="CASP15",
        label="all_oligo_2025",
        local_path="external/casp15/full_from_official/casp15.targets.oligo.ALL_09.13.2025.tar.gz",
        source_url="https://predictioncenter.org/download_area/CASP15/targets/casp15.targets.oligo.ALL_09.13.2025.tar.gz",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _target_id(name: str) -> str:
    basename = Path(name).name
    if basename.lower().endswith(".pdb"):
        return basename[:-4]
    return basename


def audit_archive(spec: ArchiveSpec, project_root: Path) -> ArchiveAudit:
    archive_path = project_root / spec.local_path
    if not archive_path.exists():
        return ArchiveAudit(
            casp=spec.casp,
            label=spec.label,
            local_path=str(archive_path),
            source_url=spec.source_url,
            exists=False,
            sha256=None,
            pdb_entries=0,
            t_id_entries=0,
            h_id_entries=0,
            non_th_entries=0,
            domain_like_entries=0,
            oligomer_like_entries=0,
            variant_like_entries=0,
            examples=[],
            non_th_examples=[],
        )

    with tarfile.open(archive_path, "r:gz") as handle:
        names = [
            member.name
            for member in handle.getmembers()
            if member.isfile() and member.name.lower().endswith(".pdb")
        ]
    ids = [_target_id(name) for name in names]

    t_ids = [token for token in ids if re.match(r"^[Tt]\d", token)]
    h_ids = [token for token in ids if re.match(r"^[Hh]\d", token)]
    non_th = [token for token in ids if not re.match(r"^[TtHh]\d", token)]
    domain_like = [token for token in ids if "-D" in token]
    oligomer_like = [token for token in ids if token.endswith("o")]
    variant_like = [token for token in ids if re.search(r"v\d+$", token, re.IGNORECASE)]

    return ArchiveAudit(
        casp=spec.casp,
        label=spec.label,
        local_path=str(archive_path),
        source_url=spec.source_url,
        exists=True,
        sha256=_sha256(archive_path),
        pdb_entries=len(ids),
        t_id_entries=len(t_ids),
        h_id_entries=len(h_ids),
        non_th_entries=len(non_th),
        domain_like_entries=len(domain_like),
        oligomer_like_entries=len(oligomer_like),
        variant_like_entries=len(variant_like),
        examples=ids[:8],
        non_th_examples=non_th[:8],
    )


def _write_markdown(path: Path, audits: list[ArchiveAudit]) -> None:
    lines: list[str] = []
    lines.append("# CASP Archive Audit")
    lines.append("")
    lines.append("| CASP | Label | Exists | PDB Entries | T IDs | H IDs | Non T/H | Domain-like (`-D`) | Oligomer-like (`*o`) | Variant-like (`*vN`) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for audit in audits:
        lines.append(
            f"| {audit.casp} | {audit.label} | "
            f"{'yes' if audit.exists else 'no'} | {audit.pdb_entries} | {audit.t_id_entries} | {audit.h_id_entries} | "
            f"{audit.non_th_entries} | {audit.domain_like_entries} | {audit.oligomer_like_entries} | {audit.variant_like_entries} |"
        )

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    for audit in audits:
        lines.append(f"### {audit.casp} / {audit.label}")
        lines.append(f"- Local archive: `{audit.local_path}`")
        lines.append(f"- Source URL: `{audit.source_url}`")
        if not audit.exists:
            lines.append("- Status: missing locally")
            lines.append("")
            continue
        lines.append(f"- SHA256: `{audit.sha256}`")
        lines.append(f"- Example IDs: `{', '.join(audit.examples)}`")
        if audit.non_th_examples:
            lines.append(f"- Non T/H examples: `{', '.join(audit.non_th_examples)}`")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
        help="Project root containing external/ and outputs/ directories.",
    )
    parser.add_argument(
        "--json-out",
        default="outputs/reports/casp_archive_audit.json",
        help="JSON report output path (relative to project root).",
    )
    parser.add_argument(
        "--md-out",
        default="outputs/reports/casp_archive_audit.md",
        help="Markdown report output path (relative to project root).",
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    audits = [audit_archive(spec, root) for spec in ARCHIVES]

    json_path = root / args.json_out
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps([asdict(item) for item in audits], indent=2),
        encoding="utf-8",
    )

    _write_markdown(root / args.md_out, audits)
    print(f"Wrote JSON: {json_path}")
    print(f"Wrote Markdown: {root / args.md_out}")


if __name__ == "__main__":
    main()
