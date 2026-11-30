from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    outputs: Path
    phase1: Path
    phase2: Path
    phase3: Path
    phase5: Path
    mmseqs: Path
    pdb_structures: Path
    predicted_structures: Path
    dssp_pdb: Path
    dssp_af2: Path
    pairwise_reports: Path
    reports: Path
    assembly_hits_json: Path
    candidates_tsv: Path
    candidates_fasta: Path
    candidate_errors_json: Path
    nonredundant_tsv: Path
    nonredundant_fasta: Path
    clusters_tsv: Path
    pdb_manifest_tsv: Path
    prediction_manifest_tsv: Path
    dssp_pdb_manifest_tsv: Path
    dssp_af2_manifest_tsv: Path
    pairwise_metrics_tsv: Path
    class_metrics_tsv: Path
    confusion_counts_tsv: Path
    confusion_heatmap_png: Path
    metrics_json: Path
    boundary_report_json: Path
    sov_by_target_tsv: Path

    def ensure(self) -> None:
        for directory in (
            self.outputs,
            self.phase1,
            self.phase2,
            self.phase3,
            self.phase5,
            self.mmseqs,
            self.pdb_structures,
            self.predicted_structures,
            self.dssp_pdb,
            self.dssp_af2,
            self.pairwise_reports,
            self.reports,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def build_paths(project_root: str | Path) -> ProjectPaths:
    root = Path(project_root).resolve()
    outputs = root / "outputs"
    phase1 = outputs / "phase1"
    phase2 = outputs / "phase2"
    phase3 = outputs / "phase3"
    phase5 = outputs / "phase5"
    mmseqs = phase1 / "mmseqs"
    pdb_structures = phase2 / "pdb_structures"
    predicted_structures = phase2 / "predicted_structures"
    dssp_pdb = phase3 / "dssp_pdb"
    dssp_af2 = phase3 / "dssp_af2"
    pairwise_reports = phase5 / "pairwise"
    reports = phase5 / "reports"
    return ProjectPaths(
        root=root,
        outputs=outputs,
        phase1=phase1,
        phase2=phase2,
        phase3=phase3,
        phase5=phase5,
        mmseqs=mmseqs,
        pdb_structures=pdb_structures,
        predicted_structures=predicted_structures,
        dssp_pdb=dssp_pdb,
        dssp_af2=dssp_af2,
        pairwise_reports=pairwise_reports,
        reports=reports,
        assembly_hits_json=phase1 / "assembly_hits.json",
        candidates_tsv=phase1 / "candidate_targets.tsv",
        candidates_fasta=phase1 / "candidate_targets.fasta",
        candidate_errors_json=phase1 / "candidate_errors.json",
        nonredundant_tsv=phase1 / "nonredundant_targets.tsv",
        nonredundant_fasta=phase1 / "nonredundant_targets.fasta",
        clusters_tsv=phase1 / "cluster_membership.tsv",
        pdb_manifest_tsv=phase2 / "pdb_manifest.tsv",
        prediction_manifest_tsv=phase2 / "prediction_manifest.tsv",
        dssp_pdb_manifest_tsv=phase3 / "dssp_pdb_manifest.tsv",
        dssp_af2_manifest_tsv=phase3 / "dssp_af2_manifest.tsv",
        pairwise_metrics_tsv=reports / "pairwise_metrics.tsv",
        class_metrics_tsv=reports / "class_metrics.tsv",
        confusion_counts_tsv=reports / "confusion_counts.tsv",
        confusion_heatmap_png=reports / "confusion_matrix.png",
        metrics_json=reports / "metrics.json",
        boundary_report_json=reports / "boundary_report.json",
        sov_by_target_tsv=reports / "sov_by_target.tsv",
    )

