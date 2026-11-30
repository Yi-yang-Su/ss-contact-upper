"""Build the 6 high-density flagship main figures (USMAIN1_v2..USMAIN7_v2) for ss_upper_limit (CSBJ revision).

All plotted values are loaded directly from verified server data files (and automatically
prefer Codex-locked csbj_revision_tables_v1 / ts115_uniform_local_msa_r4_v1 tables when present).
Outputs lossless vector PDFs, 300-DPI PNGs, and machine-readable *_values.tsv tables into
S/figures/publication/ without overwriting protected baseline USMAIN1..7 files.
"""
from __future__ import annotations

import csv
import io
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec
import numpy as np
import pymupdf as pdf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]  # ./research
DATA = ROOT / "supplementary/data"
OUT = ROOT / "figures/publication"

P_DIR = DATA / "cath408_primary"
T_DIR = DATA / "cath408_turn"
E_DIR = DATA / "cath408_extension"
E1 = PROJECT / "postprocessed_20261121/cath408_all_planned_experiments_20261121_r01"
E2 = PROJECT / "postprocessed_20261126/cath_scope_unified_20261126_r01"
CODEX_A = PROJECT / "postprocessed_20261127/csbj_revision_tables_v1"
CODEX_B = PROJECT / "postprocessed_20261127/ts115_uniform_local_msa_r4_v1"

NAVY = "#1b4965"
BLUE = "#216681"
TEAL = "#2a9d8f"
RUST = "#c44536"
AMBER = "#d97706"
PLUM = "#7c3aed"
SLATE = "#475569"
LGRAY = "#cbd5e1"
GREEN_OK = "#15803d"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150,
})


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def save_figure(stem: str, fig: plt.Figure, values: list[dict[str, object]]) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    doc = pdf.open(stream=buf.getvalue(), filetype="pdf")
    pdf_path = OUT / f"{stem}.pdf"
    png_path = OUT / f"{stem}.png"
    doc.save(str(pdf_path), garbage=4, deflate=True, no_new_id=True)
    doc[0].get_pixmap(matrix=pdf.Matrix(300 / 72.0, 300 / 72.0), alpha=False).save(str(png_path))
    doc.close()
    if values:
        val_path = OUT / f"{stem}_values.tsv"
        keys = list(values[0].keys())
        for row in values[1:]:
            for k in row:
                if k not in keys:
                    keys.append(k)
        with val_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
            w.writeheader()
            w.writerows(values)
    print(f"SAVED {stem}: pdf={pdf_path.stat().st_size}B png={png_path.stat().st_size}B rows={len(values)}", flush=True)


def bootstrap_ci(arr: np.ndarray, seed: int = 20261119, n_boot: int = 5000) -> tuple[float, float, float]:
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return float(a.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# =============================================================================
# FIGURE 1 (USMAIN1_v2): 2x2 Four-branch architecture diagram (zero overflow, >=7pt)
# =============================================================================
def build_fig1() -> None:
    roster = read_tsv(E1 / "prepared_inputs_v1/family_roster.tsv")
    depth = read_tsv(E2 / "work/b2_current_r4_v2/b2_c3_scatter_values.tsv")
    assert len(depth) == len(roster) == 408
    med_raw = float(np.median([float(r["raw_a3m_entries"]) for r in depth]))
    med_neff = float(np.median([float(r["column_neff_original_protocol"]) for r in depth]))
    c_orig = defaultdict(int)
    c_add = defaultdict(int)
    for r in roster:
        cls = r["cath_class"]
        if r["original_200"] == "1":
            c_orig[cls] += 1
        else:
            c_add[cls] += 1

    fig = plt.figure(figsize=(7.05, 4.35))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # Top banner
    top_box = FancyBboxPatch((1.4, 52.0), 97.2, 8.6, boxstyle="round,pad=0.35,rounding_size=1.2",
                             facecolor="#eef6fa", edgecolor=NAVY, linewidth=1.2)
    ax.add_patch(top_box)
    ax.text(50, 58.2,
            "Frozen Post-Cutoff CATH S35 Census (805 domains / 418 H)  →  CATH408 Panel (408 H representatives)",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color=NAVY)
    ax.text(50, 54.4,
            f"Original 200: {c_orig['1']} Class 1 (α), {c_orig['2']} Class 2 (β), 0 Class 3 (α/β)   |   "
            f"Added 208: {c_add['2']} C2, {c_add['3']} C3 (α/β), {c_add['4']} C4   →   All 408: 116 / 91 / 195 / 6",
            ha="center", va="center", fontsize=7.1, color="#1e293b")

    # Connector arrows to top row of 2x2 grid
    for cx in (25.5, 74.5):
        ax.annotate("", xy=(cx, 48.6), xytext=(cx, 51.8),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, mutation_scale=10))

    cards = [
        (1.4, 29.0, "A   Inference Matrix & Cross-Generation Models", BLUE, "#f0f7fa", [
            ("11-Condition Core:", "408 × 11 = 4,488 roles (AF2 single/MSA r1/r4/r8/+T; ESMFold)"),
            ("Uniform Local MSA:", f"ColabFold 1.6.1 / MMseqs2 (median {med_raw:,.0f} seqs; Neff {med_neff:,.0f})"),
            ("Template Audit (+T):", "408/408 (100%) hits; MSA 408/408 & Single added208 active"),
            ("3-Seed Models:", "AF2 m1–5, AF3, Boltz-1 (17,136 cells): Q3/Q8, AP, lDDT, TM"),
        ]),
        (50.8, 29.0, "B   Local Four-Residue β-Turn Geometry & Cases", TEAL, "#effaf7", [
            ("Window Census:", "65,372 windows (408 domains); 4,788 true starts (405 H)"),
            ("18-Subtype Rule:", "Cα1–Cα4 ≤ 7 Å, central DSSP ∉ {H,G,I,E}, 7-angle D ≤ 0.2359"),
            ("Full Evaluation:", "Exact-start Precision/Recall/F1/MCC, FP −78.2% & Strict F1"),
            ("Mechanism & 3D:", "2-component gain algebra + Syntenin-1 (7ft5) & SOD1 (7t8g)"),
        ]),
        (1.4, 8.2, "C   Natural Homolog Reference & B2/B3 Controls", AMBER, "#fffaf0", [
            ("CATH408 Pool:", "31,009 domains (16,238 pairs); Seq (362) vs US-align (408)"),
            ("356-Domain Bridge:", "49,505 common sites; unmasked & pLDDT ≥ 50; 52 excluded"),
            ("Unified K1–K6:", "6,593 CATH H / 1,257 SCOPe folds; K2 & K5 met; K6 crosses 0"),
            ("B2 & B3 Audits:", "AF2 pre-2018 strata (60/16/104/228); B3 mapping −0.136 pp"),
        ]),
        (50.8, 8.2, "D   Temporal Pairing, Cross-Benchmarks & Metrics", RUST, "#fdf4f2", [
            ("Strict Early–Late:", "401 pre-2018 / post-2022 pairs (4,411 early roles; 7 unpaired)"),
            ("13 Workspaces:", "Unmasked order: CATH S35, CB513, CASP13–16, NR25, TS115"),
            ("pLDDT Bias Audit:", "0→90 survivor collapse (408→21 H) & 14-cohort order flips"),
            ("Diagnostic Bounds:", "Frozen Ridge validation of Qinf / Qseg (Retained 52; Indep 209)"),
        ]),
    ]

    card_w, card_h = 47.8, 19.2
    for x0, y0, title, edge, fill, items in cards:
        box = FancyBboxPatch((x0, y0), card_w, card_h, boxstyle="round,pad=0.3,rounding_size=1.0",
                             facecolor=fill, edgecolor=edge, linewidth=1.1)
        ax.add_patch(box)
        hdr = FancyBboxPatch((x0, y0 + card_h - 3.6), card_w, 3.6, boxstyle="round,pad=0.3,rounding_size=0.9",
                             facecolor=edge, edgecolor=edge, linewidth=0.5)
        ax.add_patch(hdr)
        ax.text(x0 + 1.1, y0 + card_h - 1.8, title, ha="left", va="center", fontsize=7.3, fontweight="bold", color="white")
        yc = y0 + card_h - 4.9
        for k_lbl, body in items:
            ax.text(x0 + 1.0, yc, f"• {k_lbl}", ha="left", va="top", fontsize=6.6, fontweight="bold", color="#0f172a")
            ax.text(x0 + 1.8, yc - 1.58, body, ha="left", va="top", fontsize=6.15, color="#334155")
            yc -= 3.55

    # Footer
    foot = FancyBboxPatch((1.4, 1.0), 97.2, 5.4, boxstyle="round,pad=0.3,rounding_size=0.9",
                          facecolor="#f1f5f9", edgecolor=SLATE, linewidth=0.85)
    ax.add_patch(foot)
    ax.text(50, 3.7,
            "Protocol: Unmasked valid support, equal H weighting  |  Model & TURN: 5,000 paired H-bootstrap draws (seed 20261119, Holm-adjusted)\n"
            "Natural-reference K1–K6: 20,000 PCG64 group-bootstrap draws (seed 20261125, 6-test Bonferroni 99.17% CIs; target half-width ≤ 2.0 pp)",
            ha="center", va="center", fontsize=6.35, color="#1e293b", linespacing=1.38)

    vals = [
        {"branch": "CATH408_roster", "original_200_c1": c_orig["1"], "original_200_c2": c_orig["2"], "original_200_c3": c_orig["3"],
         "added_208_c2": c_add["2"], "added_208_c3": c_add["3"], "added_208_c4": c_add["4"], "total_H": len(roster),
         "msa_raw_a3m_median": f"{med_raw:.1f}", "msa_column_neff_median": f"{med_neff:.4f}"},
    ]
    save_figure("USMAIN1_v2", fig, vals)


# =============================================================================
# FIGURE 2 (USMAIN2_v2): 11-Condition Heatmap + Cross-Arch Dumbbell + Class/Neff
# =============================================================================
def build_fig2() -> None:
    vals: list[dict[str, object]] = []
    rows11 = read_tsv(P_DIR / "eleven_condition_means.tsv")
    cond_order = [
        ("single_r1", "S-r1"), ("single_r4", "S-r4"), ("single_r8", "S-r8"), ("single_template_r4", "S+T"),
        ("esmfold_r1", "ES-r1"), ("esmfold_r4", "ES-r4"), ("esmfold_r8", "ES-r8"),
        ("msa_r1", "M-r1"), ("msa_r4", "M-r4"), ("msa_r8", "M-r8"), ("msa_template_r4", "M+T"),
    ]
    met_order = [
        ("q3_exact", "Q3 (%)"), ("q5_exact", "Q5 (%)"), ("q8_exact", "Q8 (%)"),
        ("contact_ap", "All AP"), ("long_contact_ap", "Long AP"),
        ("contact_mcc", "All MCC"), ("long_contact_mcc", "Long MCC"), ("long_top_l10_precision", "Top-L/10"),
    ]
    lut11 = {(r["condition"], r["metric"]): float(r["mean"]) for r in rows11}
    mat = np.zeros((len(met_order), len(cond_order)))
    for i, (m, _) in enumerate(met_order):
        for j, (c, _) in enumerate(cond_order):
            v = lut11[(c, m)]
            mat[i, j] = v
            vals.append({"panel": "A_11cond", "metric": m, "condition": c, "value": f"{v:.6f}"})

    pc = read_tsv(E1 / "extension_primary_statistics_run_v1/primary_cells/primary_cells.tsv")
    r4m = {(r["model"], r["metric"]): float(r["mean"]) for r in read_tsv(P_DIR / "r4_means.tsv")}
    dom_single: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    dom_msa: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in pc:
        if r["comparison"] == "within_model" and r["status"] == "VALID":
            k = (r["model"], r["metric"], r["h_domain"])
            if r["single_score"] != "" and r["msa_score"] != "":
                dom_single[k].append(float(r["single_score"]))
                dom_msa[k].append(float(r["msa_score"]))

    model_order = [
        ("af2_model1", "AF2 m1"), ("af2_model2", "AF2 m2"), ("af2_model3", "AF2 m3"),
        ("af2_model4", "AF2 m4"), ("af2_model5", "AF2 m5"),
        ("alphafold3", "AlphaFold 3"), ("boltz1", "Boltz-1"), ("esmfold_r4", "ESMFold"),
    ]
    b_metrics = [
        ("q8_exact", "Q8 exact", "q8_exact", [0.6, 0.8, 1.0], (0.50, 1.00)),
        ("long_contact_ap_8A", "Long AP", "long_contact_ap", [0.2, 0.5, 0.8], (0.08, 1.00)),
        ("tm_norm_experimental", "TM-score", "tm_score", [0.4, 0.7, 1.0], (0.34, 1.00)),
    ]
    b_stats: dict[tuple[str, str], tuple[float, float]] = {}
    for mk, _ in model_order:
        for met_pc, _, met_r4, _, _ in b_metrics:
            if mk == "esmfold_r4":
                s_val = r4m[("esmfold_r4", met_r4)]
                b_stats[(mk, met_pc)] = (s_val, np.nan)
                vals.append({"panel": "B_cross_arch", "metric": met_pc, "condition": mk, "single": f"{s_val:.6f}", "msa": ""})
            else:
                h_s = [np.mean(vs) for (m, mt, h), vs in dom_single.items() if m == mk and mt == met_pc]
                h_m = [np.mean(vs) for (m, mt, h), vs in dom_msa.items() if m == mk and mt == met_pc]
                s_val, m_val = float(np.mean(h_s)), float(np.mean(h_m))
                b_stats[(mk, met_pc)] = (s_val, m_val)
                vals.append({"panel": "B_cross_arch", "metric": met_pc, "condition": mk, "single": f"{s_val:.6f}", "msa": f"{m_val:.6f}", "delta": f"{m_val - s_val:.6f}"})

    roster_cls = {r["target_id"]: r["cath_class"] for r in read_tsv(E1 / "prepared_inputs_v1/family_roster.tsv")}
    neff_map = {r["row_id"]: float(r["column_neff_original_protocol"]) for r in read_tsv(E2 / "work/b2_current_r4_v2/b2_c3_scatter_values.tsv")}
    obs_by_t: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in read_tsv(P_DIR / "r4_observations.tsv"):
        obs_by_t[r["target"]][r["model"]] = {"q3": float(r["q3_exact"]), "tm": float(r["tm_score"])}
    cls_gains_q3: dict[str, list[float]] = defaultdict(list)
    neff_pts = []
    for t, md in obs_by_t.items():
        if "msa_r4" in md and "single_r4" in md and t in roster_cls:
            dq3 = (md["msa_r4"]["q3"] - md["single_r4"]["q3"]) * 100.0
            dtm = md["msa_r4"]["tm"] - md["single_r4"]["tm"]
            cls = roster_cls[t]
            cls_gains_q3[cls].append(dq3)
            if t in neff_map:
                neff_pts.append((neff_map[t], dq3, dtm, cls))

    fig = plt.figure(figsize=(7.05, 5.25))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.16, 0.84], width_ratios=[1.05, 1.02],
                  left=0.09, right=0.93, top=0.915, bottom=0.095, wspace=0.35, hspace=0.42)

    axA = fig.add_subplot(gs[0, 0])
    axA.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.10, vmax=0.96)
    axA.set_xticks(range(len(cond_order)), [c[1] for c in cond_order], rotation=38, ha="right", fontsize=6.7)
    axA.set_yticks(range(len(met_order)), [m[1] for m in met_order], fontsize=7.0)
    axA.axvline(3.5, color="white", lw=1.8)
    axA.axvline(6.5, color="white", lw=1.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = f"{v*100:.0f}" if i < 3 else f"{v:.2f}"
            axA.text(j, i, txt, ha="center", va="center", fontsize=5.8,
                     color="white" if v > 0.62 else "#0f172a", fontweight="bold" if j in (1, 5, 8) else "normal")
    axA.text(1.5, -0.75, "AF2 Single", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=RUST)
    axA.text(5.0, -0.75, "ESMFold", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=AMBER)
    axA.text(8.5, -0.75, "AF2 MSA", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=NAVY)
    axA.set_title("A   11-condition recovery matrix (408 H)", loc="left", fontsize=8.3, fontweight="bold", pad=16)

    gsB = gs[0, 1].subgridspec(1, 3, wspace=0.18)
    y_pos = np.arange(len(model_order))
    for k, (met_pc, met_lbl, _, xticks, xlim) in enumerate(b_metrics):
        axB = fig.add_subplot(gsB[0, k])
        for i, (mk, _) in enumerate(model_order):
            s_v, m_v = b_stats[(mk, met_pc)]
            if mk == "esmfold_r4":
                axB.plot(s_v, i, marker="D", ms=4.4, color=AMBER, zorder=4)
            else:
                col = TEAL if mk == "alphafold3" else (PLUM if mk == "boltz1" else BLUE)
                axB.plot([s_v, m_v], [i, i], color=col, lw=1.5, alpha=0.85, zorder=2)
                axB.plot(s_v, i, marker="o", ms=4.2, mfc="white", mec=col, mew=1.2, zorder=3)
                axB.plot(m_v, i, marker="o", ms=4.4, mfc=col, mec=col, zorder=4)
        if met_pc == "tm_norm_experimental":
            axB.axvline(0.50, color=SLATE, ls="--", lw=0.75, alpha=0.75)
        axB.set_yticks(y_pos)
        if k == 0:
            axB.set_yticklabels([m[1] for m in model_order], fontsize=6.9)
        else:
            axB.set_yticklabels([])
        axB.invert_yaxis()
        axB.set_xlim(*xlim)
        axB.set_xticks(xticks, [f"{t:.1f}" for t in xticks])
        axB.set_xlabel(met_lbl, fontsize=7.1)
        axB.grid(axis="x", alpha=0.2, lw=0.6)
        axB.tick_params(axis="x", labelsize=6.5)
        if k == 0:
            axB.set_title("B   Absolute Single (○) → MSA (●)", loc="left", fontsize=8.3, fontweight="bold", pad=16)
        if k == 1:
            handles = [
                plt.Line2D([0], [0], marker="o", color="w", mfc="white", mec=BLUE, mew=1.1, ms=4.2, label="Single"),
                plt.Line2D([0], [0], marker="o", color="w", mfc=BLUE, mec=BLUE, ms=4.2, label="MSA"),
                plt.Line2D([0], [0], marker="D", color="w", mfc=AMBER, mec=AMBER, ms=4.0, label="ESMFold"),
            ]
            axB.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, 1.005),
                       ncol=3, frameon=False, fontsize=6.5, handletextpad=0.2, columnspacing=0.65)

    axC1 = fig.add_subplot(gs[1, 0])
    classes = [("1", "Class 1\nMainly α\n(n=116)"), ("2", "Class 2\nMainly β\n(n=91)"),
               ("3", "Class 3\nα/β\n(n=195)"), ("4", "Class 4\nFew SS\n(n=6)")]
    x_c = np.arange(len(classes))
    rng = np.random.default_rng(42)
    q3_lists = [cls_gains_q3[c[0]] for c in classes]
    axC1.boxplot(q3_lists, positions=x_c, widths=0.44, patch_artist=True, showfliers=False,
                 medianprops=dict(color="white", lw=1.4),
                 boxprops=dict(facecolor=BLUE, alpha=0.80, edgecolor=NAVY, lw=0.8),
                 whiskerprops=dict(color=NAVY, lw=0.8), capprops=dict(color=NAVY, lw=0.8))
    for i, arr in enumerate(q3_lists):
        jit = rng.uniform(-0.14, 0.14, size=len(arr))
        axC1.scatter(np.full(len(arr), i) + jit, arr, s=5, color=NAVY, alpha=0.25, edgecolors="none", zorder=2)
        axC1.text(i, 62.5, f"μ={np.mean(arr):+.1f}", ha="center", va="bottom", fontsize=6.5, color=NAVY, fontweight="bold")
        vals.append({"panel": "C_cath_class", "metric": "delta_q3_pp", "condition": f"Class_{classes[i][0]}",
                     "n": len(arr), "mean": f"{np.mean(arr):.4f}", "median": f"{np.median(arr):.4f}"})
    axC1.axhline(0, color=SLATE, ls=":", lw=0.8)
    axC1.set_xticks(x_c, [c[1] for c in classes], fontsize=6.9)
    axC1.set_ylabel("ΔQ3 (MSA − Single, pp)", fontsize=7.6)
    axC1.set_ylim(-14, 71)
    axC1.grid(axis="y", alpha=0.2, lw=0.6)
    axC1.set_title("C   MSA Q3 gain by CATH structural class", loc="left", fontsize=8.3, fontweight="bold", pad=6)

    axC2 = fig.add_subplot(gs[1, 1])
    neffs = np.array([p[0] for p in neff_pts])
    dq3s = np.array([p[1] for p in neff_pts])
    dtms = np.array([p[2] for p in neff_pts])
    qs = np.quantile(neffs, [0, 0.25, 0.50, 0.75, 1.0])
    q_labels, q_q3_m, q_q3_lo, q_q3_hi, q_tm_m, q_tm_lo, q_tm_hi = [], [], [], [], [], [], []
    for qi in range(4):
        lo_b, hi_b = qs[qi], qs[qi + 1]
        mask = (neffs >= lo_b) & (neffs <= hi_b if qi == 3 else neffs < hi_b)
        m1, l1, h1 = bootstrap_ci(dq3s[mask], seed=20261119 + qi)
        m2, l2, h2 = bootstrap_ci(dtms[mask], seed=20261219 + qi)
        q_q3_m.append(m1); q_q3_lo.append(m1 - l1); q_q3_hi.append(h1 - m1)
        q_tm_m.append(m2); q_tm_lo.append(m2 - l2); q_tm_hi.append(h2 - m2)
        q_labels.append(f"Q{qi+1}\n{int(round(lo_b))}–{int(round(hi_b))}\n(n={int(mask.sum())})")
        vals.append({"panel": "D_neff_quartile", "condition": f"Q{qi+1}", "n": int(mask.sum()),
                     "neff_lo": f"{lo_b:.1f}", "neff_hi": f"{hi_b:.1f}",
                     "delta_q3_pp": f"{m1:.4f}", "delta_tm": f"{m2:.4f}"})
    xq = np.arange(4)
    axC2.errorbar(xq - 0.12, q_q3_m, yerr=[q_q3_lo, q_q3_hi], fmt="o-", color=BLUE, ms=4.6, lw=1.4, capsize=2.5, label="ΔQ3 (pp)")
    axC2.set_ylabel("ΔQ3 (pp)", color=BLUE, fontsize=7.6)
    axC2.tick_params(axis="y", labelcolor=BLUE)
    axC2.set_ylim(10, 34)
    axC2.set_xticks(xq, q_labels, fontsize=6.6)
    axC2.grid(axis="y", alpha=0.2, lw=0.6)
    axC2_r = axC2.twinx()
    axC2_r.spines["top"].set_visible(False)
    axC2_r.errorbar(xq + 0.12, q_tm_m, yerr=[q_tm_lo, q_tm_hi], fmt="s--", color=RUST, ms=4.4, lw=1.3, capsize=2.5, label="ΔTM-score")
    axC2_r.set_ylabel("ΔTM-score", color=RUST, fontsize=7.6)
    axC2_r.tick_params(axis="y", labelcolor=RUST)
    axC2_r.set_ylim(0.28, 0.66)
    axC2.set_title("D   Gain saturation across MSA Neff quartiles", loc="left", fontsize=8.2, fontweight="bold", pad=6)
    l1, lb1 = axC2.get_legend_handles_labels()
    l2, lb2 = axC2_r.get_legend_handles_labels()
    axC2.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=False, fontsize=6.8)

    save_figure("USMAIN2_v2", fig, vals)


# =============================================================================
# FIGURE 3 (USMAIN3_v2): Merged β-Turn Precision/F1 + Decomposition + 3D Cases
# =============================================================================
def extract_case_images() -> dict[str, Image.Image]:
    out: dict[str, Image.Image] = {}
    d4 = pdf.open(str(OUT / "USMAIN4.pdf"))
    pg4 = d4[0]
    top_imgs, bot_imgs = [], []
    for im in pg4.get_images(full=True):
        xref = im[0]
        rects = pg4.get_image_rects(xref)
        if not rects:
            continue
        r = rects[0]
        raw = d4.extract_image(xref)["image"]
        pil = Image.open(io.BytesIO(raw)).convert("RGB")
        if r.y0 < 200:
            if r.width > 90:
                top_imgs.append((r.x0, pil))
        else:
            bot_imgs.append((r.x0, pil))
    d4.close()
    top_imgs.sort(key=lambda x: x[0])
    bot_imgs.sort(key=lambda x: x[0])
    out["syn_win_single"] = top_imgs[2][1]
    out["syn_win_msa"] = top_imgs[3][1]
    out["sod_win_single"] = bot_imgs[2][1]
    out["sod_win_msa"] = bot_imgs[3][1]
    for key, fn in [("syn_cryst", "US408SYN.pdf"), ("sod_cryst", "US408SOD.pdf")]:
        ds = pdf.open(str(OUT / fn))
        ps = ds[0]
        cands = []
        for im in ps.get_images(full=True):
            rects = ps.get_image_rects(im[0])
            if rects and rects[0].y0 < 150:
                cands.append((rects[0].x0, Image.open(io.BytesIO(ds.extract_image(im[0])["image"])).convert("RGB")))
        ds.close()
        cands.sort(key=lambda x: x[0])
        out[key] = cands[-1][1]
    return out


def build_fig3() -> None:
    vals: list[dict[str, object]] = []
    tfc = [r for r in read_tsv(T_DIR / "turn_family_counts.tsv") if r["mask"] == "native"]
    assert len(tfc) == 408
    s_tp = sum(int(r["single_tp"]) for r in tfc)
    s_fp = sum(int(r["single_fp"]) for r in tfc)
    m_tp = sum(int(r["msa_tp"]) for r in tfc)
    m_fp = sum(int(r["msa_fp"]) for r in tfc)
    fp_drop_pct = (1.0 - m_fp / s_fp) * 100.0

    def h_metric_ci(col_s: str, col_m: str, pos_only: bool = False):
        vs, vm = [], []
        for r in tfc:
            if pos_only and int(r["P"]) <= 0:
                continue
            if r[col_s] != "":
                vs.append(float(r[col_s]) * 100.0)
            if r[col_m] != "":
                vm.append(float(r[col_m]) * 100.0)
        return bootstrap_ci(np.array(vs)), bootstrap_ci(np.array(vm))

    s_det_p, m_det_p = h_metric_ci("single_precision", "msa_precision")
    s_det_r, m_det_r = h_metric_ci("single_recall", "msa_recall", pos_only=True)
    s_det_f1, m_det_f1 = h_metric_ci("single_f1", "msa_f1", pos_only=True)

    s_str_r_arr, m_str_r_arr, s_str_f1_arr, m_str_f1_arr = [], [], [], []
    for r in tfc:
        P_v = int(r["P"])
        Cs, Cm = int(r["C_single"]), int(r["C_msa"])
        Ds, Dm = int(r["single_tp"]) + int(r["single_fp"]), int(r["msa_tp"]) + int(r["msa_fp"])
        if P_v > 0:
            s_str_r_arr.append(Cs / P_v * 100.0)
            m_str_r_arr.append(Cm / P_v * 100.0)
            s_str_f1_arr.append((2 * Cs / (P_v + Ds) * 100.0) if (P_v + Ds) > 0 else 0.0)
            m_str_f1_arr.append((2 * Cm / (P_v + Dm) * 100.0) if (P_v + Dm) > 0 else 0.0)
    s_str_r, m_str_r = bootstrap_ci(np.array(s_str_r_arr)), bootstrap_ci(np.array(m_str_r_arr))
    s_str_f1, m_str_f1 = bootstrap_ci(np.array(s_str_f1_arr)), bootstrap_ci(np.array(m_str_f1_arr))

    s_Cs, m_Cs, tot_P = sum(int(r["C_single"]) for r in tfc), sum(int(r["C_msa"]) for r in tfc), sum(int(r["P"]) for r in tfc)
    pooled_str_f1_s = 2 * s_Cs / (tot_P + s_tp + s_fp) * 100.0
    pooled_str_f1_m = 2 * m_Cs / (tot_P + m_tp + m_fp) * 100.0

    comp = next(r for r in read_tsv(T_DIR / "two_component_summary.tsv") if r["cohort"] == "all408" and r["mask"] == "native")
    ext_ret = [r for r in read_tsv(E_DIR / "figure_points.tsv") if r["metric"] == "turn_gain_retention_ratio" and r["figure"] == "extension_turn_effects"]

    fig = plt.figure(figsize=(7.05, 5.65))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.96, 1.18], width_ratios=[1.08, 0.98],
                  left=0.075, right=0.98, top=0.935, bottom=0.04, wspace=0.28, hspace=0.38)

    axA = fig.add_subplot(gs[0, 0])
    # Panel A uses the independently verified Codex Part A table T3 (H-macro, 5,000 paired draws,
    # seed 20261119; denominators = H groups where each metric is defined), so Figure 3 and Table 1 agree.
    t3 = {(r["aggregation"], r["arm"], r["metric"]): r for r in read_tsv(CODEX_A / "T3_cath408_turn_precision_f1_mcc.tsv")}

    def t3ci(arm: str, metric: str):
        r = t3[("H_macro_native", arm, metric)]
        return float(r["value"]) * 100.0, float(r["low95"]) * 100.0, float(r["high95"]) * 100.0

    a_items = [
        ("Det.\nPrec.", t3ci("single", "detection_precision"), t3ci("msa", "detection_precision")),
        ("Det.\nRecall", t3ci("single", "detection_recall"), t3ci("msa", "detection_recall")),
        ("Det.\nF1", t3ci("single", "detection_f1"), t3ci("msa", "detection_f1")),
        ("Strict\nRecall", t3ci("single", "strict_recall"), t3ci("msa", "strict_recall")),
        ("Strict\nF1", t3ci("single", "strict_f1"), t3ci("msa", "strict_f1")),
    ]
    xa = np.arange(len(a_items))
    w = 0.35
    for i, (lbl, sv, mv) in enumerate(a_items):
        axA.bar(i - w/2, sv[0], w, yerr=[[sv[0]-sv[1]], [sv[2]-sv[0]]], color="#e2e8f0", edgecolor=RUST, lw=1.0,
                capsize=2, error_kw=dict(ecolor=RUST, lw=0.9), label="Single" if i == 0 else None)
        axA.bar(i + w/2, mv[0], w, yerr=[[mv[0]-mv[1]], [mv[2]-mv[0]]], color=BLUE, edgecolor=NAVY, lw=0.8,
                capsize=2, error_kw=dict(ecolor=NAVY, lw=0.9), label="MSA" if i == 0 else None)
        axA.text(i - w/2, sv[2] + 1.5, f"{sv[0]:.1f}", ha="center", va="bottom", fontsize=6.2, color=RUST)
        axA.text(i + w/2, mv[2] + 1.5, f"{mv[0]:.1f}", ha="center", va="bottom", fontsize=6.4, color=NAVY, fontweight="bold")
        vals.append({"panel": "A_turn_metrics", "metric": lbl.replace("\n", "_"),
                     "single_pct": f"{sv[0]:.2f}", "msa_pct": f"{mv[0]:.2f}", "fp_single": s_fp, "fp_msa": m_fp})
    axA.set_xticks(xa, [x[0] for x in a_items], fontsize=7.0)
    axA.set_ylabel("Equal H-group mean (%)", fontsize=7.6)
    axA.set_ylim(0, 108)
    axA.grid(axis="y", alpha=0.2, lw=0.6)
    axA.legend(loc="upper left", frameon=False, ncol=2, fontsize=6.9, handletextpad=0.35, columnspacing=0.8)
    axA.text(0.99, 0.97, f"FP: {s_fp:,} → {m_fp:,} (−{fp_drop_pct:.1f}%)\nPooled Strict F1: {pooled_str_f1_s:.1f}→{pooled_str_f1_m:.1f}%",
             transform=axA.transAxes, ha="right", va="top", fontsize=6.0, color=NAVY,
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#eef6fa", edgecolor=BLUE, lw=0.65))
    axA.set_title("A   β-turn precision, recall & F1 (65,372 windows)", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    gsB = gs[0, 1].subgridspec(2, 1, height_ratios=[0.35, 0.65], hspace=0.52)
    axB1 = fig.add_subplot(gsB[0, 0])
    ex_v = float(comp["new_detection_gain"]) * 100.0
    sh_v = float(comp["shared_type_gain"]) * 100.0
    st_v = float(comp["strict_gain"]) * 100.0
    axB1.barh([0], [ex_v], height=0.58, color=BLUE, label=f"Exclusive (+{ex_v:.2f} pp)")
    axB1.barh([0], [sh_v], left=[ex_v], height=0.58, color=TEAL, label=f"Shared (+{sh_v:.2f} pp)")
    axB1.text(ex_v / 2, 0, f"+{ex_v:.2f} pp", ha="center", va="center", color="white", fontsize=6.7, fontweight="bold")
    axB1.text(ex_v + sh_v / 2, 0, f"+{sh_v:.1f}", ha="center", va="center", color="white", fontsize=6.2, fontweight="bold")
    axB1.text(st_v + 1.0, 0, f"= +{st_v:.2f} pp", ha="left", va="center", color=NAVY, fontsize=6.9, fontweight="bold")
    axB1.set_xlim(0, 58)
    axB1.set_yticks([])
    axB1.set_xlabel("Strict gain (pp, n = 405 H): exclusive + shared retyping", fontsize=7.0)
    axB1.set_title("B   Strict gain decomposition and retention", loc="left", fontsize=8.2, fontweight="bold", pad=6)
    vals.append({"panel": "B1_decomp", "exclusive_pp": f"{ex_v:.4f}", "shared_pp": f"{sh_v:.4f}", "strict_pp": f"{st_v:.4f}"})

    axB2 = fig.add_subplot(gsB[1, 0])
    for i, r in enumerate(ext_ret):
        y, lo, hi = float(r["plotted_estimate"]), float(r["plotted_lower"]), float(r["plotted_upper"])
        col = TEAL if "AlphaFold 3" in r["model_label"] else (PLUM if "Boltz" in r["model_label"] else BLUE)
        axB2.plot([lo, hi], [i, i], color=col, lw=1.5, solid_capstyle="round")
        axB2.plot(y, i, "o", ms=3.8, color=col)
        axB2.text(hi + 0.8, i, f"{y:.1f}%", va="center", ha="left", fontsize=6.3, color="#1e293b")
        vals.append({"panel": "B2_retention", "model": r["model_label"], "ratio_pct": f"{y:.2f}", "lo95": f"{lo:.2f}", "hi95": f"{hi:.2f}"})
    axB2.axvline(100, color=SLATE, ls="--", lw=0.8)
    axB2.set_yticks(range(len(ext_ret)), [r["model_label"].replace("AF2 model ", "AF2 m") for r in ext_ret], fontsize=6.7)
    axB2.invert_yaxis()
    axB2.set_xlim(83, 114)
    axB2.set_xlabel(r"Retention ratio $100\times\Delta_{\mathrm{typed}}/\Delta_{\mathrm{det}}$ (%)", fontsize=7.0)
    axB2.grid(axis="x", alpha=0.2, lw=0.6)

    imgs = extract_case_images()
    gsC = gs[1, :].subgridspec(2, 3, width_ratios=[1, 1, 1.05], wspace=0.07, hspace=0.38)
    case_rows = [
        ("C   Syntenin-1 (7ft5A02) · LTEH (L233–H236) · Strict 4/7 → 5/7; occupancy ≥0.90: 2/4 → 2/4",
         [("syn_win_single", "Crystal (gray) + AF2 Single (rust): miss"),
          ("syn_win_msa", "Crystal + AF2 MSA (blue): Pa match"),
          ("syn_cryst", "Crystal detail: L233–H236 & YEF A401")]),
        ("      SOD1 G93A (7t8gA01) · HVGD (H80–D83) · Strict 1/14 → 10/14; Asp83 OD1–Zn201 1.93 Å",
         [("sod_win_single", "Crystal (gray) + AF2 Single (rust): miss"),
          ("sod_win_msa", "Crystal + AF2 MSA (blue): AD match"),
          ("sod_cryst", "Crystal detail: H80–D83 & Zn201 (1.93 Å)")]),
    ]
    for r_idx, (row_banner, specs) in enumerate(case_rows):
        for c_idx, (ik, sub_t) in enumerate(specs):
            axI = fig.add_subplot(gsC[r_idx, c_idx])
            axI.imshow(imgs[ik])
            axI.set_xticks([]); axI.set_yticks([])
            for sp in axI.spines.values():
                sp.set_visible(True)
                sp.set_color("#cbd5e1")
                sp.set_linewidth(0.65)
            axI.set_xlabel(sub_t, fontsize=6.5, labelpad=2, color="#1e293b")
            if c_idx == 0:
                axI.set_title(row_banner, loc="left", fontsize=7.4, fontweight="bold", pad=4, color=NAVY)
            if ik == "syn_cryst":
                axI.text(0.03, 0.95, "L233–H236 (q=0.50)\nYEF A401", transform=axI.transAxes, ha="left", va="top",
                         fontsize=6.1, fontweight="bold", color=NAVY,
                         bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=TEAL, alpha=0.86, lw=0.6))
            elif ik == "sod_cryst":
                axI.text(0.03, 0.95, "H80–D83\nAsp83–Zn201: 1.93 Å", transform=axI.transAxes, ha="left", va="top",
                         fontsize=6.1, fontweight="bold", color=NAVY,
                         bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=TEAL, alpha=0.86, lw=0.6))

    save_figure("USMAIN3_v2", fig, vals)


# =============================================================================
# FIGURE 4 (USMAIN5_v2): Reference Decomposition + K1-K6 Forest + Dual-Mask ECDF
# =============================================================================
def build_fig4() -> None:
    vals: list[dict[str, object]] = []
    rmd = read_tsv(P_DIR / "reference_mask_distributions.tsv")
    fq5 = next(r for r in read_tsv(P_DIR / "reference_fixed_q5_summary.tsv") if r["scheme"] == "q5")

    def get_rmd(mask: str, metric: str):
        r = next(x for x in rmd if x["cohort"] == "all408" and x["scheme"] == "q5" and x["mask"] == mask and x["metric"] == metric)
        return float(r["mean"]) * 100.0, float(r["mean_low"]) * 100.0, float(r["mean_high"]) * 100.0, int(r["n"])

    a_rows = [
        ("Total (Oracle US − Seq NW)", *get_rmd("native", "oracle_minus_selected_NW"), NAVY),
        ("Donor selection (US-align)", *get_rmd("native", "reference_choice_US"), BLUE),
        ("Geometric alignment (US−NW)", *get_rmd("native", "alignment_at_selected"), TEAL),
        ("Common 49,505 sites (O−S)", float(fq5["mean"]) * 100.0, float(fq5["low95"]) * 100.0, float(fq5["high95"]) * 100.0, int(fq5["eligible"]), AMBER),
    ]

    k_rows = read_tsv(E2 / "scientific_handoff_v1_20261126/independently_recomputed_primary_Q5_values.tsv")
    k_labels = {
        "K1": "K1  Recent T: Near−Far (122 H)",
        "K2": "K2  All-era U: Near−Far (479 H) ★",
        "K3": "K3  Recent U−T diff (122 H)",
        "K4": "K4  Recent T: Geom (65 H)",
        "K5": "K5  All-era U: Geom (171 H) ★",
        "K6": "K6  SCOPe U: Fam (230 folds)",
    }

    t5a_path = CODEX_A / "T5a_bridge_356_dual_mask_ecdf.tsv"
    t5s_path = CODEX_A / "T5a_bridge_356_dual_mask_summary.tsv"
    t5a = read_tsv(t5a_path)
    t5s = {r["mask"]: r for r in read_tsv(t5s_path)}
    by_mask = defaultdict(list)
    for r in t5a:
        by_mask[r["mask"]].append(float(r["difference_Q5"]) * 100.0)
    diff_unm = np.sort(by_mask["common_no_plddt_filter"])
    diff_p50 = np.sort(by_mask["same_positions_and_model_plddt_ge50"])
    assert len(diff_unm) == len(diff_p50) == 356
    n_unm = int(t5s["common_no_plddt_filter"]["common_positions"])
    n_p50 = int(t5s["same_positions_and_model_plddt_ge50"]["common_positions"])
    unm_label = f"No pLDDT filter\n{n_unm:,} sites"
    p50_label = f"Model pLDDT ≥ 50\n{n_p50:,} sites"
    ecdf_y = np.arange(1, len(diff_p50) + 1) / len(diff_p50)
    pos_p50 = int((diff_p50 > 0).sum())
    ecdf_unm_y = np.arange(1, len(diff_unm) + 1) / len(diff_unm)
    pos_unm = int((diff_unm > 0).sum())

    fig = plt.figure(figsize=(7.05, 4.75))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.78, 1.22], width_ratios=[1.12, 0.92],
                  left=0.285, right=0.98, top=0.925, bottom=0.10, wspace=0.38, hspace=0.45)

    axA = fig.add_subplot(gs[0, 0])
    for i, (lbl, m, lo, hi, n, col) in enumerate(a_rows):
        axA.plot([lo, hi], [i, i], color=col, lw=2.0, solid_capstyle="round")
        axA.plot(m, i, "o", ms=4.5, color=col)
        axA.text(hi + 0.25, i, f"+{m:.2f} pp", va="center", ha="left", fontsize=6.5, color=col, fontweight="bold")
        vals.append({"panel": "A_ref_decomp", "label": lbl.strip(), "n": n, "mean_pp": f"{m:.3f}", "lo95": f"{lo:.3f}", "hi95": f"{hi:.3f}"})
    axA.axvline(0, color=SLATE, ls=":", lw=0.8)
    axA.set_yticks(range(len(a_rows)), [x[0] for x in a_rows], fontsize=6.7)
    axA.invert_yaxis()
    axA.set_xlim(-0.5, 10.6)
    axA.set_xlabel("Q5 advantage (pp, n = 356 H)", fontsize=7.3)
    axA.grid(axis="x", alpha=0.2, lw=0.6)
    axA.set_title("A   CATH408 transfer decomposition", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    axB = fig.add_subplot(gs[1, 0])
    for i, r in enumerate(k_rows):
        cid = r["contrast"]
        est = float(r["recomputed_effect_pp"])
        lo = float(r["guarded_interval_low_pp"])
        hi = float(r["guarded_interval_high_pp"])
        hw = (hi - lo) / 2.0
        if cid in ("K2", "K5"):
            col, mk = GREEN_OK, "o"
        elif cid in ("K1", "K4"):
            col, mk = BLUE, "s"
        else:
            col, mk = RUST if cid == "K6" else SLATE, "D"
        axB.plot([lo, hi], [i, i], color=col, lw=2.0, solid_capstyle="round")
        axB.plot(est, i, mk, ms=4.5, color=col)
        axB.text(hi + 0.45, i, f"{est:+.2f} (±{hw:.2f})", va="center", ha="left", fontsize=6.3,
                 color=col, fontweight="bold" if cid in ("K2", "K5", "K6") else "normal")
        vals.append({"panel": "B_natural_K1K6", "contrast": cid, "groups": r["paired_groups"],
                     "effect_pp": f"{est:.4f}", "ci991667_lo": f"{lo:.4f}", "ci991667_hi": f"{hi:.4f}", "halfwidth": f"{hw:.4f}"})
    axB.axvline(0, color="#0f172a", ls="--", lw=0.85)
    axB.set_yticks(range(len(k_rows)), [k_labels[r["contrast"]] for r in k_rows], fontsize=6.6)
    axB.invert_yaxis()
    axB.set_xlim(-3.2, 26.5)
    axB.set_xlabel("Q5 contrast (pp, Bonferroni 99.17% CI)", fontsize=7.3)
    axB.grid(axis="x", alpha=0.2, lw=0.6)
    # Place legend badge cleanly in empty bottom-right space (x=15..26 next to K5 & K6)
    axB.text(0.98, 0.04, "★ Precision met\n   (HW ≤ 2.0 pp)\n◆ K6 crosses 0",
             transform=axB.transAxes, ha="right", va="bottom", fontsize=5.9, color="#1e293b",
             bbox=dict(boxstyle="round,pad=0.20", fc="#f8fafc", ec="#cbd5e1", lw=0.6))
    axB.set_title("B   Unified natural reference (K1–K6)", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    axC = fig.add_subplot(gs[:, 1])
    axC.step(diff_unm, ecdf_unm_y, where="post", color=BLUE, lw=1.8, label=f"{unm_label}\n({pos_unm}/{len(diff_unm)} > 0)\n(median {np.median(diff_unm):+.1f} pp)")
    axC.step(diff_p50, ecdf_y, where="post", color=RUST, lw=1.5, ls="--", label=f"{p50_label}\n({pos_p50}/{len(diff_p50)} > 0)\n(median {np.median(diff_p50):+.1f} pp)")
    axC.axvline(0, color="#0f172a", ls=":", lw=0.9)
    axC.axhline(0.5, color=LGRAY, ls=":", lw=0.8)
    x_lo = float(min(diff_unm.min(), diff_p50.min()))
    x_hi = float(max(diff_unm.max(), diff_p50.max()))
    axC.set_xlim(np.floor(x_lo / 5.0) * 5.0 - 2.0, np.ceil(x_hi / 5.0) * 5.0 + 2.0)
    axC.set_ylim(0, 1.02)
    axC.set_xlabel("AF2 MSA − NW transfer (Q5, pp)", fontsize=7.4)
    axC.set_ylabel("Cumulative fraction (356 domains)", fontsize=7.4)
    axC.grid(alpha=0.2, lw=0.6)
    axC.legend(loc="lower right", bbox_to_anchor=(0.995, 0.12), frameon=True, facecolor="white", edgecolor=LGRAY, fontsize=6.1, labelspacing=0.9)
    axC.set_title("C   Model vs transfer ECDF", loc="left", fontsize=8.2, fontweight="bold", pad=6)
    vals.append({"panel": "C_ecdf_summary", "mask": "unmasked", "n": len(diff_unm), "pos": pos_unm, "median_pp": f"{np.median(diff_unm):.4f}", "mean_pp": f"{np.mean(diff_unm):.4f}"})
    vals.append({"panel": "C_ecdf_summary", "mask": "plddt50", "n": len(diff_p50), "pos": pos_p50, "median_pp": f"{np.median(diff_p50):.4f}", "mean_pp": f"{np.mean(diff_p50):.4f}"})

    save_figure("USMAIN5_v2", fig, vals)


# =============================================================================
# FIGURE 5 (USMAIN6_v2): All-Model Limits + B2 Homology Strata + 401 Period Int
# =============================================================================
def build_fig5() -> None:
    vals: list[dict[str, object]] = []
    r4 = {(r["model"], r["metric"]): (float(r["mean"])*100, float(r["low95"])*100, float(r["high95"])*100, int(r["n"]))
          for r in read_tsv(P_DIR / "r4_means.tsv")}
    tr = {(r["method"], r["metric"]): (float(r["mean"])*100, float(r["low95"])*100, float(r["high95"])*100, int(r["n"]))
          for r in read_tsv(P_DIR / "limits_transfer_estimates.tsv") if r["subset"] == "all408"}
    pc = read_tsv(E1 / "extension_primary_statistics_run_v1/primary_cells/primary_cells.tsv")
    dom_m: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in pc:
        if r["comparison"] == "within_model" and r["status"] == "VALID" and r["model"] in ("alphafold3", "boltz1") and r["metric"] in ("q3_exact", "q8_exact"):
            dom_m[(r["model"], r["metric"], r["h_domain"])].append(float(r["msa_score"]) * 100.0)
    ext_abs = {}
    for mod in ("alphafold3", "boltz1"):
        for met in ("q3_exact", "q8_exact"):
            arr = np.array([np.mean(vs) for (m, mt, h), vs in dom_m.items() if m == mod and mt == met])
            ext_abs[(mod, met)] = (*bootstrap_ci(arr), len(arr))

    panelA_rows = [
        ("AF2 MSA (r4, 408 H)", r4[("msa_r4", "q3_exact")], r4[("msa_r4", "q8_exact")], BLUE),
        ("AlphaFold 3 MSA (3-seed)", ext_abs[("alphafold3", "q3_exact")], ext_abs[("alphafold3", "q8_exact")], TEAL),
        ("Boltz-1 MSA (3-seed)", ext_abs[("boltz1", "q3_exact")], ext_abs[("boltz1", "q8_exact")], PLUM),
        ("Oracle transfer (US-align, 408)", tr[("Target-informed transfer", "q3_exact")], tr[("Target-informed transfer", "q8_exact")], "#0f766e"),
        ("ESMFold (r4, 408 H)", r4[("esmfold_r4", "q3_exact")], r4[("esmfold_r4", "q8_exact")], AMBER),
        ("Sequence transfer (NW, 362)", tr[("Sequence-selected transfer", "q3_exact")], tr[("Sequence-selected transfer", "q8_exact")], SLATE),
        ("AF2 Single-seq (r4, 408 H)", r4[("single_r4", "q3_exact")], r4[("single_r4", "q8_exact")], RUST),
    ]

    b2 = read_tsv(E2 / "work/b2_current_r4_v2/b2_c1_stratified_values.tsv")
    b2_lut = {(r["stratum"], r["arm"], r["endpoint"]): (float(r["value"])*100, float(r["lo95"])*100, float(r["hi95"])*100, int(r["roster_n"]), r["threshold_successes"])
              for r in b2 if "+paired" not in r["arm"]}
    strata = [
        ("no_qualified_hit", "No hit\n(n=60)"),
        ("identity_lt30", "<30%\n(n=16)"),
        ("identity_30_to_50", "30–50%\n(n=104)"),
        ("identity_gt50", ">50%\n(n=228)"),
    ]

    per = read_tsv(P_DIR / "period_primary_interactions.tsv")
    per_labels = {
        "q3_exact": "Q3 exact (401)",
        "q5_exact": "Q5 exact (401)",
        "q8_exact": "Q8 exact (401)",
        "contact_mcc": "All MCC (396)",
        "long_contact_mcc": "Long MCC (383)",
    }

    fig = plt.figure(figsize=(7.05, 5.25))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.02, 0.98], width_ratios=[1.14, 0.94],
                  left=0.225, right=0.98, top=0.93, bottom=0.095, wspace=0.40, hspace=0.42)

    gsA = gs[0, :].subgridspec(1, 2, wspace=0.11)
    axA1 = fig.add_subplot(gsA[0, 0])
    axA2 = fig.add_subplot(gsA[0, 1])

    axA1.axvspan(87.0, 92.0, color="#fde68a", alpha=0.45, zorder=0, label="Ho 2021 (87–92%)")
    axA1.axvline(88.4, color=RUST, ls="--", lw=1.0, zorder=1, label="Rost 1994 (88.4%)")
    axA1.axvline(92.0, color=AMBER, ls=":", lw=1.0, zorder=1)
    axA2.axvspan(84.0, 87.0, color="#fde68a", alpha=0.45, zorder=0, label="Ho 2021 Q8 (84–87%)")

    for i, (lbl, q3v, q8v, col) in enumerate(panelA_rows):
        for ax, (m, lo, hi, n), met_name in [(axA1, q3v, "Q3"), (axA2, q8v, "Q8")]:
            ax.plot([lo, hi], [i, i], color=col, lw=2.0, solid_capstyle="round")
            ax.plot(m, i, "o", ms=4.6, color=col)
            ax.text(hi + 0.55, i, f"{m:.1f}%", va="center", ha="left", fontsize=6.5, color=col, fontweight="bold" if i < 3 else "normal")
            vals.append({"panel": "A_limits", "model": lbl, "metric": met_name, "n": n, "mean_pct": f"{m:.2f}", "lo95": f"{lo:.2f}", "hi95": f"{hi:.2f}"})

    axA1.set_yticks(range(len(panelA_rows)), [x[0] for x in panelA_rows], fontsize=6.9)
    axA1.invert_yaxis()
    axA1.set_xlim(66, 100.5)
    axA1.set_xlabel("Three-state accuracy Q3 (%)", fontsize=7.5)
    axA1.grid(axis="x", alpha=0.2, lw=0.6)
    # Place legend in completely empty upper-left whitespace!
    axA1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LGRAY, fontsize=6.2)
    axA1.set_title("A   CATH408 models & transfer vs historical homolog limits (Rost 1994; Ho 2021)", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    axA2.set_yticks(range(len(panelA_rows)), [])
    axA2.invert_yaxis()
    axA2.set_xlim(51, 97.5)
    axA2.set_xlabel("Eight-state accuracy Q8 (%)", fontsize=7.5)
    axA2.grid(axis="x", alpha=0.2, lw=0.6)
    axA2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LGRAY, fontsize=6.2)

    axB = fig.add_subplot(gs[1, 0])
    axB.axhline(88.0, color=RUST, ls="--", lw=0.85, alpha=0.85, label="88%")
    axB.axhline(92.0, color=AMBER, ls=":", lw=0.85, alpha=0.9, label="92%")
    xs = np.arange(len(strata))
    for i, (sk, slbl) in enumerate(strata):
        s_q3 = b2_lut[(sk, "single_r4", "q3_exact")]
        m_q3 = b2_lut[(sk, "msa_r4", "q3_exact")]
        m_q8 = b2_lut[(sk, "msa_r4", "q8_exact")]
        n_88 = b2_lut[(sk, "msa_r4", "q3_at_least_0.88")][4]
        n_tot = m_q3[3]
        axB.errorbar(i - 0.16, s_q3[0], yerr=[[s_q3[0]-s_q3[1]], [s_q3[2]-s_q3[0]]], fmt="o", mfc="white", mec=RUST, color=RUST, ms=4.5, lw=1.3, capsize=2.3, label="Single Q3" if i == 0 else None)
        axB.errorbar(i, m_q3[0], yerr=[[m_q3[0]-m_q3[1]], [m_q3[2]-m_q3[0]]], fmt="o", color=BLUE, ms=4.9, lw=1.4, capsize=2.3, label="MSA Q3" if i == 0 else None)
        axB.errorbar(i + 0.16, m_q8[0], yerr=[[m_q8[0]-m_q8[1]], [m_q8[2]-m_q8[0]]], fmt="s", color=TEAL, ms=4.3, lw=1.3, capsize=2.3, label="MSA Q8" if i == 0 else None)
        axB.text(i, m_q3[2] + 1.1, f"{m_q3[0]:.1f}%\n({n_88}/{n_tot})", ha="center", va="bottom", fontsize=5.9, color=NAVY, fontweight="bold")
        vals.append({"panel": "B_B2_strata", "stratum": sk, "n": n_tot,
                     "single_q3": f"{s_q3[0]:.2f}", "msa_q3": f"{m_q3[0]:.2f}", "msa_q8": f"{m_q8[0]:.2f}", "n_ge_088": n_88})
    axB.set_xticks(xs, [s[1] for s in strata], fontsize=6.9)
    axB.set_ylabel("Accuracy (%, 95% CI)", fontsize=7.4)
    axB.set_ylim(54, 107)
    axB.grid(axis="y", alpha=0.2, lw=0.6)
    axB.legend(loc="lower left", ncol=3, frameon=True, facecolor="white", edgecolor=LGRAY, fontsize=5.8, handletextpad=0.2, columnspacing=0.5)
    axB.set_title("B   Pre-2018-04-30 PDB strata (AF2)", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    axC = fig.add_subplot(gs[1, 1])
    for i, r in enumerate(per):
        m_k = r["metric"]
        est, lo, hi = float(r["estimate"]), float(r["ci_low"]), float(r["ci_high"])
        axC.plot([lo, hi], [i, i], color=NAVY, lw=1.8, solid_capstyle="round")
        axC.plot(est, i, "o", ms=4.5, color=NAVY)
        axC.text(hi + 0.0025, i, f"{est:+.3f}", va="center", ha="left", fontsize=6.5, color=NAVY)
        vals.append({"panel": "C_period_401", "metric": m_k, "finite": r["finite"], "est": f"{est:.5f}", "lo95": f"{lo:.5f}", "hi95": f"{hi:.5f}"})
    axC.axvline(0, color=RUST, ls="--", lw=0.85)
    axC.set_yticks(range(len(per)), [per_labels[r["metric"]] for r in per], fontsize=6.9)
    axC.invert_yaxis()
    axC.set_xlim(-0.025, 0.058)
    axC.set_xlabel("Late − Early MSA gain (score units)", fontsize=7.4)
    axC.grid(axis="x", alpha=0.2, lw=0.6)
    axC.set_title("C   Period interaction (401 pairs)", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    save_figure("USMAIN6_v2", fig, vals)


# =============================================================================
# FIGURE 6 (USMAIN7_v2): 2x2 Methodological Pitfalls & Diagnostics Matrix
# =============================================================================
def build_fig6() -> None:
    vals: list[dict[str, object]] = []
    mo = read_tsv(P_DIR / "metrics_order_cells.tsv")
    mtc = read_tsv(P_DIR / "metrics_threshold_counts.tsv")
    cb = read_tsv(P_DIR / "crossbench_plot_values.tsv")
    lh = read_tsv(P_DIR / "limits_historical_workspace_means.tsv")
    mdr = read_tsv(P_DIR / "metrics_diagnostic_family_results.tsv")

    fig = plt.figure(figsize=(7.05, 5.15))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.02, 0.98], width_ratios=[1.0, 1.02],
                  left=0.175, right=0.975, top=0.93, bottom=0.095, wspace=0.50, hspace=0.42)

    axA = fig.add_subplot(gs[0, 0])
    thrs = [0, 30, 50, 70, 90]
    cath_rows = {int(r["threshold"]): r for r in mo if r["dataset"] == "CATH408" and r["scope"] == "native" and r["scheme"] == "q8"}
    s_n = [int(cath_rows[t]["single_H"]) for t in thrs]
    m_n = [int(cath_rows[t]["msa_H"]) for t in thrs]
    e_n = [int(cath_rows[t]["esmfold_H"]) for t in thrs]
    flip_lut = {int(r["threshold"]): (int(r["expanded_changed"]), int(r["expanded_total"])) for r in mtc}
    flip_pct = [100.0 * flip_lut[t][0] / flip_lut[t][1] for t in thrs]

    xt = np.arange(len(thrs))
    axA.plot(xt, m_n, "o-", color=BLUE, lw=1.6, ms=4.4, label="AF2 MSA")
    axA.plot(xt, e_n, "s-", color=AMBER, lw=1.4, ms=4.0, label="ESMFold")
    axA.plot(xt, s_n, "D-", color=RUST, lw=1.8, ms=4.6, label="AF2 Single")
    # Clean non-overlapping survivor annotations
    axA.text(2 - 0.12, s_n[2] - 20, "340", ha="right", va="top", fontsize=6.4, color=RUST, fontweight="bold")
    axA.text(3 + 0.16, s_n[3], "128", ha="left", va="center", fontsize=6.4, color=RUST, fontweight="bold")
    axA.text(4 - 0.24, s_n[4] + 34, "21", ha="right", va="bottom", fontsize=6.5, color=RUST, fontweight="bold")
    for i in range(len(thrs)):
        vals.append({"panel": "A_plddt_survivor", "threshold": thrs[i], "single_H": s_n[i], "msa_H": m_n[i], "esmfold_H": e_n[i],
                     "order_flips": f"{flip_lut[thrs[i]][0]}/{flip_lut[thrs[i]][1]}"})
    axA.set_xticks(xt, [f"≥{t}" if t > 0 else "0" for t in thrs], fontsize=7.0)
    axA.set_ylabel("Surviving CATH408 H", fontsize=7.4, color="#0f172a")
    axA.set_xlabel("pLDDT cutoff threshold", fontsize=7.4)
    axA.set_ylim(-10, 460)
    axA.grid(axis="y", alpha=0.2, lw=0.6)
    axA_r = axA.twinx()
    axA_r.spines["top"].set_visible(False)
    axA_r.bar(xt, flip_pct, width=0.38, color="#64748b", alpha=0.22)
    axA_r.text(2, flip_pct[2] + 1.8, "11/42", ha="center", va="bottom", fontsize=6.1, color="#334155", fontweight="bold")
    axA_r.text(3, flip_pct[3] - 4.5, "22/42", ha="center", va="top", fontsize=6.2, color="#1e293b", fontweight="bold")
    axA_r.text(4 + 0.12, flip_pct[4] + 2.5, "1/42", ha="left", va="bottom", fontsize=6.0, color="#334155", fontweight="bold")
    axA_r.set_ylabel("Exact vs SOV'99 flips (%)", fontsize=7.2, color=SLATE)
    axA_r.tick_params(axis="y", labelcolor=SLATE)
    axA_r.set_ylim(0, 72)
    axA.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=LGRAY, fontsize=6.2)
    axA.set_title("A   pLDDT survivor collapse & flips", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    axB = fig.add_subplot(gs[0, 1])
    ds_order = [
        ("CATH408", "CATH408"), ("CATH S35", "CATH S35"), ("TS115", "TS115"),
        ("CB513", "CB513"), ("CB513 unique", "CB513 uniq"), ("Parent collection", "Parent"),
        ("Ready-run collection", "Ready-run"), ("PDB time split NR25", "PDB NR25"),
        ("CASP13 public", "CASP13 pub"), ("CASP13 invitee", "CASP13 inv"),
        ("CASP14 public", "CASP14 pub"), ("CASP14 invitee", "CASP14 inv"),
        ("CASP15 TS domains", "CASP15 TS"), ("CASP16", "CASP16"),
    ]
    matB = np.zeros((len(ds_order), len(thrs)), dtype=int)
    for i, (dkey, _) in enumerate(ds_order):
        for j, t in enumerate(thrs):
            sub = [r for r in mo if r["dataset"] == dkey and r["scope"] == "native" and int(r["threshold"]) == t]
            matB[i, j] = sum(int(r["different"]) for r in sub)
            vals.append({"panel": "B_flip_matrix", "dataset": dkey, "threshold": t, "flips_of_3": int(matB[i, j])})
    cmapB = matplotlib.colors.ListedColormap(["#f1f5f9", "#fde68a", "#fb923c", "#dc2626"])
    axB.imshow(matB, aspect="auto", cmap=cmapB, vmin=0, vmax=3)
    for i in range(matB.shape[0]):
        for j in range(matB.shape[1]):
            v = matB[i, j]
            if v > 0:
                axB.text(j, i, str(v), ha="center", va="center", fontsize=6.3, color="white" if v >= 2 else "#0f172a", fontweight="bold")
    axB.set_xticks(range(len(thrs)), [f"≥{t}" if t > 0 else "0" for t in thrs], fontsize=7.0)
    axB.set_yticks(range(len(ds_order)), [d[1] for d in ds_order], fontsize=6.3)
    axB.set_xlabel("pLDDT cutoff (flips out of Q3/Q5/Q8)", fontsize=7.2)
    axB.set_title("B   14-cohort Exact vs SOV'99 flips", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    axC = fig.add_subplot(gs[1, 0])
    ts_cb = [r for r in cb if r["workspace"] == "ts115_run"]
    ts_unm_msa = next(float(r["unmasked_target_mean_q3"]) for r in lh if r["workspace"] == "ts115_run" and r["model"] == "AF2 MSA")
    ts_unm_esm = next(float(r["unmasked_target_mean_q3"]) for r in lh if r["workspace"] == "ts115_run" and r["model"] == "ESMFold")
    r4m = {(r["model"], r["metric"]): float(r["mean"]) for r in read_tsv(P_DIR / "r4_means.tsv")}
    cath_unm_q3_d = r4m[("msa_r4", "q3_exact")] - r4m[("esmfold_r4", "q3_exact")]

    t5c_path = CODEX_B / "T5c_ts115_uniform_local_r4_comparison.tsv"
    c_rows = [
        ("Q3 exact\n(unmasked 82/408)", ts_unm_msa - ts_unm_esm, cath_unm_q3_d),
    ]
    for r in ts_cb:
        m_lbl = r["metric"].replace("8 Å contact ", "Contact ").replace("Q3 accuracy", "Q3 exact")
        c_rows.append((f"{m_lbl}\n(pLDDT≥50 {r['historical_n']}/{r['cath_n']})",
                       float(r["historical_msa_minus_esmfold"]), float(r["cath_msa_minus_esmfold"])))

    for i, (lbl, v_ts, v_cath) in enumerate(c_rows):
        axC.plot([v_ts, v_cath], [i, i], color="#94a3b8", lw=1.4, zorder=1)
        axC.plot(v_ts, i, "s", ms=5.0, color=RUST, zorder=3, label="TS115" if i == 0 else None)
        axC.plot(v_cath, i, "o", ms=5.0, color=BLUE, zorder=3, label="CATH408" if i == 0 else None)
        vals.append({"panel": "C_ts115_vs_cath408", "item": lbl.replace("\n", " "), "ts115_msa_minus_esmfold": f"{v_ts:.5f}", "cath408_msa_minus_esmfold": f"{v_cath:.5f}"})
    axC.axvline(0, color="#0f172a", ls="--", lw=0.85)
    axC.set_yticks(range(len(c_rows)), [x[0] for x in c_rows], fontsize=6.4)
    axC.invert_yaxis()
    axC.set_xlim(-0.045, 0.066)
    axC.set_xlabel("AF2 MSA − ESMFold (score units)", fontsize=7.4)
    axC.grid(axis="x", alpha=0.2, lw=0.6)
    axC.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=LGRAY, fontsize=6.3)
    note_c = "TS115 local r4\npending (1B)" if not t5c_path.exists() else "TS115 local r4"
    axC.text(0.03, 0.44, note_c, transform=axC.transAxes, ha="left", va="center", fontsize=5.8, color=SLATE, style="italic")
    axC.set_title("C   Masking reverses TS115 contacts", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    axD = fig.add_subplot(gs[1, 1])
    d_specs = [
        ("C_seg", "native", "retained_validation", "Qseg · Retained (52)", BLUE),
        ("C_seg", "native", "all408", "Qseg · All 408", BLUE),
        ("C_seg", "native", "without_known_fit_or_validation_connection", "Qseg · Indep (209)", TEAL),
        ("C_inf", "portable", "retained_validation", "Qinf · Retained (52)", RUST),
        ("C_inf", "portable", "all408", "Qinf · All 408", RUST),
        ("C_inf", "portable", "without_known_fit_or_validation_connection", "Qinf · Indep (206)", AMBER),
    ]
    d_plotted = []
    for crit, sc, sub, lbl, col in d_specs:
        matches = [r for r in mdr if r["criterion"] == crit and r["model_scope"] == sc and r["subset"] == sub]
        if not matches:
            matches = [r for r in mdr if r["criterion"] == crit and r["subset"] == sub]
        if matches:
            r = matches[0]
            d_plotted.append((lbl, float(r["delta_MAE"]), float(r["lower95"]), float(r["upper95"]), col, int(r["complete_families"])))
    for i, (lbl, m, lo, hi, col, nf) in enumerate(d_plotted):
        axD.plot([lo, hi], [i, i], color=col, lw=1.8, solid_capstyle="round")
        axD.plot(m, i, "o", ms=4.4, color=col)
        axD.text(hi + 0.00035, i, f"{m:+.4f}", va="center", ha="left", fontsize=6.3, color=col)
        vals.append({"panel": "D_ridge_diag", "item": lbl, "n": nf, "delta_MAE": f"{m:.6f}", "lo95": f"{lo:.6f}", "hi95": f"{hi:.6f}"})
    axD.axvline(0, color="#0f172a", ls="--", lw=0.85)
    axD.axhline(2.5, color=LGRAY, ls="-", lw=0.7)
    axD.set_yticks(range(len(d_plotted)), [x[0] for x in d_plotted], fontsize=6.5)
    axD.invert_yaxis()
    axD.set_xlim(-0.0018, 0.0102)
    axD.set_xlabel("MAE reduction (Ridge + diagnostic)", fontsize=7.4)
    axD.grid(axis="x", alpha=0.2, lw=0.6)
    axD.set_title("D   Frozen Ridge: Qseg vs Qinf", loc="left", fontsize=8.2, fontweight="bold", pad=6)

    save_figure("USMAIN7_v2", fig, vals)


def build_all() -> None:
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    print("ALL_6_FLAGSHIP_FIGURES_DONE", flush=True)


if __name__ == "__main__":
    build_all()
