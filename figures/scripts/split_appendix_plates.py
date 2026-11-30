"""Split the stacked two-section SI plates into standalone single-component figures.

Claude, 2026-11-29 (ss_upper_limit CSBJ revision, stage 1, reviewer item S1/L3).
The stacked plates (e.g. USFilterSupport) were assembled by
build/draw_submission_comparisons.py::reviewer_panels() from two registered component
PDFs, scaled into one 520-pt page with a 340-pt height cap. This script keeps every
component as an independent vector figure at the 462-pt text width, applies the same
top-row crops used by reviewer_panels(), trims blank margins, and records font sizes and provenance.
No plotted value is recomputed; components are embedded unchanged as vector content.

Outputs (S/figures/publication/): <Stable>1.pdf/.png, <Stable>2.pdf/.png and
SPLIT_PLATES_MAP.tsv. Existing stacked plates and components are not modified.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures/publication"
WIDTH = 462.0
PNG_DPI = 300

# Same grouping, headings and crops as draw_submission_comparisons.py::reviewer_panels() (SHA-256 afe63604...).
GROUPS = [
    ("USSeedDepth", ["US03", "USX184"], ["Inference-seed dispersion within targets", "Registered MSA depth and target means"]),
    ("USFilterSupport", ["USIndependentAtlas", "USConfidenceAtlas"], ["How many families and residues survive filtering?", "Pointwise and simultaneous limits in the original post-cutoff panel"]),
    ("USReferenceSearch", ["USTaxonomyAtlas", "USIdentityLimitsAtlas"], ["Selection across CATH levels at fixed identity policy", "Strict identity ceilings in the historical S35 panel"]),
    ("USHistoricalSupport", ["USX9", "USJointHistoryAtlas"], ["Within-target reference differences on two historical masks", "Model and transfer arms on the registered positions"]),
    ("USExcludedSupport", ["USExclusionGeometryAtlas", "USCohortSensitivityAtlas"], ["Coordinate availability among the excluded domains", "Included and excluded cohorts under the same model condition"]),
    ("USScopeTransfer", ["USX89", "USScopeIdentityAtlas"], ["SCOPe family-level transfer and endpoint support", "Exclusive identity ceilings and correspondence direction"]),
    ("USAfdbTransfer", ["USAfdbFilterAtlas", "USAfdbIdentityAtlas"], ["Long-range contact AP in both AFDB mapping directions", "Q5 agreement under increasing minimum identity"]),
    ("USPeriodControl", ["USHistoricalPeriodAtlas", "USHistoricalInteractionAtlas"], ["Post minus pre within each condition", "Post minus pre for the paired condition contrast"]),
    ("USPositionControl", ["USX150", "USFixedMarginsAtlas"], ["Class-label permutations and contingency counts", "Position dependence with the margins held fixed"]),
    ("USAddedValue", ["USX145", "USDiagnosticRefitAtlas"], ["Fixed diagnostic model against two external scoring criteria", "Refitting, validation strata and transfer between sources"]),
]
CROP_Y1 = {"USX145": 255.0, "USAfdbFilterAtlas": 183.0, "USScopeIdentityAtlas": 183.0}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trim_vertical(page: pymupdf.Page, clip: pymupdf.Rect, margin: float = 4.0) -> pymupdf.Rect:
    """Trim blank rows above and below the drawn content (white background only)."""
    pix = page.get_pixmap(clip=clip, dpi=144, alpha=False)
    n, w, h = pix.n, pix.width, pix.height
    buf = pix.samples
    rows = [y for y in range(h) if any(buf[(y * w + x) * n + c] < 245 for x in range(0, w, 2) for c in range(3))]
    if not rows:
        return clip
    k = clip.height / h
    top = max(clip.y0, clip.y0 + rows[0] * k - margin)
    bot = min(clip.y1, clip.y0 + (rows[-1] + 1) * k + margin)
    return pymupdf.Rect(clip.x0, top, clip.x1, bot)


def min_font(page: pymupdf.Page, y1: float) -> float:
    sizes = [s["size"] for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]
             if s["text"].strip() and s["bbox"][1] < y1]
    return min(sizes) if sizes else float("nan")


def main() -> None:
    rows = []
    for stable, comps, headings in GROUPS:
        for idx, (comp, heading) in enumerate(zip(comps, headings), 1):
            src = OUT / f"{comp}.pdf"
            with pymupdf.open(src) as plate:
                page = plate[0]
                clip = pymupdf.Rect(page.rect)
                if comp in CROP_Y1:
                    clip.y1 = CROP_Y1[comp]
                clip = trim_vertical(page, clip)
                scale = WIDTH / clip.width
                height = clip.height * scale
                native_min = min_font(page, clip.y1)
                book = pymupdf.open()
                newp = book.new_page(width=WIDTH, height=height)
                newp.show_pdf_page(pymupdf.Rect(0, 0, WIDTH, height), plate, 0, clip=clip)
                stem = f"{stable}{idx}"
                book.set_metadata({})
                book.save(OUT / f"{stem}.pdf", garbage=4, deflate=True, no_new_id=True)
                newp.get_pixmap(dpi=PNG_DPI, alpha=False).save(OUT / f"{stem}.png")
                book.close()
            vals = OUT / f"{comp}_values.tsv"
            rows.append({
                "new_figure_id": stem, "replaces_stacked_plate": stable, "section": idx, "heading": heading,
                "component_id": comp, "component_pdf_sha256": sha(src), "crop_top_rows_y1_pt": CROP_Y1.get(comp, ""),
                "clip_y0_y1_pt": f"{clip.y0:.1f}-{clip.y1:.1f}",
                "width_pt": f"{WIDTH:.0f}", "height_pt": f"{height:.1f}", "height_fraction_of_A4": f"{height / 842.0:.3f}",
                "min_font_native_pt": f"{native_min:.2f}", "min_font_at_width_pt": f"{native_min * scale:.2f}",
                "component_values_tsv": vals.name if vals.exists() else "",
                "component_generator": "build/draw_submission_comparisons.py (afe63604...) or earlier registered plate",
                "output_pdf_sha256": sha(OUT / f"{stem}.pdf"), "output_png_sha256": sha(OUT / f"{stem}.png"),
            })
            print(f"SPLIT {stem} <- {comp} h={height:.0f}pt minfont={native_min * scale:.2f}pt", flush=True)
    with (OUT / "SPLIT_PLATES_MAP.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"SPLIT_DONE {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
