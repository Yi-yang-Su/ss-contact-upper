"""Build the four CSBJ main tables (Table 1-4) for ss_upper_limit from verified source tables.

Claude, 2026-11-29 (CSBJ revision, stage 1, plan section 3.2). Outputs go to
S/tables/publication/csbj_v2/ (Table1..4 .md and .tsv, plus TABLES_RECEIPT.json);
the existing U1-U3 tables are not modified.

Units follow the revision plan: secondary structure and beta-turn metrics in %, paired
differences in percentage points (pp); contact AP/MCC, top-L/10, TM-score and Ca-lDDT as
0-1 decimals. Cells: equal-H-group mean [95% percentile interval]. No value is recomputed
here except unit scaling and formatting; every source is hash-recorded.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[2]
DATA = ROOT / "supplementary/data"
P_DIR = DATA / "cath408_primary"
CODEX_A = PROJECT / "postprocessed_20261127/csbj_revision_tables_v1"
OUT = ROOT / "tables/publication/csbj_v2"

SRC = {
    "r4_means": P_DIR / "r4_means.tsv",
    "r4_paired": P_DIR / "r4_paired_contrasts.tsv",
    "U2": P_DIR / "table_U2_current.tsv",
    "xbench": DATA / "round3_cross_dataset_benchmark.tsv",
    "T2": CODEX_A / "T2_cross_architecture_absolute_and_gains.tsv",
    "T3": CODEX_A / "T3_cath408_turn_precision_f1_mcc.tsv",
    "T4a": CODEX_A / "T4a_K1K6_primary.tsv",
    "T4b": CODEX_A / "T4b_B2_strata.tsv",
    "partA_receipt": CODEX_A / "partA_receipt.json",
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(name: str) -> list[dict[str, str]]:
    with SRC[name].open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def ci(m: float, lo: float, hi: float, scale: float, nd: int, sign: bool = False) -> str:
    f = f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}"
    return f"{f.format(m * scale)} [{f.format(lo * scale)}, {f.format(hi * scale)}]"


def minus(text: str) -> str:
    """Typographic minus for negative numbers in display cells."""
    import re
    return re.sub(r"(?<![\w.])-(?=\d)", "−", text)


def md_table(header: list[str], rows: list[list[str]]) -> str:
    rows = [[minus(c) for c in r] for r in rows]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def write(stem: str, title: str, header: list[str], rows: list[list[str]], note: str, machine: list[dict],
          *, layout=md_table) -> None:
    (OUT / f"{stem}.md").write_text(f"**{title}**\n\n{layout(header, rows)}\n\n{note}\n", encoding="utf-8")
    with (OUT / f"{stem}.tsv").open("w", encoding="utf-8", newline="") as f:
        keys: list[str] = []
        for r in machine:
            for k in r:
                if k not in keys:
                    keys.append(k)
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(machine)
    print(f"WROTE {stem}: {len(rows)} display rows, {len(machine)} machine rows", flush=True)


# ---------------------------------------------------------------------------
def table1() -> None:
    means = {(r["model"], r["metric"]): r for r in read("r4_means")}
    paired = {r["metric"]: r for r in read("r4_paired")}
    endpoints = [
        ("q3_exact", "Q3 exact (%)", 100, 1), ("q5_exact", "Q5 exact (%)", 100, 1), ("q8_exact", "Q8 exact (%)", 100, 1),
        ("contact_mcc", "Contact MCC", 1, 3), ("long_contact_mcc", "Long-range MCC", 1, 3),
        ("contact_ap", "Contact AP", 1, 3), ("long_contact_ap", "Long-range AP", 1, 3),
        ("long_top_l10_precision", "Long-range top-L/10", 1, 3),
        ("tm_score", "TM-score", 1, 3), ("lddt_ca", "Cα-lDDT", 1, 3),
    ]
    rows, machine = [], []
    for key, label, sc, nd in endpoints:
        cells = []
        for arm in ("single_r4", "msa_r4", "esmfold_r4"):
            r = means[(arm, key)]
            cells.append(f"{ci(float(r['mean']), float(r['low95']), float(r['high95']), sc, nd)} ({r['n']})")
            machine.append(dict(block="structure", endpoint=key, arm=arm, n=r["n"], mean=r["mean"], low95=r["low95"], high95=r["high95"], source="r4_means"))
        if key in paired:
            p = paired[key]
            gain = f"{ci(float(p['mean']), float(p['low95']), float(p['high95']), sc, nd, sign=True)} ({p['n']})"
            machine.append(dict(block="structure", endpoint=key, arm="msa_minus_single", n=p["n"], mean=p["mean"], low95=p["low95"], high95=p["high95"], source="r4_paired"))
        else:
            gain = "—"
        rows.append([label] + cells + [gain])
    t3 = {(r["aggregation"], r["arm"], r["metric"]): r for r in read("T3")}
    turn = [("detection_precision", "β-turn detection precision (%)"), ("detection_recall", "β-turn detection recall (%)"),
            ("detection_f1", "β-turn detection F1 (%)"), ("strict_precision", "β-turn strict precision (%)"),
            ("strict_recall", "β-turn strict recall (%)"), ("strict_f1", "β-turn strict F1 (%)"), ("detection_mcc", "β-turn detection MCC")]
    for key, label in turn:
        sc, nd = (1, 3) if key.endswith("mcc") else (100, 1)
        cells = []
        for arm in ("single", "msa"):
            r = t3[("H_macro_native", arm, key)]
            cells.append(f"{ci(float(r['value']), float(r['low95']), float(r['high95']), sc, nd)} ({r['n_defined_H']})")
            machine.append(dict(block="turn", endpoint=key, arm=arm, n=r["n_defined_H"], mean=r["value"], low95=r["low95"], high95=r["high95"], source="T3"))
        p = t3[("H_macro_pair", "msa_minus_single", key)]
        machine.append(dict(block="turn", endpoint=key, arm="msa_minus_single", n=p["n_defined_H"], mean=p["value"], low95=p["low95"], high95=p["high95"], source="T3"))
        rows.append([label, cells[0], cells[1], "—", f"{ci(float(p['value']), float(p['low95']), float(p['high95']), sc, nd, sign=True)} ({p['n_defined_H']})"])
    s_fp = t3[("window_micro", "single", "FP")]["value"]; m_fp = t3[("window_micro", "msa", "FP")]["value"]
    pct = float(t3[("window_micro", "msa_minus_single", "FP_percent_change")]["value"])
    rows.append(["β-turn false-positive windows (pooled)", f"{int(float(s_fp)):,}", f"{int(float(m_fp)):,}", "—", f"{pct:+.1f}%"])
    machine.append(dict(block="turn", endpoint="FP_windows_pooled", arm="single|msa|pct", mean=f"{s_fp}|{m_fp}|{pct}", source="T3"))
    note = ("Four recycles, no templates, AF2 model 1 (seed 20260912) and ESMFold on 408 CATH H groups, without pLDDT filtering. "
            "Cells give the equal-H-group mean [95% percentile interval] (finite H groups). Secondary-structure and β-turn rows are in %; "
            "the MSA − single column for those rows is in percentage points. Contact, top-L/10, TM-score and Cα-lDDT rows are 0–1 scores. "
            "Paired differences use 5,000 paired H-group draws (seed 20261119) on the paired finite support, which can differ from the marginal supports. "
            "β-turn rows: exact-start detection and exact-start-plus-subtype (strict) scoring over 65,372 windows; recall uses the 405 H groups with at least one true turn start; "
            "precision, F1 and MCC use the H groups where each is defined. The pooled false-positive count sums windows over all 408 domains. ESMFold β-turn values are not part of this registered comparison (—).")
    write("Table1_CATH408_four_recycle", "Table 1. Structure and β-turn recovery on CATH408 at four recycles",
          ["Endpoint", "AF2 single", "AF2 MSA", "ESMFold", "MSA − single"], rows, note, machine)


# ---------------------------------------------------------------------------
def table2() -> None:
    t2 = {(r["model"], r["metric"]): r for r in read("T2")}
    models = [("af2_model1", "AF2 model 1"), ("af2_model2", "AF2 model 2"), ("af2_model3", "AF2 model 3"), ("af2_model4", "AF2 model 4"),
              ("af2_model5", "AF2 model 5"), ("alphafold3", "AlphaFold 3"), ("boltz1", "Boltz-1")]
    metrics = [("q3_exact", "Q3 (%)", 100, 1), ("q8_exact", "Q8 (%)", 100, 1), ("long_contact_ap_8A", "Long-range AP", 1, 3),
               ("tm_norm_experimental", "TM-score", 1, 3), ("mapped_ca_lddt", "Cα-lDDT", 1, 3), ("turn_exact_start_subtype_recall", "Strict β-turn recall (%)", 100, 1)]
    rows, machine = [], []
    for key, label, sc, nd in metrics:
        for mk, ml in models:
            r = t2[(mk, key)]
            rows.append([label, ml, r["n_finite_H"],
                         ci(float(r["single_mean"]), float(r["single_lo95"]), float(r["single_hi95"]), sc, nd),
                         ci(float(r["msa_mean"]), float(r["msa_lo95"]), float(r["msa_hi95"]), sc, nd),
                         ci(float(r["delta_mean"]), float(r["delta_lo95"]), float(r["delta_hi95"]), sc, nd, sign=True)])
            machine.append({k: r[k] for k in ("model", "metric", "unit", "scope", "n_finite_H", "single_mean", "single_lo95", "single_hi95",
                                               "msa_mean", "msa_lo95", "msa_hi95", "delta_mean", "delta_lo95", "delta_hi95",
                                               "seed_sd_single", "seed_sd_msa", "seed_sd_delta", "I2_check")})
    note = ("Three inference seeds (20260912, 17, 29) per model on the 408-domain panel at four recycles without templates. "
            "Each H group is first averaged over seeds, then H groups are weighted equally; intervals are 95% percentile intervals from 5,000 H-group bootstrap draws (seed 20261119). "
            "n is the number of H groups with finite single-sequence and MSA scores for all three seeds. Q3, Q8 and strict β-turn recall in %; MSA − single in percentage points for those rows; "
            "long-range AP, TM-score and Cα-lDDT as 0–1 scores. Smaller MSA gains for AlphaFold 3 and Boltz-1 coincide with higher single-sequence baselines. "
            "All MSA − single means agree with the registered three-seed summary to < 1e-12 (Codex Part A check A2). Training cutoffs differ between models (AF2 2018-04-30); "
            "absolute AlphaFold 3 and Boltz-1 scores are not compared with historical homolog-agreement levels.")
    write("Table2_cross_architecture", "Table 2. Single-sequence and MSA performance across five AF2 weight sets, AlphaFold 3 and Boltz-1",
          ["Endpoint", "Model", "n", "Single sequence", "MSA", "MSA − single"], rows, note, machine)


# ---------------------------------------------------------------------------
def table3_blocks(header: list[str], rows: list[list[str]]) -> str:
    """Use full-width one-cell header rows above the five-column data grids."""
    from itertools import groupby

    blocks = []
    for name, entries in groupby(rows, key=lambda row: row[0]):
        blocks.append(md_table([name], []))
        blocks.append(md_table(header[1:], [row[1:] for row in entries]))
    return "\n\n".join(blocks)


def table3() -> None:
    rows, machine = [], []
    for r in read("U2"):
        sc, nd = (100, 1) if r["endpoint"].startswith("q") else (1, 3)
        unit = "pp" if sc == 100 else ""
        rows.append(["A. Reference choice (CATH408, US-align)", r["label"].replace(" accuracy", ""),
                     f"{float(r['selected_usalign_mean']) * sc:.{nd}f} ({r['selected_usalign_n']})",
                     f"{float(r['oracle_native_mean']) * sc:.{nd}f} ({r['oracle_native_n']})",
                     r["paired_n"], ci(float(r["delta"]), float(r["low95"]), float(r["high95"]), sc, nd, sign=True) + (f" {unit}" if unit else "")])
        machine.append(dict(block="A_reference_choice", **r))
    labels = {"K1": "Recent CATH: near − far reference", "K2": "All-era CATH: near − far reference", "K3": "Recent query: all-era − recent pool",
              "K4": "Recent CATH: geometry gain, far − near", "K5": "All-era CATH: geometry gain, far − near", "K6": "SCOPe 2.08: same family − other family"}
    for r in read("T4a"):
        hw = float(r["half_width_pp"])
        status = {"meets_50_groups_and_2pp": "precision met", "precision_limited": "precision limited"}[r["precision_status"]]
        direction = {"positive": "positive", "undetermined_CI_includes_zero": "interval includes 0"}.get(r["direction_conclusion"], r["direction_conclusion"])
        rows.append(["B. Natural-reference contrasts (Q5)", f"{r['contrast']} {labels[r['contrast']]}", "—", "—", r["paired_groups"],
                     f"{float(r['effect_pp']):+.2f} [{float(r['ci991667_low']):+.2f}, {float(r['ci991667_high']):+.2f}] pp; ±{hw:.2f}; {status}; {direction}"])
        machine.append(dict(block="B_K1_K6", **r))
    b2 = {r["row_id"]: r for r in read("T4b")}
    strata = [("identity_lt30", "<30%"), ("identity_30_to_50", "30–50%"), ("identity_gt50", ">50%"), ("no_qualified_hit", "No qualified hit")]
    total = 0
    for sk, sl in strata:
        s = b2[f"{sk}|single_r4|q3_exact"]; m = b2[f"{sk}|msa_r4|q3_exact"]; g = b2[f"{sk}|msa_minus_single+paired|q3_exact"]
        h88 = b2[f"{sk}|msa_r4|q3_at_least_0.88"]
        n = int(m["roster_n"]); total += n
        rows.append(["C. AF2 homology strata (pre-2018-04-30 PDB, Q3)", sl,
                     ci(float(s["value"]), float(s["lo95"]), float(s["hi95"]), 100, 1),
                     ci(float(m["value"]), float(m["lo95"]), float(m["hi95"]), 100, 1),
                     str(n), f"{ci(float(g['value']), float(g['lo95']), float(g['hi95']), 100, 1, sign=True)} pp; MSA Q3 ≥ 88%: {h88['threshold_successes']}/{n}"])
        for x in (s, m, g, h88):
            machine.append(dict(block="C_B2_strata", **x))
    assert total == 408, total
    note = ("Panel A: sequence-selected versus target-informed (oracle) references from a fixed pre-cutoff CATH v4.4 S35 pool, both mapped by US-align; "
            "Q3/Q5/Q8 in % (difference in pp), contact rows as 0–1 scores; marginal means use all finite domains in each arm, differences use paired H groups and 5,000 paired draws. "
            "Panel B: unified natural-reference analysis (20,000 group-bootstrap draws, seed 20261125); intervals are six-test Bonferroni 99.1667% intervals and ± gives the half-width; "
            "precision is met when G ≥ 50 and the half-width is ≤ 2.0 Q5 points. Panel C: post-hoc strata by the highest sequence identity of each target to PDB entries released before AF2's structural training cutoff (2018-04-30); "
            "AF2 model 1, four recycles; equal-weight means with 95% percentile intervals. The <30% stratum has 16 targets and correspondingly wide intervals. "
            "The stratification applies to AF2 only; AlphaFold 3 and Boltz-1 have later training cutoffs and were not stratified.")
    write("Table3_reference_and_homology", "Table 3. Reference choice, natural-reference distance and AF2 homology strata",
          ["Block", "Row", "Sequence-selected / single", "Oracle / MSA", "Paired n", "Difference"], rows, note, machine,
          layout=table3_blocks)


# ---------------------------------------------------------------------------
def table4() -> None:
    xb = [r for r in read("xbench") if r["evaluation"] == "round-1 survey" and r["mask"] == "none" and r["unit"] == "target macro"]
    order = ["main_run", "ready_run", "casp13_run", "casp13_full_run", "casp14_run", "casp14_full_run", "casp15_run", "casp16_run",
             "caths35_run", "cb513_run", "cb513_unique_run", "pdb_timesplit_nr25_run", "ts115_run"]
    models = ["AF2 single", "AF2 MSA", "ESMFold"]
    look = {(r["workspace"], r["model"], r["scheme"], r["metric"]): r for r in xb}
    rows, machine = [], []
    for ws in order:
        lab = look[(ws, "AF2 single", "q3", "exact")]["workspace_label"]
        n = " / ".join(f"{int(look[(ws, m, 'q3', 'exact')]['n_targets']):,}" for m in models)
        cell = lambda sch, met: " / ".join(f"{float(look[(ws, m, sch, met)]['estimate']) * 100:.1f}" for m in models)
        rows.append([lab, n, cell("q3", "exact"), cell("q8", "exact"), cell("q3", "sov99_standard")])
        for m in models:
            for sch, met in (("q3", "exact"), ("q8", "exact"), ("q3", "sov99_standard")):
                r = look[(ws, m, sch, met)]
                machine.append(dict(workspace=ws, workspace_label=lab, model=m, scheme=sch, metric=met, estimate=r["estimate"], n_targets=r["n_targets"], source=r["source"]))
    note = ("Historical 13-workspace survey without a confidence mask. S, AF2 branch labelled single-sequence (generally one declared recycle); M, AF2 with MSA (online ColabFold MSA, three recycles); "
            "E, ESMFold (four recycles). Cells give target means in % over each model's scored targets; SOV'99 is the standard definition recomputed per target. "
            "The model order M > E > S holds in every workspace for exact agreement and SOV'99. These workspaces predate the CATH408 panel and use different MSA sources and recycle settings, "
            "so their absolute values are not directly comparable with Table 1.")
    write("Table4_historical_benchmarks", "Table 4. Historical cross-dataset benchmark without a confidence mask",
          ["Workspace", "Targets (S / M / E)", "Q3 exact, % (S / M / E)", "Q8 exact, % (S / M / E)", "Q3 SOV'99, % (S / M / E)"], rows, note, machine)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec = json.loads(SRC["partA_receipt"].read_text())
    assert rec["status"] == "PASS", "Codex Part A receipt is not PASS"
    table1(); table2(); table3(); table4()
    receipt = {
        "created": datetime.now(timezone.utc).isoformat(), "script": str(Path(__file__).resolve()), "script_sha256": sha(Path(__file__)),
        "inputs": {k: {"path": str(p), "sha256": sha(p), "bytes": p.stat().st_size} for k, p in SRC.items()},
        "outputs": {p.name: sha(p) for p in sorted(OUT.glob("Table*"))},
    }
    (OUT / "TABLES_RECEIPT.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False), encoding="utf-8")
    print("TABLES_DONE", flush=True)


if __name__ == "__main__":
    main()
