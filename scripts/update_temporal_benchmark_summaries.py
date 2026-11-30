from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter


PROJECT = Path(os.environ.get("SS_UPPER_LIMIT_ROOT", "./research"))
ROOT = PROJECT / "benchmark_summary_files"
SUMMARY = PROJECT / "homologous_structure_ceiling/model_runs/temporal_model_complete/summary"
CEILING = PROJECT / "homologous_structure_ceiling/model_runs/small_complete/temporal_split/outputs"
START = "<!-- TEMPORAL_POST_CUTOFF_START -->"
END = "<!-- TEMPORAL_POST_CUTOFF_END -->"

ORDER = [
    "single_r1", "single_r4", "single_r8", "msa_r1", "msa_r4", "msa_r8",
    "single_template_r4", "msa_template_r4", "esmfold_r1", "esmfold_r4", "esmfold_r8",
]
LABEL = {
    "single_r1": "AF2 single, templates off, r1",
    "single_r4": "AF2 single, templates off, r4",
    "single_r8": "AF2 single, templates off, r8",
    "msa_r1": "AF2 MSA, templates off, r1",
    "msa_r4": "AF2 MSA, templates off, r4",
    "msa_r8": "AF2 MSA, templates off, r8",
    "single_template_r4": "AF2 single, templates on, r4",
    "msa_template_r4": "AF2 MSA, templates on, r4",
    "esmfold_r1": "ESMFold, r1",
    "esmfold_r4": "ESMFold, r4",
    "esmfold_r8": "ESMFold, r8",
}
METRIC_LABEL = {
    "q3_exact": "Q3 exact", "q3_sov": "Q3 SOV", "q5_exact": "Q5 exact", "q8_exact": "Q8 exact",
    "contact_f1": "Contact F1", "contact_mcc": "Contact MCC", "long_contact_f1": "Long F1",
    "long_contact_mcc": "Long MCC", "long_top_l10_precision": "Long Top-L/10",
    "tm_score": "TM-score", "lddt_ca": "lDDT-Cα", "gdt_ts": "GDT-TS",
    "backbone_ca_rmsd": "Backbone Cα RMSD", "usalign_rmsd": "US-align RMSD",
}


def fmt(x):
    if pd.isna(x):
        return "n.a."
    return f"{float(x):.4f}"


def fmt_ci(mean, lo, hi):
    return f"{fmt(mean)} [{fmt(lo)}, {fmt(hi)}]"


def pivot_family(metrics):
    d = pd.read_csv(SUMMARY / "temporal_family" / "family_bootstrap.tsv", sep="\t")
    rows = []
    for cond in ORDER:
        row = {"Condition": LABEL[cond]}
        for metric in metrics:
            x = d[(d.condition == cond) & (d.metric == metric)].iloc[0]
            row[f"N ({METRIC_LABEL[metric]})"] = int(x.n_families)
            row[METRIC_LABEL[metric]] = fmt_ci(x["mean"], x.ci_low, x.ci_high)
        rows.append(row)
    return pd.DataFrame(rows)


def tertiary_table():
    d = pd.read_csv(SUMMARY / "tertiary" / "tertiary_condition_summary.tsv", sep="\t")
    metrics = ["tm_score", "lddt_ca", "gdt_ts", "backbone_ca_rmsd"]
    rows = []
    for cond in ORDER:
        row = {"Condition": LABEL[cond]}
        for metric in metrics:
            x = d[(d.condition == cond) & (d.metric == metric)].iloc[0]
            row[f"N ({METRIC_LABEL[metric]})"] = int(x.n_targets)
            row[METRIC_LABEL[metric]] = fmt_ci(x["mean"], x.ci_low, x.ci_high)
        rows.append(row)
    return pd.DataFrame(rows)


def ceiling_table(metrics):
    d = pd.read_csv(CEILING / "bootstrap_ci.tsv", sep="\t")
    method_labels = {
        "needleman_wunsch": "Homolog transfer ceiling (global alignment)",
        "smith_waterman": "Local-alignment transfer",
        "structure_refined_proxy": "Structure-refined oracle/proxy",
    }
    rows = []
    for method in method_labels:
        row = {"Reference transfer": method_labels[method]}
        for metric in metrics:
            raw_metric = {"contact_f1": "all_contact_f1", "contact_mcc": "all_contact_mcc"}.get(metric, metric)
            x = d[(d.alignment_method == method) & (d.metric == raw_metric)].iloc[0]
            row[METRIC_LABEL[metric]] = fmt_ci(x.estimate, x.ci_low, x.ci_high)
        rows.append(row)
    return pd.DataFrame(rows)


def delta_table(metrics):
    d = pd.read_csv(SUMMARY / "temporal_family" / "model_vs_ceiling.tsv", sep="\t")
    rows = []
    for cond in ORDER:
        row = {"Condition": LABEL[cond]}
        for metric in metrics:
            x = d[(d.condition == cond) & (d.metric == metric)].iloc[0]
            row[METRIC_LABEL[metric]] = fmt_ci(x.model_minus_ceiling, x.ci_low, x.ci_high)
        rows.append(row)
    return pd.DataFrame(rows)


def md_table(df):
    def esc(v): return str(v).replace("|", "\\|")
    out = ["| " + " | ".join(map(esc, df.columns)) + " |", "| " + " | ".join(["---"] * len(df.columns)) + " |"]
    out.extend("| " + " | ".join(esc(v) for v in row) + " |" for row in df.itertuples(index=False, name=None))
    return "\n".join(out)


secondary = pivot_family(["q3_exact", "q3_sov", "q5_exact", "q8_exact"])
contact = pivot_family(["contact_f1", "contact_mcc", "long_contact_f1", "long_contact_mcc", "long_top_l10_precision"])
tertiary = tertiary_table()
ceiling_ss = ceiling_table(["q3_exact", "q5_exact", "q8_exact"])
ceiling_contact = ceiling_table(["contact_f1", "contact_mcc", "long_contact_f1", "long_top_l10_precision"])
delta_ss = delta_table(["q3_exact", "q5_exact", "q8_exact"])
delta_contact = delta_table(["contact_f1", "contact_mcc", "long_contact_f1", "long_top_l10_precision"])

INTERACTION_FILE = PROJECT / "homologous_structure_ceiling/model_runs/unified_temporal_extension/summary/matched_interactions_unmasked/condition_by_period_interactions.tsv"
INTERACTION_STATUS = PROJECT / "homologous_structure_ceiling/model_runs/unified_temporal_extension/summary/matched_interactions_unmasked/status_summary.json"
interaction_raw = pd.read_csv(INTERACTION_FILE, sep="\t")
interaction_meta = json.loads(INTERACTION_STATUS.read_text(encoding="utf-8"))
interaction_focus = {
    "q3_exact": "Q3 exact accuracy",
    "q8_exact": "Q8 exact accuracy",
    "contact_mcc": "Contact MCC",
    "long_contact_mcc": "Long-range contact MCC",
}
interaction_rows = interaction_raw[
    (interaction_raw["contrast"] == "msa_minus_single_r4")
    & interaction_raw["metric"].isin(interaction_focus)
]
if interaction_rows["metric"].duplicated().any() or set(interaction_rows["metric"]) != set(interaction_focus):
    raise ValueError("Matched interaction source must have exactly one row for each primary endpoint")
interaction_by_metric = {row.metric: row for row in interaction_rows.itertuples(index=False)}
matched_interaction = pd.DataFrame([
    {
        "Metric": label,
        "Estimate": float(interaction_by_metric[metric].interaction_post_minus_pre),
        "CI low": float(interaction_by_metric[metric].ci_low),
        "CI high": float(interaction_by_metric[metric].ci_high),
        "Paired families": int(interaction_by_metric[metric].n_paired_families),
        "Bootstrap unit": str(interaction_by_metric[metric].bootstrap_unit),
        "Bootstrap replicates": int(interaction_meta["bootstrap"]),
        "Evaluation": "pLDDT mask disabled; all-residue evaluation",
    }
    for metric, label in interaction_focus.items()
])
matched_display = pd.DataFrame([
    {
        "Endpoint": row["Metric"],
        "Estimate": f'{row["Estimate"]:+.4f}',
        "95% CI": f'[{row["CI low"]:+.4f}, {row["CI high"]:+.4f}]',
        "Paired families": row["Paired families"],
    }
    for _, row in matched_interaction.iterrows()
])
STATUS_NOTE = (
    "matched-pre 11 条件矩阵和正式 post-minus-pre interaction 已完成（198 个一对一 matched families；"
    "5,000 次 family bootstrap）。待完成：独立 novel-family GPU0 推理及后处理、3–5 seed 重复、"
    "历史 MSA 档案解压和严格 information-temporal replay、controlled-training Stage E。"
    "UniRef30 2103 与 ColabFoldDB 202108 的官方字节数、MD5、SHA-256 核验已通过，但档案解压与历史 A3M/模型重放尚未完成；"
    "因此不声称 MSA 无时间泄漏。homolog ceiling 与 structure oracle 也不能单独证明或排除训练记忆。"
)

audit = json.loads((SUMMARY / "msa_temporal_audit.tsv.json").read_text(encoding="utf-8"))
meta = json.loads((SUMMARY / "temporal_family" / "summary_metadata.json").read_text(encoding="utf-8"))
temporal = json.loads((CEILING / "temporal_summary.json").read_text(encoding="utf-8"))


def shared_intro():
    return (
        "本节新增严格时间切分验证。数据集包含 200 个 2022-12-31 之后发布的 CATH S35 targets，"
        "对应 200 个 families；每个 family 另选一个 cutoff 前结构用于 homolog transfer ceiling。"
        "11 个模型条件均产生 200/200 个有效结构预测。二级结构和接触表使用 5000 次 family bootstrap；"
        "每项指标的有效 family 数单独列出。三级结构表使用 target-level 汇总。"
    )


def build_section(kind):
    lines = [START, "## Temporal post-cutoff cohort（新增）", "", shared_intro(), ""]
    if kind in ("secondary", "complete"):
        lines += ["### 二级结构模型性能", "", md_table(secondary), ""]
        lines += ["### 二级结构 homolog ceiling 与 structure oracle", "", md_table(ceiling_ss), ""]
        lines += ["### 二级结构 model-minus-ceiling", "", md_table(delta_ss), ""]
    if kind in ("contact", "complete"):
        lines += ["### 接触恢复模型性能", "", md_table(contact), ""]
        lines += ["### 接触 homolog ceiling 与 structure oracle", "", md_table(ceiling_contact), ""]
        lines += ["### 接触 model-minus-ceiling", "", md_table(delta_contact), ""]
    if kind == "complete":
        lines += ["### 三级结构性能", "", md_table(tertiary), ""]
    lines += [
        "### Matched pre/post temporal interaction", "",
        "The prespecified contrast is (MSA r4 - single r4)_post - (MSA r4 - single r4)_pre. "
        "It uses one-to-one matching across 198 families, all-residue evaluation with pLDDT masking disabled, "
        "and 5,000 matched-family bootstrap resamples. The two post-only families are outside this paired estimand "
        "and are evaluated separately.", "",
        md_table(matched_display), "",
        "All four confidence intervals include zero. This is inconclusive about a cohort-period interaction, "
        "not an equivalence test or evidence about training memory.", "",
    ]
    lines += [
        "### 时间审计与解释边界", "",
        f"MSA 审计覆盖 {audit['targets']} 个 targets，找到 {audit['a3m_found']} 个 A3M。"
        "运行使用 mmseqs2_uniref_env live service，但数据库 snapshot 日期和逐 hit release date 均不可用，"
        "因此审计结论是 `not_eligible_without_historical_database_snapshot`；这些 MSA 条件不能声称严格无时间泄漏。",
        "",
        "Homolog transfer ceiling 指 cutoff 前同 family 结构经序列比对后向 post-cutoff query 转移标签的性能；"
        "structure-refined oracle/proxy 使用结构信息改善对应关系，属于更强的结构知情参照。"
        "二者都不是模型预测。model-minus-ceiling 仅表示模型相对指定 global-alignment transfer baseline 的差值。"
        "模型超过该 ceiling 不能证明不存在训练记忆，也不能证明 MSA 时间安全。",
        "",
        "模型性能、homolog transfer ceiling、structure oracle/proxy 和训练记忆必须分别解释。"
        "当前实验直接支持模型在 post-cutoff targets 上的表现及相对简单 homolog transfer 的增益；"
        "它不能把参数中可能存在的训练记忆从序列推断中完全分离。",
        "", END,
    ]
    return "\n".join(lines)


def update_markdown(path, kind):
    text = path.read_text(encoding="utf-8")
    section = build_section(kind)
    if START in text and END in text:
        text = re.sub(re.escape(START) + r".*?" + re.escape(END), section, text, flags=re.S)
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    if kind == "complete":
        status_line = "**实验状态与结论边界：** " + STATUS_NOTE
        text = re.sub(
            r"(?m)^\*\*(?:尚未完成及结论边界|实验状态与结论边界)：\*\*.*$",
            status_line,
            text,
        )
    path.write_text(text, encoding="utf-8")


def write_df_sheet(wb, title, df):
    if title in wb.sheetnames:
        del wb[title]
    ws = wb.create_sheet(title)
    ws.append(list(df.columns))
    for row in df.itertuples(index=False, name=None): ws.append(list(row))
    header = PatternFill("solid", fgColor="1F4E78")
    alt = PatternFill("solid", fgColor="DDEBF7")
    thin = Side(style="thin", color="D9D9D9")
    for cell in ws[1]:
        cell.fill = header; cell.font = Font(color="FFFFFF", bold=True); cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in range(2, ws.max_row + 1):
        for cell in ws[row]:
            cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if row % 2 == 0: cell.fill = alt
    for col_index, col_name in enumerate(df.columns, 1):
        if col_name in {"Estimate", "CI low", "CI high"}:
            for row_index in range(2, ws.max_row + 1):
                ws.cell(row=row_index, column=col_index).number_format = "0.0000"
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 32
    for col, values in enumerate(ws.iter_cols(), 1):
        longest = max(len(str(c.value or "")) for c in values)
        ws.column_dimensions[get_column_letter(col)].width = min(max(longest + 2, 12), 38)


def update_xlsx(path, kind):
    wb = load_workbook(path)
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and "matched-pre 11 条件与正式 pre/post interaction" in cell.value:
                    cell.value = STATUS_NOTE
    for s in list(wb.sheetnames):
        if s.startswith("Temporal "): del wb[s]
    if kind in ("secondary", "complete"):
        write_df_sheet(wb, "Temporal SS", secondary)
        write_df_sheet(wb, "Temporal SS ceiling", ceiling_ss)
        write_df_sheet(wb, "Temporal SS delta", delta_ss)
    if kind in ("contact", "complete"):
        write_df_sheet(wb, "Temporal contacts", contact)
        write_df_sheet(wb, "Temporal contact ceiling", ceiling_contact)
        write_df_sheet(wb, "Temporal contact delta", delta_contact)
    if kind == "complete": write_df_sheet(wb, "Temporal tertiary", tertiary)
    write_df_sheet(wb, "Matched interaction", matched_interaction)
    audit_df = pd.DataFrame([
        ["Post-cutoff targets", temporal["post_cutoff_domains"]], ["Families", 200], ["Model conditions", meta["conditions"]],
        ["Predictions per condition", 200], ["Family bootstrap repetitions", meta["bootstrap"]],
        ["A3M found", audit["a3m_found"]], ["MSA temporal conclusion", audit["temporal_leakage_conclusion"]],
        ["Matched pre/post interaction", "Complete: 198 one-to-one families; 5,000 matched-family bootstrap; four primary endpoints."],
        ["Pending extensions", "Novel-family GPU0/finalization, 3-5 seed repeats, historical MSA extraction and strict information-temporal replay, controlled-training Stage E."],
        ["Conclusion boundary", "Unknown MSA database snapshot; no no-leakage claim. Training memory is not identified."],
    ], columns=["Field", "Value"])
    write_df_sheet(wb, "Temporal audit", audit_df)
    wb.save(path)


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr(); tblHeader = OxmlElement("w:tblHeader"); tblHeader.set(qn("w:val"), "true"); trPr.append(tblHeader)


def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), fill); tcPr.append(shd)


def add_doc_table(doc, df):
    table = doc.add_table(rows=1, cols=len(df.columns))
    if "Table Grid" in [s.name for s in doc.styles]: table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_repeat_table_header(table.rows[0])
    for i, col in enumerate(df.columns):
        cell = table.rows[0].cells[i]; cell.text = str(col); shade_cell(cell, "1F4E78")
        for run in cell.paragraphs[0].runs: run.font.color.rgb = RGBColor(255,255,255); run.font.bold = True; run.font.size = Pt(7)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for ridx, row in enumerate(df.itertuples(index=False, name=None)):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value); cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if ridx % 2: shade_cell(cells[i], "EAF2F8")
            for p in cells[i].paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs: run.font.size = Pt(6.5)
    doc.add_paragraph()


def add_doc_heading(doc, text, level):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run(text); run.bold = True; run.font.color.rgb = RGBColor(0,0,0); run.font.size = Pt(15 if level == 1 else 11)
    pPr = p._p.get_or_add_pPr(); outline = OxmlElement("w:outlineLvl"); outline.set(qn("w:val"), str(level - 1)); pPr.append(outline)


def update_docx(path, kind):
    doc = Document(path)
    for paragraph in doc.paragraphs:
        if "尚未完成及结论边界" in paragraph.text or "matched-pre 11 条件与正式 pre/post interaction" in paragraph.text:
            paragraph.text = STATUS_NOTE
    # Make reruns idempotent: remove a previously appended temporal section.
    body = doc._element.body
    children = list(body)
    start_index = None
    for idx, child in enumerate(children):
        if child.tag == qn("w:p"):
            text_value = "".join(node.text or "" for node in child.iter(qn("w:t")))
            if text_value.strip() == "Temporal post cutoff cohort":
                start_index = idx
                break
    if start_index is not None:
        # Remove the page-break paragraph immediately before the old appended
        # section. Without this, every rerun leaves another break and blank page.
        while start_index > 0:
            previous = children[start_index - 1]
            if previous.tag != qn("w:p"):
                break
            previous_text = "".join(node.text or "" for node in previous.iter(qn("w:t")))
            previous_breaks = list(previous.iter(qn("w:br")))
            if previous_text.strip() or not any(br.get(qn("w:type")) == "page" for br in previous_breaks):
                break
            body.remove(previous)
            children.pop(start_index - 1)
            start_index -= 1
        for child in children[start_index:]:
            if child.tag != qn("w:sectPr"):
                body.remove(child)
    doc.add_page_break(); add_doc_heading(doc, "Temporal post cutoff cohort", 1)
    doc.add_paragraph(shared_intro())
    if kind in ("secondary", "complete"):
        add_doc_heading(doc, "Secondary structure model performance", 2); add_doc_table(doc, secondary)
        add_doc_heading(doc, "Secondary structure ceiling and oracle", 2); add_doc_table(doc, ceiling_ss)
        add_doc_heading(doc, "Secondary structure model minus ceiling", 2); add_doc_table(doc, delta_ss)
    if kind in ("contact", "complete"):
        add_doc_heading(doc, "Contact recovery model performance", 2); add_doc_table(doc, contact)
        add_doc_heading(doc, "Contact ceiling and oracle", 2); add_doc_table(doc, ceiling_contact)
        add_doc_heading(doc, "Contact model minus ceiling", 2); add_doc_table(doc, delta_contact)
    if kind == "complete":
        add_doc_heading(doc, "Tertiary structure performance", 2); add_doc_table(doc, tertiary)
    add_doc_heading(doc, "Matched pre/post temporal interaction", 2)
    doc.add_paragraph(
        "The prespecified contrast is (MSA r4 - single r4)_post - (MSA r4 - single r4)_pre. "
        "It uses 198 one-to-one matched families, all-residue evaluation with pLDDT masking disabled, "
        "and 5,000 matched-family bootstrap resamples. The two post-only families are evaluated separately."
    )
    add_doc_table(doc, matched_display)
    doc.add_paragraph(
        "All four confidence intervals include zero. This is inconclusive about a cohort-period interaction, "
        "not an equivalence test or evidence about training memory."
    )
    add_doc_heading(doc, "Temporal audit and interpretation limits", 2)
    doc.add_paragraph(
        f"The MSA audit covers {audit['targets']} targets and found {audit['a3m_found']} A3M files. "
        "The MMseqs2 database snapshot and per-hit release dates are unavailable, so MSA conditions are not eligible for a no-leakage claim."
    )
    doc.add_paragraph(
        "Model performance, homolog transfer ceiling, the structure-refined oracle/proxy, and training memory are distinct quantities. "
        "Model-minus-ceiling measures improvement over global-alignment label transfer. It does not prove absence of training memory or temporal safety of the MSA."
    )
    for sec in doc.sections:
        sec.top_margin = Inches(0.6); sec.bottom_margin = Inches(0.6); sec.left_margin = Inches(0.55); sec.right_margin = Inches(0.55)
    doc.save(path)


for stem, kind in [("secondary_structure_prediction_summary", "secondary"), ("contact_prediction_summary", "contact"), ("completed_experiment_summary", "complete")]:
    update_markdown(ROOT / f"{stem}.md", kind)
    update_xlsx(ROOT / f"{stem}.xlsx", kind)
    update_docx(ROOT / f"{stem}.docx", kind)

print("updated 9 artifacts")
