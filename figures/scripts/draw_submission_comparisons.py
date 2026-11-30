"""Regenerate supplementary comparisons from saved observations and source panels."""
from pathlib import Path
from zipfile import ZipFile
import csv
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT.parent / "data/ss_upper_limit/ss_upper_limit_core_data.zip"
if not CORE.is_file():
    CORE = ROOT / "data_deposit" / "ss_upper_limit_core_data.zip"
OUT = ROOT / "figures/publication"
COLORS = ("#176786", "#ad5520", "#66549c")
SHAPES = ("o", "s", "^")
plt.rcParams.update({"font.size":8.5, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.titleweight":"bold", "pdf.fonttype":42, "font.family":"DejaVu Sans"})

def observations(code):
    with ZipFile(CORE) as z:
        rows = list(csv.DictReader(io.StringIO(z.read(f"figures/publication/{code}_values.tsv").decode("utf-8-sig")),delimiter="\t"))
    if "original_row_json" in rows[0]:
        return [dict(json.loads(r["original_row_json"]), _member=r.get("source_file", "")) for r in rows]
    return rows

def emit(fig,name):
    fig.savefig(OUT / (name+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(OUT / (name+".png"),dpi=240,facecolor="white")
    plt.close(fig)

def historical_recycles():
    fig, axes=plt.subplots(1,2,figsize=(7.1,3.25),layout="constrained")
    for j,(ax,code,metrics,labels) in enumerate(zip(axes,("USX222","USX223"),
            (["q3_exact","q5_exact","q8_exact"],["contact_f1","contact_mcc","long_contact_mcc"]),
            (["Q3 exact","Q5 exact","Q8 exact"],["Contact F1","Contact MCC","Long-range MCC"]))):
        rows=observations(code)
        for k,contrast in enumerate(dict.fromkeys(r["contrast"] for r in rows)):
            for y,metric in enumerate(metrics):
                r=next(r for r in rows if r["metric"]==metric and r["contrast"]==contrast)
                pos=y+(k-1)*.19
                ax.hlines(pos,float(r["ci_low"]),float(r["ci_high"]),color=COLORS[k],lw=1.4)
                ax.plot(float(r["estimate"]),pos,marker=SHAPES[k],ls="none",color=COLORS[k],ms=4)
                if y==0:ax.plot([],[],marker=SHAPES[k],color=COLORS[k],label=("4 − 1","8 − 4","8 − 1")[k])
        ax.axvline(0,color="#999",ls=":",zorder=0);ax.set_yticks(range(3),labels);ax.invert_yaxis()
        ax.set_title(("A   Secondary structure","B   Contact")[j],loc="left");ax.set_xlabel("Paired change")
    fig.legend(*axes[0].get_legend_handles_labels(),title="Recycle contrast",ncol=3,loc="outside lower center",frameon=False)
    emit(fig,"USRecycleAtlas")

def independent_confidence():
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.4),layout="constrained",sharex=True)
    support=observations("USX227")
    for k,(code,name) in enumerate([("USX225","AF2, single sequence"),("USX226","ESMFold")]):
        rows=[r for r in observations(code) if r["condition"].endswith("_r4") and r["metric"]=="q5_exact"]
        rows.sort(key=lambda r:int(r["plddt_min"]))
        counts=sorted((r for r in support if r["condition"]==rows[0]["condition"] and r["metric"]=="q5_exact"),key=lambda r:int(r["plddt_min"]))
        assert len(counts)==len(rows)==5
        x=[int(r["plddt_min"]) for r in rows]
        for i,key in enumerate(("estimate","evaluable_families","retained_residues")):
            ax=axes.flat[i]; source=rows if i==0 else counts
            vals=[float(r[key]) for r in source]
            ax.plot(x,vals,marker=SHAPES[k],ms=4,ls=("-","--")[k],color=COLORS[k],label=name)
            if i==0:
                ax.fill_between(x,[float(r["ci_low"]) for r in rows],[float(r["ci_high"]) for r in rows],alpha=.12,color=COLORS[k])
        inf=[r for r in observations(code) if r["condition"].endswith("_r4") and r["metric"]=="q5_qinf"]
        inf.sort(key=lambda r:int(r["plddt_min"]))
        axes.flat[3].plot(x,[float(r["evaluable_families"]) for r in inf],color=COLORS[k],marker=SHAPES[k],ls=("-","--")[k],ms=4)
    for ax,title in zip(axes.flat,["A   Q5 exact agreement","B   Finite families, Q5 exact","C   Retained residues","D   Finite families, Q5 information"]):
        ax.set_title(title,loc="left");ax.set_xticks([0,50,70,80,90]);ax.set_xlabel("Minimum pLDDT")
    fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=2,loc="outside lower center",frameon=False)
    emit(fig,"USIndependentAtlas")

def confidence_bands():
    fig,axes=plt.subplots(2,3,figsize=(7.25,4.9),layout="constrained")
    for j,(code,alphabet) in enumerate(zip(("USX91","USX92","USX93"),("Q3","Q5","Q8"))):
        src=observations(code)
        for i,cond in enumerate(("single_r4","msa_r4")):
            ax=axes[i,j];rows=[r for r in src if r["condition"]==cond and r["metric"]==alphabet.lower()+"_exact"]
            rows.sort(key=lambda r:int(r["threshold_plddt_min"]))
            assert len(rows)==5
            for r in rows:
                x=float(r["threshold_plddt_min"])
                if r["simultaneous_ci_low"] and r["simultaneous_ci_high"]:
                    ax.vlines(x,float(r["simultaneous_ci_low"]),float(r["simultaneous_ci_high"]),color="#bacbd2",lw=5)
                if r["pointwise_ci_low"] and r["pointwise_ci_high"]:
                    ax.vlines(x,float(r["pointwise_ci_low"]),float(r["pointwise_ci_high"]),color=COLORS[i],lw=1.5)
                if r["estimate_family_macro"]:
                    y=float(r["estimate_family_macro"]);ax.plot(x,y,marker=SHAPES[i],color=COLORS[i],ms=3.8)
            ax.set_title(f"{chr(65+3*i+j)}   "+("Single","MSA")[i]+" · "+alphabet,loc="left")
            ax.set_xticks([0,50,70,90])
            if i==1:ax.set_xlabel("Minimum pLDDT")
            if j==0:ax.set_ylabel("Exact agreement")
            ax.set_ylim(.52,1.025)
    emit(fig,"USConfidenceAtlas")

def composition():
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.0),layout="constrained",sharey=True)
    for j,(ax,code,title) in enumerate(zip(axes,("USX151","USX152","USX153"),("Uniform","Major state 0.80","Major state 0.95"))):
        rows=observations(code)
        for k,metric in enumerate(("exact","MCC","Q_inf")):
            cells=[r for r in rows if r["panel"]=="K=8 / "+metric and r["series"]=="0"]
            cells.sort(key=lambda r:int(r["endpoint_or_stratum"]));assert len(cells)==4
            x=[int(r["endpoint_or_stratum"]) for r in cells]
            ax.plot(x,[float(r["estimate"]) for r in cells],marker=SHAPES[k],color=COLORS[k],label=("Exact","MCC","Qinf")[k])
        ax.axhline(0,color="#999",ls=":");ax.set_xscale("log",base=2);ax.set_xticks(x,[str(t) for t in x],fontsize=7)
        ax.set_title(f"{chr(65+j)}   {title}",loc="left");ax.set_xlabel("Count-matrix size")
    axes[0].set_ylabel("Finite replicate mean")
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="outside lower center",frameon=False)
    emit(fig,"USCompositionAtlas")

def turn_examples():
    path=OUT/"USTurnCasesAtlas.pdf"
    with pymupdf.open() as pdf:
        page=pdf.new_page(width=520,height=566)
        panels=[("US408SYN",218,0,"A   Syntenin-1 (7ft5A02)","All windows: start hits 4 to 6 of 7; correctly typed 4 to 5. Occupancy-restricted: 2 to 2 typed."),
                ("US408SOD",246,264,"B   SOD1 G93A (7t8gA01)","All windows: start hits 1 to 12 of 14; correctly typed 1 to 10. Within 4 angstroms: 0 to 2 of 3 typed.")]
        for code,bottom,y,title,counts in panels:
            with pymupdf.open(OUT/(code+".pdf")) as source:
                clip=pymupdf.Rect(0,0,source[0].rect.width,bottom)
                page.insert_text((5,y+13),title,fontname="hebo",fontsize=11)
                page.show_pdf_page(pymupdf.Rect(0,y+18,518.4,y+18+bottom),source,0,clip=clip)
                page.insert_text((6,y+bottom+32),counts,fontsize=9.0)
        pdf.save(path,garbage=4,deflate=True)
    with pymupdf.open(path) as pdf:pdf[0].get_pixmap(dpi=240).save(OUT/"USTurnCasesAtlas.png")

def comparator_design():
    fig,ax=plt.subplots(figsize=(7.2,5.0),layout="constrained")
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")
    sections=[
        ("A   Published sequence predictors",[
            ("PSIPRED (1999)","PSI-BLAST profile → 15 × 21 window → 315 → 75 → 3; second-stage scoring"),
            ("PSIPRED V4","Single sequence or PSI-BLAST profile → 35 × 41 window → shared V4 weights"),
            ("S4PRED","Single sequence → embedding → three bidirectional GRUs → five-member Q3 calls")]),
        ("B   Representation and sequence controls",[
            ("WP07","One-hot, fixed random or frozen ESM2-T12 features → shared 480 → 256 head"),
            ("WP08","22 × 128 token embedding → eight dilated residual blocks → SS and contact heads")]),
        ("C   Historical membership controls",[
            ("Stage E","22 × 128 embedding → two bidirectional GRUs → SS and bilinear contact heads"),
            ("Evidence","Policy fits retained Q3/Q5/Q8 heads; identity fits retained Q3. Shapes from weights.")])]
    y=.96
    for title, rows in sections:
        ax.text(.01,y,title,weight="bold",color="#213747",fontsize=11,va="top")
        ax.hlines(y-.045,.01,.99,color="#a5b9c3",lw=1)
        y-=.095
        for name,line in rows:
            ax.text(.01,y,name,va="top",weight="bold",fontsize=8.2)
            ax.text(.25,y,line,va="top",fontsize=7.6)
            y-=.081
        y-=.025
    emit(fig,"USComparatorAtlas")

def cell(rows, **filters):
    selected = [r for r in rows if all(r.get(k) == v for k,v in filters.items())]
    if len(selected) != 1:
        raise ValueError(f"Expected one stored cell for {filters}, found {len(selected)}")
    return selected[0]

def saved_point(ax,y,row,fields,idx=0):
    import math
    point,lo,hi=fields
    val=float(row[point]) if row.get(point) else float("nan")
    if not math.isfinite(val):
        ax.annotate("undefined",(0.01,y),xycoords=("axes fraction","data"),fontsize=7)
        return
    if lo and hi and row.get(lo) not in (None,"") and row.get(hi) not in (None,""):
        ax.hlines(y,float(row[lo]),float(row[hi]),color=COLORS[idx],lw=1.2)
    ax.plot(val,y,ls="none",marker=SHAPES[idx],color=COLORS[idx],ms=4)

def point_panel(ax,title,rows,labels,fields,support=None,zero=False):
    for y,r in enumerate(rows):
        saved_point(ax,y,r,fields)
    if support:
        labels=[label+"  ("+str(r[support])+")" for label,r in zip(labels,rows)]
    ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis()
    if zero:ax.axvline(0,color="#999",ls=":",zorder=0)
    ax.set_title(title,loc="left",fontsize=9)

def candidate_pool():
    fig,ax=plt.subplots(1,2,figsize=(7.1,2.9),layout="constrained")
    raw=observations("USX8"); diff=observations("USX220")
    sizes=[1,5,10,20]
    rr=[cell(raw,metric="exact_accuracy",scheme="q5",K=str(k)) for k in sizes]
    point_panel(ax[0],"A   Q5 exact agreement",rr,[f"K = {k}" for k in sizes],("estimate_family_macro","ci_low","ci_high"))
    rr=[cell(diff,metric="exact_accuracy",scheme="q5",contrast=f"K{k}-K1") for k in sizes[1:]]
    point_panel(ax[1],"B   Paired gain over K = 1",rr,[f"{k} − 1" for k in sizes[1:]],
                ("estimate_paired_family_macro","ci_low","ci_high"),zero=True)
    emit(fig,"USPoolAtlas")

def taxonomy():
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.2),layout="constrained",sharey=True)
    aligners=["needleman_wunsch","smith_waterman","structure_refined_proxy","usalign"]
    contrasts=["T_minus_H","A_minus_H","C_minus_H"]
    labels=["T − H","A − H","C − H"]
    aps=observations("USX105");reuse=observations("USX109")
    for i,(method,name) in enumerate(zip(aligners,["USX101","USX102","USX103","USX104"])):
        scores=observations(name); color=(*COLORS,"#38454c")[i]; marker=(*SHAPES,"D")[i]
        for j,contrast in enumerate(contrasts):
            y=j+(i-1.5)*.15
            ss=cell(scores,contrast=contrast,metric="q5_exact",identity_policy="all")
            contact=cell(aps,contrast=contrast,metric="all_contact_ap",identity_policy="all",alignment_method=method)
            membership=cell(reuse,contrast=contrast,identity_policy="all",alignment_method=method)
            for ax,r in zip(axes[:2],(ss,contact)):
                ax.hlines(y,float(r["ci_low"]),float(r["ci_high"]),color=color,lw=1.0)
                ax.plot(float(r["estimate_paired_family_macro"]),y,marker=marker,ls="none",color=color,ms=3.5)
            axes[2].plot(int(membership["changed_reference_targets"]),y,marker=marker,ls="none",color=color,ms=3.5)
    for ax,title in zip(axes,["A   Δ Q5 exact","B   Δ all-contact AP","C   Reference ID changes"]):
        ax.set_title(title,loc="left",fontsize=9);ax.set_yticks(range(3),labels);ax.axvline(0,color="#999",ls=":",zorder=0)
    axes[0].invert_yaxis()
    from matplotlib.lines import Line2D
    fig.legend([Line2D([],[],ls="none",color=c,marker=m) for c,m in zip((*COLORS,"#38454c"),(*SHAPES,"D"))],
               ["NW","SW","Structure-refined proxy","US-align"],ncol=4,loc="outside lower center",frameon=False)
    emit(fig,"USTaxonomyAtlas")

def reference_quality():
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.6),layout="constrained")
    sets = [observations(x) for x in ["USX110","USX111","USX112","USX113","USX114"]]
    labels=["≤ 2 Å","2–3 Å","> 3 Å","X-ray","Electron microscopy"]
    for i,(ax,endpoint) in enumerate(zip(axes,["sequence_selected_transfer","structure_oracle"])):
        rows=[cell(r,model_condition="msa_r4",reference_endpoint=endpoint,metric="exact_accuracy",scheme="q5") for r in sets]
        point_panel(ax,["A   Sequence reference","B   Structure reference"][i],rows,labels,
                    ("mean_model_minus_reference","ci95_low","ci95_high"),support="n_families",zero=True)
        ax.set_xlabel("MSA AF2 r4 − reference")
    emit(fig,"USQualityAtlas")

def confidence_association():
    fig,axes=plt.subplots(1,3,figsize=(7.25,2.95),layout="constrained")
    modes=["single_r4","msa_r4","esmfold_r4"]; names=["AF2 single","AF2 MSA","ESMFold"]
    data=[observations(x) for x in ["USX115","USX116","USX117"]]
    fields=("estimate","ci_low","ci_high")
    rt=[cell(data[0],metric="q5_exact",condition=m+" | mean_plddt") for m in modes]
    point_panel(axes[0],"A   Association with pLDDT",rt,names,fields)
    for k,m in enumerate(modes):
        vals=[cell(data[1],metric="q5_exact",condition=m+f" | Q{q}") for q in range(1,5)]
        axes[1].plot(range(1,5),[float(r["estimate"]) for r in vals],marker=SHAPES[k],color=COLORS[k],ms=4,label=names[k])
    axes[1].set_xticks(range(1,5));axes[1].set_xlabel("Confidence quartile");axes[1].set_title("B   Q5 exact agreement",fontsize=9,loc="left")
    rt=[cell(data[2],metric="q5_exact",condition=m+" | Q4 minus Q1") for m in modes]
    point_panel(axes[2],"C   Q4 − Q1",rt,names,fields,zero=True)
    fig.legend(*axes[1].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    emit(fig,"USConfidenceQualityAtlas")

def periods():
    for is_interaction,codes,name in [
        (False,["USX94","USX95","USX96"],"USHistoricalPeriodAtlas"),
        (True,["USX97","USX98","USX99"],"USHistoricalInteractionAtlas")]:
        fig,axes=plt.subplots(1,3,figsize=(7.2,3.0),layout="constrained")
        for j,(ax,code,alphabet) in enumerate(zip(axes,codes,["q3","q5","q8"])):
            src=observations(code)
            choices=["msa_minus_single_r4","esmfold_minus_single_r4"] if is_interaction else ["single_r4","msa_r4","esmfold_r4"]
            key="contrast" if is_interaction else "condition"
            for k,choice in enumerate(choices):
                rows=sorted([r for r in src if r["metric"]==alphabet+"_exact" and r[key]==choice],key=lambda r:int(r["threshold_plddt_min"]))
                assert rows
                x=[int(r["threshold_plddt_min"]) for r in rows];y=[float(r["estimate_family_macro"] or "nan") for r in rows]
                lo="pointwise_ci_low" if is_interaction else "ci_low";hi="pointwise_ci_high" if is_interaction else "ci_high"
                ax.plot(x,y,marker=SHAPES[k],color=COLORS[k],ms=4,label=choice.replace("_r4","").replace("_minus_"," − "))
                ax.fill_between(x,[float(r[lo] or "nan") for r in rows],[float(r[hi] or "nan") for r in rows],color=COLORS[k],alpha=.1)
            ax.axhline(0,color="#999",ls=":");ax.set_xticks([0,50,70,90]);ax.set_xlabel("Minimum pLDDT")
            ax.set_title(f"{chr(65+j)}   {alphabet.upper()} exact",loc="left")
        axes[0].set_ylabel("Change in paired condition effect" if is_interaction else "Post − pre")
        fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=len(choices),frameon=False)
        emit(fig,name)

def historical_mask():
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.1),layout="constrained")
    rows=observations("USX193");effects=observations("USX194");masks=observations("USX195")
    keys=["msa_r4","sequence_selected_transfer","structure_oracle"];labels=["AF2 MSA r4","Sequence ref.","Registered structure ref."]
    point_panel(axes[0],"A   Joint positions, Q5",
                [cell(rows,scheme="q5",metric="exact_accuracy",condition=x) for x in keys],labels,
                ("estimate_family_macro","ci_low","ci_high"))
    point_panel(axes[1],"B   Model − reference, Q3",
                [cell(effects,condition="msa_r4",metric="exact_accuracy",comparator=x) for x in keys[1:]],labels[1:],
                ("estimate_family_macro","ci_low","ci_high"),zero=True)
    rr=[r for r in masks if r["condition"]=="msa_r4" and r["scheme"]=="q5"]
    assert len(rr)==2
    point_panel(axes[2],"C   Q5 masks",rr,
                ["Model-common" if r["stage"].startswith("model-common") else "Joint" for r in rr],
                ("mean_over_finite_scores","ci_low","ci_high"))
    emit(fig,"USJointHistoryAtlas")

def geometry_exclusion():
    fig,axes=plt.subplots(1,3,figsize=(7.25,3.2),layout="constrained")
    labels=["AF2 single","AF2 MSA","ESMFold"];methods=["single_r4","msa_r4","esmfold_r4"]
    for i,code in enumerate(("USX165","USX166")):
        rows=observations(code)
        selected=[cell(rows,endpoint="model",condition=m,metric="fixed_mask_lddt_ca") for m in methods]
        point_panel(axes[i],["A   Model-common mask","B   Three-way support"][i],selected,labels,
                    ("estimate_family_macro","ci95_low","ci95_high"),support="families")
        axes[i].set_xlabel("Fixed-position Cα-lDDT")
    rows=observations("USX169");assert len(rows)==27
    for r in rows:
        axes[2].scatter(float(r["model_common_fraction"]),float(r["three_way_common_fraction"] or "nan"),
                        s=15,marker="o" if r["three_way_endpoint_included"]=="true" else "x",
                        color=COLORS[0] if r["three_way_endpoint_included"]=="true" else COLORS[1])
    axes[2].set_title("C   Domain coverage",loc="left",fontsize=9)
    axes[2].set_xlabel("Model-common fraction");axes[2].set_ylabel("Three-way fraction")
    emit(fig,"USExclusionGeometryAtlas")

def structural_bridge():
    fig,axes=plt.subplots(1,3,figsize=(7.25,3.0),layout="constrained")
    ref=["sequence_selected_transfer","structure_oracle"];labels=["Sequence ref.","Structure ref."]
    absrows=observations("USX174");delta=observations("USX175");tertiary=observations("USX176")
    a=[cell(absrows,condition="msa_r4",scheme="q5",endpoint="model",metric="ap",range="long")]
    for arm in ref:a.append(cell(absrows,condition="",scheme="q5",endpoint=arm,metric="ap",range="long"))
    point_panel(axes[0],"A   Long-range AP",a,["AF2 MSA",*labels],("estimate_family_macro","ci95_low","ci95_high"),support="families_with_metric")
    for i,(src,metric,title,rng) in enumerate([(delta,"ap","B   Δ long-range AP","long"),(tertiary,"ca_lddt","C   Δ Cα-lDDT","all")],1):
        rr=[cell(src,condition="msa_r4",scheme="q5",endpoint="model_minus_"+arm,metric=metric,range=rng) for arm in ref]
        point_panel(axes[i],title,rr,labels,("estimate_family_macro","ci95_low","ci95_high"),zero=True)
    emit(fig,"USBridgeCoordinatesAtlas")

def excluded_vs_oracle():
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.3),layout="constrained")
    vals=[cell(observations(c),condition="msa_r4",metric="exact_accuracy") for c in ("USX158","USX159","USX160")]
    point_panel(axes[0],"A   Δ exact agreement",vals,["Q3","Q5","Q8"],
                ("paired_difference_model_minus_oracle","difference_ci_low","difference_ci_high"),zero=True)
    rows=observations("USX161")
    vals=[cell(rows,condition="msa_r4",metric=met) for met in ("ap","mcc","ca_lddt_proxy")]
    point_panel(axes[1],"B   Δ contact or coordinate score",vals,["Long AP","Long MCC","Cα-lDDT proxy"],
                ("paired_difference_model_minus_oracle","difference_ci_low","difference_ci_high"),zero=True)
    emit(fig,"USExcludedOracleAtlas")

def exclusion_sensitivity():
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.5),layout="constrained")
    labels=[];rr=[]
    for j,code in enumerate(("USX170","USX171","USX172")):
        src=observations(code)
        for g,name in [("included_173","Included"),("excluded_27","Excluded")]:
            rr.append(cell(src,group=g,metric="exact_accuracy",condition="msa_r4"));labels.append(f"Q{[3,5,8][j]} · {name}")
    point_panel(axes[0],"A   Four-recycle MSA AF2",rr,labels,("estimate_family_macro","ci_low","ci_high"),support="family_count")
    src=observations("USX173");rr=[cell(src,cohort=g,condition="msa_r4",cutoff_A="8") for g in ("included_173","excluded_27")]
    point_panel(axes[1],"B   Long-range AP at 8 Å",rr,["Included","Excluded"],("long_range_AP","AP_CI_low","AP_CI_high"),support="AP_families")
    emit(fig,"USCohortSensitivityAtlas")

def rare_classes():
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.2),layout="constrained")
    rs=observations("USX187"); ds=observations("USX188");labels=[];rr=[]
    for state in ("B","I","H"):
        for period,key in [("Pre","matched_pre_baseline"),("Post","post200_baseline")]:
            r=cell(rs,source_branch=key,condition="msa_r1",state_label=state);rr.append(r)
            labels.append(f"{state} · {period} (n={r['families_defined']})")
    point_panel(axes[0],"A   Q8 state F1, MSA at one recycle",rr,labels,("mean","ci_low","ci_high"))
    rr=[cell(ds,condition="msa_r1 minus single_r1",effect="condition_by_period",state_label=s,cohort_analysis="baseline single seed") for s in ("B","I","H")]
    point_panel(axes[1],"B   Condition × period",rr,["B","I","H"],("mean","ci_low","ci_high"),support="defined_families",zero=True)
    emit(fig,"USRarePeriodAtlas")

def membership():
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.5),layout="constrained")
    for ax,code,title in zip(axes,["USX2","USX3"],["A   Seed-averaged effect","B   Q3 effect within seed"]):
        rows=observations(code)
        point_panel(ax,title,rows,[("Matched" if "same members" in r["panel"] else "Natural")+" · "+r["endpoint_or_stratum"] for r in rows],
                    ("estimate","lower_display","upper_display"),zero=True)
        ax.set_xlabel("Nominal <90% minus <20%")
    emit(fig,"USMembershipAtlas")

def scope_identity():
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.1),layout="constrained")
    for i,(ax,code,short) in enumerate(zip(axes.flat,("USX28","USX29","USX30","USX31"),
            ("NW · query to ref.","NW · ref. to query","Proxy · query to ref.","Proxy · ref. to query"))):
        r=observations(code); cutoffs=["all","lt50","lt40","lt30","lt20"]
        rows=[cell(r,level="family",cohort="all_queries",identity_cutoff=x,metric="q5_exact") for x in cutoffs]
        point_panel(ax,short,rows,["All","<50%","<40%","<30%","<20%"],("estimate_family_macro","ci_low","ci_high"),support="n_families_metric")
    emit(fig,"USScopeIdentityAtlas")

def afdb_filters():
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.1),layout="constrained")
    for ax,code,title in zip(axes.flat,("USX81","USX82","USX83","USX85"),
            ("A   Long AP, query → reference","B   Long AP, reference → query","C   All MCC, query → reference","D   Cα-lDDT, query → reference")):
        rows=[r for r in observations(code) if r["contrast"]=="At_Ah" and r["alignment_method"]=="needleman_wunsch" and r["filter"]=="sequence_identity_min"]
        rows.sort(key=lambda r:float(r["threshold"]))
        point_panel(ax,title,rows,[f"≥{float(r['threshold']):g}% · {r['n_families_filter_pass']}/{r['n_families_metric']}" for r in rows],
                    ("estimate_family_macro","ci_low","ci_high"))
    emit(fig,"USAfdbFilterAtlas")

def afdb_identity():
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.6),layout="constrained")
    for ax,code,title in zip(axes,("USX39","USX47"),("A   Needleman–Wunsch","B   Structure-refined proxy")):
        rows=[r for r in observations(code) if r["contrast"]=="At_Ah" and r["metric"]=="q5_exact"]
        rows.sort(key=lambda r:float(r["threshold"]))
        assert len(rows)==6
        point_panel(ax,title,rows,[f"≥{float(r['threshold']):g}% · {r['n_families_filter_pass']}/{r['n_families_metric']}" for r in rows],
                    ("estimate_family_macro","ci_low","ci_high"))
        ax.set_xlabel("Q5 exact agreement")
    emit(fig,"USAfdbIdentityAtlas")

def ecdf(ax,values,label,color,style="-"):
    import math
    values=sorted(float(v) for v in values if str(v).strip().lower() not in ("none", "", "null", "na", "n/a") and math.isfinite(float(v)))
    if values:
        ax.step(values,[(i+1)/len(values) for i in range(len(values))],where="post",lw=1.3,ls=style,color=color,label=label)
    ax.set_ylabel("Fraction of finite targets")

def state_support():
    fig,axes=plt.subplots(1,3,figsize=(7.25,3.1),layout="constrained")
    means=observations("USX141");raw=observations("USX156");pr=observations("USX157")
    states=("B","I","H")
    rows=[cell(means,pair_kind="cath_H_top_hit_all",metric=f"q8_{st}_f1") for st in states]
    point_panel(axes[0],"A   Family F1",rows,states,("estimate","ci_low","ci_high"),support="family_count_defined")
    for k,st in enumerate(states):
        ecdf(axes[1],[r["value"] for r in raw if r["alignment_method"]=="needleman_wunsch" and r["metric"]==f"q8_{st}_f1"],st,COLORS[k],["-","--",":"][k])
    for k,metric in enumerate(("precision","recall")):
        ecdf(axes[2],[r["value"] for r in pr if r["alignment_method"]=="needleman_wunsch" and r["metric"]==f"q8_I_{metric}"],
             metric.capitalize(),COLORS[k],["-","--"][k])
    axes[1].set_title("B   Per-target F1",loc="left",fontsize=9);axes[2].set_title("C   Q8 I on finite targets",loc="left",fontsize=9)
    for ax in axes[1:]:ax.legend(fontsize=7,frameon=False);ax.set_xlim(0,1)
    emit(fig,"USStateSupportAtlas")

def ho_distances():
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout="constrained")
    aps=observations("US01"); versions=observations("USX139")
    for k,panel in enumerate(dict.fromkeys(r["panel"] for r in aps)):
        rows=[r for r in aps if r["panel"]==panel]
        for j,r in enumerate(rows):
            saved_point(axes[0],j+(k-.5)*.18,r,("estimate","lower_display","upper_display"),k)
        axes[0].plot([],[],color=COLORS[k],marker=SHAPES[k],label=panel)
    axes[0].set_yticks(range(4),[r["endpoint_or_stratum"] for r in rows]);axes[0].invert_yaxis()
    for k,src in enumerate(dict.fromkeys(r["_member"] for r in versions)):
        rows=[r for r in versions if r["_member"]==src and r["summary"]=="cutoff" and r["metric"]=="long_contact_mcc"]
        rows.sort(key=lambda r:float(r["cutoff_A"]))
        for j,r in enumerate(rows):saved_point(axes[1],j+(k-.5)*.18,r,("estimate","ci_low","ci_high"),k)
        axes[1].plot([],[],color=COLORS[k],marker=SHAPES[k],label="Corrected local start" if "local_start" in src else "Original local start")
    axes[1].set_yticks(range(4),[f"{float(r['cutoff_A']):g} Å" for r in rows]);axes[1].invert_yaxis()
    axes[0].set_title("A   Long-range contact AP",loc="left");axes[1].set_title("B   Long-range contact MCC",loc="left")
    for ax in axes:ax.legend(frameon=False,fontsize=6.9)
    emit(fig,"USContactCutoffAtlas")

def corrected_transfer():
    fig,axes=plt.subplots(1,2,figsize=(7.15,3.1),layout="constrained")
    source=observations("USX224");gaps=observations("USX55")
    for k,method in enumerate(("needleman_wunsch","usalign")):
        rows=[r for r in source if r["alignment_method"]==method]
        ecdf(axes[0],[r["q5_exact"] for r in rows],("NW","US-align")[k],COLORS[k],("-","--")[k])
    axes[0].set_title("A   H-level top hit",loc="left");axes[0].set_xlabel("Q5 exact agreement");axes[0].legend(frameon=False)
    out=[]
    for m in ("q5_exact","q5_qinf","q5_qseg"):
        r=cell(gaps,metric=m)
        if "paired_oracle_minus_sequence_estimate" in r:
            out.append(dict(point=r["paired_oracle_minus_sequence_estimate"],lo=r["paired_ci_low"],hi=r["paired_ci_high"],n=r["paired_n"]))
        else:
            out.append(dict(point=r["estimate_paired_family_macro"],lo=r["ci_low"],hi=r["ci_high"],n=r["n_matched_targets"]))
    point_panel(axes[1],"B   Structure − sequence reference",out,["Q5 exact","Q5 information","Q5 context"],("point","lo","hi"),support="n",zero=True)
    emit(fig,"USReferenceMetricsAtlas")

def identity_limits():
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.1),layout="constrained")
    for ax,code,fields,title in zip(axes,("USX228","USX229"),[("q3_exact","q3_sov"),("all_contact_f1","all_contact_mcc")],["A   Secondary structure","B   Contacts"]):
        rows=[r for r in observations(code) if "s35_150_" in r["_member"] and r["alignment_method"]=="needleman_wunsch"]
        cutoffs=["<30%","<50%","<70%","<90%"]
        target=[cell(rows,identity_cutoff=c) for c in cutoffs]
        for k,key in enumerate(fields):
            ax.plot(range(4),[float(r[key]) for r in target],ls=("-","--")[k],marker=SHAPES[k],color=COLORS[k],
                    label={"q3_exact":"Exact Q3","q3_sov":"Legacy segment score","all_contact_f1":"Contact F1","all_contact_mcc":"Contact MCC"}[key])
        ax.set_xticks(range(4),[c+"\n("+r["n_families"]+")" for c,r in zip(cutoffs,target)])
        ax.set_title(title,loc="left");ax.legend(frameon=False,fontsize=7)
        ax.set_xlabel("Identity upper bound (represented families)")
    emit(fig,"USIdentityLimitsAtlas")

def information_contacts():
    fig,axes=plt.subplots(1,3,figsize=(7.25,3.1),layout="constrained")
    for i,code in enumerate(("USX177","USX178")):
        rows=[r for r in observations(code) if r["cutoff"]=="8.0" and r["view"]=="included_173"]
        assert rows
        for r in rows:
            if r["x_value"] and r["y_value"]:axes[i].scatter(float(r["x_value"]),float(r["y_value"]),s=16,color=COLORS[i])
        axes[i].set_xlabel("Family-mean contact Qinf");axes[i].set_ylabel(("Family-mean AP","Family-mean MCC")[i])
    src=[r for r in observations("USX181") if r["condition"]=="msa_r4" and r["cohort"]=="included_173" and r["range"]=="long" and r["cutoff"]=="8.0"]
    for k,key in enumerate(("q_inf","f1","ap")):
        ecdf(axes[2],[r["values."+key] for r in src],("Qinf","F1","AP")[k],COLORS[k],("-","--",":")[k])
    for ax,title in zip(axes,["A   Long range · 8 Å","B   Long range · 8 Å","C   MSA AF2 r4 · long range"]):ax.set_title(title,loc="left",fontsize=8.8)
    axes[2].legend(frameon=False,fontsize=7);axes[2].set_xlabel("Target score")
    emit(fig,"USContactMetricsAtlas")

def diagnostic_refit():
    fig,axes=plt.subplots(1,3,figsize=(7.25,3.2),layout="constrained")
    crit="WP08.benchmark|C_seg"
    src=observations("USX234")
    rows=[cell(src,dataset=crit,layout="portable",contrast=c,estimand="joint_fit_and_validation_bootstrap") for c in
          ("T+I minus T diagnostic benefit","T+S minus T diagnostic benefit","T+I+S minus T diagnostic benefit")]
    point_panel(axes[0],"A   Refit + validation",rows,["+ information","+ context","+ both"],("point_Delta_MAE","ci_low","ci_high"),zero=True)
    rows=[r for r in observations("USX235") if r["dataset"]==crit and r["dimension"]=="length"]
    point_panel(axes[1],"B   Frozen fit by length",rows,[r["bin"] for r in rows],("Delta",None,None),support="groups",zero=True)
    rows=[r for r in observations("USX236") if r["fit_source"].endswith("|C_seg") and r["target_source"].endswith("|C_seg")]
    names=[r["fit_source"].split("|")[0].replace("benchmark","B").replace("experimental","E")+" → "+r["target_source"].split("|")[0].replace("benchmark","B").replace("experimental","E") for r in rows]
    point_panel(axes[2],"C   Transfer",rows,names,("Delta",None,None),zero=True)
    for ax in axes:ax.set_xlabel("MAE reduction")
    emit(fig,"USDiagnosticRefitAtlas")

def wp07_scores():
    for kind,codes,name in [("SS",("USX237","USX238"),"USWpStructureAtlas"),("contact",("USX239","USX240"),"USWpContactAtlas")]:
        fig,axes=plt.subplots(1,2,figsize=(7.15,3.2),layout="constrained")
        modes=["one_hot","fixed_random_embedding","frozen_esm2_t12_35M_UR50D_embedding"];labels=["One-hot","Fixed random","Frozen ESM2"]
        for j,code in enumerate(codes):
            src=observations(code)
            selected=[cell(src,condition=m,seed="17",**({"view":"q5_native","version":"benchmark"} if kind=="SS" else {"range":"long","cutoff":"8","op":"le"})) for m in modes]
            fields=(("micro.exact","target_macro.exact"),("target_macro.q_inf","target_macro.q_seg")) if kind=="SS" else (("micro.mcc","target_macro.mcc"),("target_macro.ap","target_macro.q_inf"))
            for k,key in enumerate(fields[j]):
                for y,r in enumerate(selected):
                    saved_point(axes[j],y+(k-.5)*.18,r,(key,None,None),k)
                axes[j].plot([],[],marker=SHAPES[k],ls="none",color=COLORS[k],label=key.replace("target_macro.","Target mean ").replace("micro.","Pooled ").replace("q_inf","Qinf").replace("q_seg","Qseg"))
            axes[j].set_yticks(range(3),labels);axes[j].invert_yaxis();axes[j].legend(frameon=False,fontsize=7)
            axes[j].set_title(("A   Aggregation unit","B   Complementary endpoints")[j],loc="left")
        emit(fig,name)

def wp07_contrasts():
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.2),layout="constrained")
    for j,(code,kind,metrics) in enumerate([("USX241","SS",("exact","q_inf","q_seg")),("USX242","contact",("mcc","q_inf","ap"))]):
        src=observations(code)
        for k,version in enumerate(["covered194_benchmark","full197_benchmark"]):
            for y,met in enumerate(metrics):
                rows=[r for r in src if r["version"]==version and r["view"]==("q5_native" if j==0 else "long") and r["metric"]==met and r["estimand"]=="family_macro"]
                assert len(rows)==1
                saved_point(axes[j],y+(k-.5)*.19,rows[0],("point","ci_low","ci_high"),k)
            axes[j].plot([],[],color=COLORS[k],marker=SHAPES[k],label=["Covered 194","Full 197"][k])
        axes[j].set_yticks(range(3),[m.upper() for m in metrics]);axes[j].invert_yaxis();axes[j].axvline(0,color="#999",ls=":")
        axes[j].set_title(("A   Native Q5","B   Long-range contact, 8 Å")[j],loc="left")
        axes[j].set_xlabel("Frozen ESM2 minus one-hot")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    emit(fig,"USWpEffectsAtlas")


def perturbation_directions():
    outcomes=["CONCORDANT","DISCORDANT","METRIC_TIE","REFERENCE_TIE","NO_REFERENCE"]
    families=observations("USX148")
    u=[cell(families,source_group="U1",criterion="segment",label="block_null",outcome=o) for o in outcomes]
    counts=[[int(r["value"]) for r in u]]
    totals=[int(u[0]["cells"])]
    for code in ("USX245","USX246"):
        r=cell(observations(code),view="q3_native",mode="block_null",reference="segment_iou50")
        totals.append(int(r["total"]));counts.append([int(r[o]) for o in outcomes])
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.0),layout="constrained")
    for i,(ax,row,total,title) in enumerate(zip(axes,counts,totals,["U1","Benchmark truth","Experimental truth"])):
        assert sum(row)==total
        ax.barh(range(5),row,color=COLORS[i])
        for y,v in enumerate(row):ax.text(v+total*.025,y,str(v),va="center",fontsize=7)
        ax.set_xlim(0,1.42*total);ax.set_yticks(range(5),["Concordant","Discordant","Metric tie","Reference tie","No reference"] if i==0 else [""]*5)
        ax.invert_yaxis();ax.set_title(title,loc="left",fontsize=9);ax.set_xlabel(f"Count (n = {total:,})")
    emit(fig,"USPerturbationAtlas")

def fixed_margins():
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.0),layout="constrained")
    raw=observations("USX244");metrics=["Q_seg","SOV99","Fuzzy"]
    for j,track in enumerate(("benchmark","experimental")):
        rows=[cell(raw,truth_track=track,view="q3_native",metric=m) for m in metrics]
        axes[0].plot(range(3),[int(r["nonconstant_score_vector"]) for r in rows],ls=("solid","dashed")[j],marker=SHAPES[j],color=COLORS[j],label=track.capitalize())
    axes[0].set_xticks(range(3),["Qseg","SOV’99","Fuzzy"]);axes[0].set_ylabel("Nonconstant scores (of 1,773)")
    axes[0].set_title("A   Fixed-margin permutations",loc="left",fontsize=9);axes[0].legend(fontsize=7,frameon=False)
    raw=[r for r in observations("USX155") if r["series"]=="U1" and r["view"]=="CASP13|invitees_whole_targets_fuller" and r["domain"]=="own" and r["panel"]=="q3" and "|af2_singleseq|" in r["endpoint_or_stratum"]]
    for j,(m,label) in enumerate(zip(["Qseg_range","SOV_range","Fuzzy_range"],["Qseg","SOV’99","Fuzzy"])):
        vals=[r["estimate"] for r in raw if r["metric"]==m and r["estimate"] not in ("","null")]
        assert vals
        ecdf(axes[1],vals,f"{label} (n={len(vals)})",COLORS[j],["-","--",":"][j])
    axes[1].set_title("B   CASP13, single-sequence AF2",loc="left",fontsize=9);axes[1].set_xlabel("Observed range over 200 permutations");axes[1].legend(fontsize=7,frameon=False)
    emit(fig,"USFixedMarginsAtlas")

def annotation_strata():
    fig,axes=plt.subplots(1,3,figsize=(7.25,3.25),layout="constrained")
    for ax,code,title in zip(axes,["US10","US18"],["A   Acquisition strata","B   Boundary radius"]):
        rows=[r for r in observations(code) if r["panel"]=="Q3 agreement"]
        labels=[r["endpoint_or_stratum"].replace("Electron microscopy","EM") for r in rows]
        point_panel(ax,title,rows,labels,("estimate","lower_display","upper_display"),support="support")
    rows=[r for r in observations("USX132") if r["metric"]=="q3 residue agreement"]
    point_panel(axes[2],"C   Masks",rows,[r["condition"].replace("mask_legacy","Legacy").replace("pii_v2","PPII v2").replace("pii_harmonized","Harmonized") for r in rows],("estimate",None,None),support="support")
    for ax in axes:ax.set_xlabel("Q3 agreement")
    from matplotlib.ticker import MaxNLocator
    for ax in axes:ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    axes[2].xaxis.set_major_formatter(lambda x, pos: f"{100*x:.2f}%")
    emit(fig,"USAnnotationStrataAtlas")

def common_class_benchmark():
    fig,axes=plt.subplots(1,3,figsize=(7.2,3),layout="constrained",sharey=True)
    for j,(ax,code) in enumerate(zip(axes,["USX19","USX20","USX21"])):
        raw=observations(code)
        for i,condition in enumerate(("af2_singleseq","msa_colabfold","esmfold")):
            rows=[cell(raw,view="CASP13|public_whole_targets",domain="common",condition=condition,metric=m) for m in ("exact","sov_sov99")]
            assert all(int(r["expected"])==20 and int(r["defined"])==20 for r in rows)
            ax.plot([0,1],[float(r["value"]) for r in rows],marker=SHAPES[i],ls=["-","--",":"][i],color=COLORS[i],label=["AF2 single","AF2 MSA","ESMFold"][i])
        ax.set_xticks([0,1],["Exact","SOV’99"]);ax.set_title(["A   Q3","B   Q5","C   Q8"][j],loc="left")
    axes[0].set_ylabel("Target mean");fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    emit(fig,"USCommonClassAtlas")

def turn_geometry():
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.25),layout="constrained")
    conditions=("af2_single_templates_off_r4_seed20260912","af2_mmseqs_uniref_env_templates_off_r4_seed20260912","esmfold_recycle_4")
    cat=("AD","Pa","Pd");raw=observations("USX212");window=observations("USX213")
    for k,cond in enumerate(conditions):
        for y,metric in enumerate(("turn_exact_recall","subtype_exact_given_detected","pred_unknown_rate")):
            r=cell(raw,panel="post200",analysis="absolute",condition=cond,metric=metric)
            saved_point(axes[0],y+(k-1)*.18,r,("estimate","ci_low","ci_high"),k)
        for y,cl in enumerate(cat):
            r=cell(window,panel="post200",condition=cond,**{"class":cl});saved_point(axes[1],y+(k-1)*.18,r,("f1",None,None),k)
        axes[0].plot([],[],ls="none",marker=SHAPES[k],color=COLORS[k],label=["AF2 single","AF2 MSA","ESMFold"][k])
    axes[0].set_yticks(range(3),["Exact-start recall","Subtype | detected","Unknown rate"])
    axes[1].set_yticks(range(3),[cl+" (n="+cell(window,panel="post200",condition=conditions[0],**{"class":cl})["n_true"]+")" for cl in cat])
    for ax,title,x in zip(axes,["A   Target means","B   Pooled subtype windows"],["Target mean (95% interval)","Window F1"]):
        ax.invert_yaxis();ax.set_xlabel(x);ax.set_title(title,loc="left",fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    emit(fig,"USTurnGeometryAtlas")

def turn_references():
    fig,axes=plt.subplots(1,3,figsize=(7.25,3.15),layout="constrained")
    rows=[r for r in observations("USX215") if r.get("targets_with_sequence_reference")]
    rows.sort(key=lambda r:int(r["cutoff_identity_pct"]));x=[int(r["cutoff_identity_pct"]) for r in rows]
    for j,key in enumerate(("targets_with_sequence_reference","targets_with_mapped_known_windows")):
        axes[0].plot(x,[int(r[key]) for r in rows],ls=("-","--")[j],marker=SHAPES[j],color=COLORS[j],label=("Reference","Mapped windows")[j])
    axes[0].set_title("A   Target support",loc="left",fontsize=9);axes[0].set_ylabel("Targets of 200");axes[0].legend(fontsize=7,frameon=False)
    axes[1].plot(x,[float(r["turn_f1_family_macro"]) for r in rows],marker="o",color=COLORS[0])
    axes[1].fill_between(x,[float(r["turn_f1_family_ci95_low"]) for r in rows],[float(r["turn_f1_family_ci95_high"]) for r in rows],color=COLORS[0],alpha=.18)
    axes[1].set_title("B   Family-mean TURN F1",loc="left",fontsize=9)
    for ax in axes[:2]:ax.set_xticks(x[::2]);ax.set_xlabel("Minimum identity (%)")
    src=observations("USX216");rows=[cell(src,metric=m) for m in ("f1","subtype_exact_accuracy","joint_19class_accuracy")]
    point_panel(axes[2],"C   Paired references",rows,["F1","Subtype","Joint 19"],("mean_family_paired_delta","ci95_percentile_low","ci95_percentile_high"),support="family_count",zero=True)
    axes[2].set_xlabel("Q3-max − sequence")
    emit(fig,"USTurnReferencesAtlas")


def literature_levels():
    """Draw main Figure 6 with a separate mark for the historical spread."""
    import numpy as np
    directory = ROOT / "supplementary/data/cath408_primary"
    def read(name):
        with (directory/name).open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle, delimiter="\t"))

    historical = read("limits_literature_sources.tsv")
    transfer = read("limits_transfer_estimates.tsv")
    means = read("r4_means.tsv")
    observations = read("r4_observations.tsv")
    workspaces = read("limits_historical_workspace_means.tsv")
    models = ("single_r4","msa_r4","esmfold_r4")
    labels = ("AF2 single","AF2 MSA","ESMFold")
    fig, axes = plt.subplots(2,2,figsize=(7.2,7.5),layout="constrained")
    for panel,(ax,metric) in enumerate(zip(axes[0],("q3_exact","q8_exact"))):
        ticks=[]
        if panel==0:
            names=["Random pairs (1994)","PHD (1994)","Homolog pairs (1994)","Practical (2021)","Theoretical (2021)"]
            for j,(row,label) in enumerate(zip(historical[:5],names,strict=True)):
                ticks.append(label)
                if row["lower"]:
                    ax.plot([float(row["lower"]),float(row["upper"])],[j,j],ls="--",lw=2.2,color=".32",zorder=3)
                ax.plot(float(row["estimate"]),j,marker="D",ms=4,mfc="white",mec=".25",ls="none",zorder=4)
        else:
            lo,hi=(float(historical[5][k]) for k in ("lower","upper"));ax.axvspan(lo,hi,color=".87",zorder=0)
        ordered=[]
        for method,label in [("Sequence-selected transfer","Seq transfer (362)"),("Target-informed transfer","Oracle (408)")]:
            ordered.append((cell(transfer,method=method,metric=metric,subset="all408"),label,"#655841"))
        for j,model in enumerate(models):
            ordered.append((cell(means,model=model,metric=metric),labels[j]+" (408)",COLORS[j]))
        for row,label,color in ordered:
            point,lo,hi=(float(row[k]) for k in ("mean","low95","high95"))
            ax.errorbar(point,len(ticks),xerr=[[point-lo],[hi-point]],fmt="o",ms=3.4,capsize=2,color=color)
            ticks.append(label)
        ax.set_yticks(range(len(ticks)),ticks,fontsize=7.3);ax.invert_yaxis();ax.set_xlim(.30,1)
        ax.set_title(("A   Q3 and historical levels","B   Q8 and historical range")[panel],loc="left",fontsize=9)
        ax.set_xlabel("Exact agreement")
    for j,model in enumerate(models):
        values=np.sort([float(row["q3_exact"]) for row in observations if row["model"]==model]);assert len(values)==408
        counts=[sum(values>=cutoff) for cutoff in (.88,.92)]
        axes[1,0].step(np.r_[values[0],values],np.arange(409)/408,where="post",label=f"{labels[j]}: {counts[0]}/{counts[1]}",ls=["-","--",":"][j],color=COLORS[j])
    c,d=axes[1]
    c.set(xlabel="Q3 exact agreement",ylabel="Cumulative fraction",ylim=(0,1.02));c.set_title("C   All 408 domain scores",loc="left",fontsize=9);c.legend(fontsize=7,frameon=False)
    names=[]
    for i,key in enumerate(dict.fromkeys(row["workspace"] for row in workspaces)):
        a=cell(workspaces,workspace=key,model="AF2 MSA");b=cell(workspaces,workspace=key,model="ESMFold")
        names.append(a["label"]+f" ({a['n_targets']}/{b['n_targets']})")
        for j,r in enumerate((a,b)):
            d.plot(float(r["unmasked_target_mean_q3"]),i+(-.12,.12)[j],ls="none",marker=("s","^")[j],color=COLORS[j+1],ms=3.4)
    d.set_yticks(range(len(names)),names,fontsize=6.6);d.invert_yaxis();d.set_xlim(.8,.975);d.set_title("D   Historical workspace means",loc="left",fontsize=9);d.set_xlabel("Q3 · square: MSA / triangle: ESMFold")
    for ax in (axes[0,0],c,d):
        ax.axvline(.88,color=".65",ls="--",lw=.7,zorder=0);ax.axvline(.92,color=".65",ls=":",lw=.7,zorder=0)
    from matplotlib.lines import Line2D
    symbols=[Line2D([],[],ls="--",color=".3",marker="D",markerfacecolor="white",label="Published value / reported spread"),
             Line2D([],[],ls="-",color=COLORS[0],marker="o",label="Current mean / 95% family-bootstrap CI")]
    fig.legend(handles=symbols,loc="outside lower center",ncol=2,frameon=False,fontsize=7.1)
    emit(fig,"US408F6")


def reviewer_panels():
    """Pair registered vector panels at a common reading width; retain source-specific axes."""
    groups = [["USSeedDepth",["US03","USX184"],["Inference-seed dispersion within targets","Registered MSA depth and target means"]],["USFilterSupport",["USIndependentAtlas","USConfidenceAtlas"],["How many families and residues survive filtering?","Pointwise and simultaneous limits in the original post-cutoff panel"]],["USReferenceSearch",["USTaxonomyAtlas","USIdentityLimitsAtlas"],["Selection across CATH levels at fixed identity policy","Strict identity ceilings in the historical S35 panel"]],["USHistoricalSupport",["USX9","USJointHistoryAtlas"],["Within-target reference differences on two historical masks","Model and transfer arms on the registered positions"]],["USExcludedSupport",["USExclusionGeometryAtlas","USCohortSensitivityAtlas"],["Coordinate availability among the excluded domains","Included and excluded cohorts under the same model condition"]],["USScopeTransfer",["USX89","USScopeIdentityAtlas"],["SCOPe family-level transfer and endpoint support","Exclusive identity ceilings and correspondence direction"]],["USAfdbTransfer",["USAfdbFilterAtlas","USAfdbIdentityAtlas"],["Long-range contact AP in both AFDB mapping directions","Q5 agreement under increasing minimum identity"]],["USPeriodControl",["USHistoricalPeriodAtlas","USHistoricalInteractionAtlas"],["Post minus pre within each condition","Post minus pre for the paired condition contrast"]],["USPositionControl",["USX150","USFixedMarginsAtlas"],["Class-label permutations and contingency counts","Position dependence with the margins held fixed"]],["USAddedValue",["USX145","USDiagnosticRefitAtlas"],["Fixed diagnostic model against two external scoring criteria","Refitting, validation strata and transfer between sources"]]]
    for stable, sources, headings in groups:
        pieces = []
        for source, heading in zip(sources, headings):
            with pymupdf.open(OUT / (source + ".pdf")) as plate:
                page = plate[0]
                region = pymupdf.Rect(page.rect)
                # Use the upper row when the same endpoint is repeated across axes.
                # Titles, tick labels and denominators in each selected row are retained.
                if source == "USX145":
                    region.y1 = 255
                if source == "USAfdbFilterAtlas":
                    region.y1 = 183
                if source == "USScopeIdentityAtlas":
                    region.y1 = 183
                pieces.append((source, heading, region))
        width = 520
        heights = [min(rect.height * (width-12) / rect.width, 340) for _, _, rect in pieces]
        book = pymupdf.open()
        page = book.new_page(width=width, height=sum(heights)+52)
        y = 3
        for number, ((source, heading, region), height) in enumerate(zip(pieces, heights), 1):
            page.insert_text((6,y+11), f"{number}.  {heading}", fontsize=10, fontname="hebo",color=(.11,.22,.29))
            y += 19
            with pymupdf.open(OUT / (source+".pdf")) as plate:
                page.show_pdf_page(pymupdf.Rect(6,y,width-6,y+height),plate,0,clip=region)
            y += height+5
        book.save(OUT / (stable+".pdf"),garbage=4,deflate=True,no_new_id=True)
        page.get_pixmap(dpi=220).save(OUT / (stable+".png"))
        book.close()

if __name__=="__main__":
    historical_recycles()
    independent_confidence()
    confidence_bands()
    composition()
    turn_examples()

    comparator_design()
    candidate_pool()
    taxonomy()
    reference_quality()
    confidence_association()
    periods()
    historical_mask()
    geometry_exclusion()
    structural_bridge()
    excluded_vs_oracle()
    exclusion_sensitivity()
    rare_classes()
    membership()
    scope_identity()
    afdb_filters()
    afdb_identity()
    state_support()
    ho_distances()
    corrected_transfer()
    identity_limits()
    information_contacts()
    diagnostic_refit()
    wp07_scores()
    wp07_contrasts()
    perturbation_directions()
    fixed_margins()
    annotation_strata()
    common_class_benchmark()
    turn_geometry()
    turn_references()
    literature_levels()
    reviewer_panels()
