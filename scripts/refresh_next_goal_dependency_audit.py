#!/usr/bin/env python3
"""Refresh a compact, timestamped dependency audit for the current project goal."""
from __future__ import annotations
import datetime as dt, hashlib, json, os, pathlib, subprocess

ROOT=pathlib.Path("./research")
LOGS=ROOT/"logs"
def utc(): return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def readj(p):
    try:return json.loads(pathlib.Path(p).read_text())
    except Exception as e:return {"_read_error":repr(e)}
def brief_task(k,v):
    s=v.get("summary",{})
    keep=("stage","updated_at_utc","pid","process_alive","expected_queries","queries_completed","hit_rows",
          "queries_with_hits","queries_without_threshold_hits","strict_novelty_validated_families",
          "confirmed_apo_holo_pairs","entities_completed","entities_total","unique_entries",
          "eligible_construct_entities","archive_bytes","human_review_received","state")
    return {"state":v.get("state"),"stage":v.get("stage"),"path":v.get("path"),
            "summary":{x:s[x] for x in keep if x in s}}
def main():
    generated=utc()
    agg=readj(LOGS/"extended_experiments_status_summary.json")
    gate=readj(LOGS/"goal_completion_gate_audit.json")
    exp=agg.get("experiments",{})
    selected={k:brief_task(k,v) for k,v in exp.items()
              if any(t in k.lower() for t in ("novel_family","apo_holo"))}
    aux={}
    paths={
      "envdb":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/search_colabfold_envdb_202108/status_summary.json",
      "uniref":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/search_uniref30_2103/status_summary.json",
      "pfam_progress":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/supplemental_pfam_source_20261015/progress_status_summary.json",
      "pfam_archives":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/supplemental_pfam_source_20261015/archives/status_summary.json",
      "cath_s100_progress":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/download_progress.json",
      "cath_v43_progress":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_v43_pre2019_20261015/download_progress.json",
      "cath43_overlap":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_v43_temporal_bridge_20261015/status_summary.json",
      "cath44_candidate_build":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/candidate_manifest_20261015/candidate_build_status.json",
      "cath_s100_source_provenance":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/source_provenance.json",
      "cath_s100_integrity_audit":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/cath_s100_integrity_audit.json",
      "cath_s100_candidate_run_manifest":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/candidate_manifest_s100_filtered_20261015/candidate_build_run_manifest.json",
      "cath_s100_candidate_validation_manifest":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/candidate_manifest_s100_filtered_20261015/candidate_build_validation_manifest.json",
      "cath_s100_expanded_candidate_build":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/candidate_manifest_s100_filtered_20261015/candidate_build_status.json",
      "cath_s100_expanded_candidate_validation":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/candidate_manifest_s100_filtered_20261015/candidate_build_validation.json",
      "cath_s100_expanded_search_queue":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/candidate_manifest_s100_filtered_20261015/expanded_cath_s100_historical_searches_20261015/expanded_search_status.json",
      "cath_s100_expanded_search_manifest":ROOT/"homologous_structure_ceiling/model_runs/novel_family_expansion_20261014/candidate_capacity_audit/cath_s100_source_20261015/candidate_manifest_s100_filtered_20261015/expanded_cath_s100_historical_searches_20261015/expanded_search_run_manifest.json",
      "apo_handoff":ROOT/"homologous_structure_ceiling/model_runs/afdb_consistency/apo_holo_candidate_audit/handoff_20261014/handoff_status_summary.json"}
    for k,p in paths.items():
        if p.exists():aux[k]={"path":str(p),"data":readj(p)}
        else:aux[k]={"path":str(p),"exists":False}
    nvs=aux.get("envdb",{}).get("data",{})
    processes={}
    for pid in [nvs.get("pid"), (aux.get("pfam_progress",{}).get("data",{}).get("pid")),
                (aux.get("cath_s100_progress",{}).get("data",{}).get("pid")),
                (aux.get("cath_v43_progress",{}).get("data",{}).get("pid")),
                (aux.get("cath_s100_expanded_search_queue",{}).get("data",{}).get("pid"))]:
        if pid:
            try:os.kill(int(pid),0);alive=True
            except OSError:alive=False
            processes[str(pid)]={"alive":alive}
    ps=subprocess.run(["bash","-lc","ps -eo pid,stat,etime,pcpu,cmd | grep -E '[d]ownload_cath_s100_source|[d]ownload_pfam_archives|[r]un_novel_family_envdb|[r]un_expanded_cath_s100_historical_searches'"],text=True,capture_output=True)
    try:gpu=subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.used,memory.total,utilization.gpu","--format=csv,noheader"],text=True,capture_output=True,timeout=20).stdout.strip().splitlines()
    except Exception as e:gpu=[f"unavailable: {e!r}"]
    frameworks=[
      "docs/manuscripts/BIOMOLECULES_MANUSCRIPT_FRAMEWORK.md",
      "docs/manuscripts/PROTEINS_MANUSCRIPT_FRAMEWORK.md",
      "docs/manuscripts/COMMUNICATIONS_BIOLOGY_MANUSCRIPT_FRAMEWORK.md",
      "docs/manuscripts/FRONTIERS_PROTEIN_BIOINFORMATICS_MANUSCRIPT_FRAMEWORK.md",
      "docs/manuscripts/PSB_CONFERENCE_MANUSCRIPT_FRAMEWORK.md"]
    shared="docs/manuscripts/SHARED_EVIDENCE_AND_PLACEHOLDER_REGISTRY.md"
    bench=[]
    for stem in ["secondary_structure_prediction_summary","contact_prediction_summary","completed_experiment_summary"]:
        for ext in [".md",".xlsx",".docx"]:
            p=ROOT/"benchmark_summary_files"/(stem+ext)
            bench.append({"path":str(p),"exists":p.exists(),"bytes":p.stat().st_size if p.exists() else None,"sha256":sha(p) if p.exists() else None})
    assets=[]
    for rel in frameworks+[shared,"docs/manuscripts/INFERENCE_INFORMATION_QINF_QSEG_AFDB_MANUSCRIPT_CHAPTER.md"]:
        p=ROOT/rel;assets.append({"path":str(p),"exists":p.exists(),"bytes":p.stat().st_size if p.exists() else None,"sha256":sha(p) if p.exists() else None})
    data={"generated_at_utc":generated,"project_root":str(ROOT),"audit_script_sha256":sha(pathlib.Path(__file__)),
      "aggregate":{"updated_at":agg.get("updated_at"),"experiment_count":agg.get("experiment_count"),
        "material_signature":agg.get("material_signature"),"state_counts":agg.get("state_counts"),
        "changed_experiments":agg.get("changed_experiments")},
      "gate":{"generated_at_utc":gate.get("generated_at_utc"),"state":gate.get("state"),
        "completion_claim_allowed":gate.get("completion_claim_allowed"),"gate_results":gate.get("gates")},
      "selected_tasks":selected,"auxiliary_status_files":aux,"process_probe":processes,
      "relevant_process_ps":ps.stdout.strip(),"gpu_probe":gpu,
      "paper_and_benchmark_assets":assets+bench,
      "interpretation_boundaries":[
        "The two-family post cohort remains descriptive. The existing 29-query screen and the 556 one-per-CATH-H-level S100 candidates are candidate sets, not 30 validated independent novel families.",
        "A sequence-screen no-hit means no hit detected under the locked operational thresholds and indexed snapshots only; it does not prove no remote homolog or no training exposure.",
        "CATH S100, CATH taxonomy and recent PDB release dates are candidate-discovery evidence only, not proof of training exclusion.",
        "CATH v4.3 overlap is a retrospective taxonomy comparison; its 2019 release timing cannot establish the 2018-04-30 model-cutoff family inventory.",
        "Apo/holo has zero confirmed Tier-1 pairs until genuine independent reviewers/adjudicator provide auditable decisions; do not infer those decisions.",
        "No additional GPU inference should start until candidate families pass validation and current GPU utilization is checked."
      ]}
    stamp=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outj=LOGS/f"next_goal_status_summary_{stamp}.json"
    outj.write_text(json.dumps(data,indent=2)+"\n")
    md=["# Next-goal state and dependency audit","",f"Generated (UTC): {generated}","",
      f"Aggregate: {data['aggregate']['experiment_count']} registered tasks; aggregate timestamp {data['aggregate']['updated_at']}; state counts recorded below.",
      f"Goal gate: {data['gate']['state']}; completion allowed={data['gate']['completion_claim_allowed']}.","",
      "## Active CPU/network work"]
    for name in ("envdb","pfam_progress","pfam_archives","cath_s100_progress","cath_s100_source_provenance","cath_s100_expanded_candidate_build","cath_s100_expanded_candidate_validation","cath_s100_expanded_search_queue","cath_v43_progress","cath43_overlap","cath44_candidate_build"):
        item=aux.get(name,{})
        d=item.get("data",{})
        md.append(f"- {name}: state={d.get('state','not available')}; updated={d.get('updated_at_utc',d.get('updated_at','unknown'))}; PID={d.get('pid','unknown')}; details={item.get('path')}")
    md += ["","## External apo/holo review","- 114 construct entities have context metadata; confirmed Tier-1 pairs remain 0. The 1011-row review queue and independent Reviewer A/B forms are handoff material, not completed human review. See the source handoff archive and status JSON.","",
      "## GPU snapshot",""]
    md += [f"- {line}" for line in gpu]
    md += ["","## Reproduction assets",""]
    md += [f"- {a['path']}: exists={a['exists']}, SHA-256={a['sha256']}" for a in assets]
    md += ["","## Benchmark files",""]
    md += [f"- {a['path']}: exists={a['exists']}, bytes={a['bytes']}, SHA-256={a['sha256']}" for a in bench]
    md += ["","## Interpretation limits",""]+[f"- {x}" for x in data["interpretation_boundaries"]]
    md += ["","## Source status paths",""]+[f"- {k}: {v['path']}" for k,v in aux.items()]
    outmd=ROOT/"docs"/f"NEXT_GOAL_EXECUTION_STATUS_{stamp}.md"
    outmd.write_text("\n".join(md)+"\n")
    print(json.dumps({"json":str(outj),"markdown":str(outmd),"generated_at_utc":generated,"aggregate_timestamp":agg.get("updated_at"),"task_count":agg.get("experiment_count"),"gpu":gpu}))
if __name__=="__main__":main()
