#!/usr/bin/env python3
import argparse, csv, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
FIELDS = ['apo_state_evidence','holo_state_evidence','state_review_status','assembly_review_status','assembly_comparable','assembly_source','ligand_role','polymer_partner_review','construct_status','common_mask_status','family_id','reviewer_decision','reviewer_name','review_date','review_notes']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def read_json(p): return json.loads(p.read_text(encoding='utf-8'))
def tsv_counts(p):
 with p.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f,delimiter='\t'))
 return {'rows':len(rows),'nonempty_decision_fields':{k:sum(bool(str(r.get(k,'')).strip()) for r in rows) for k in FIELDS if rows and k in rows[0]}}
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--project-root',default='./research')
 ap.add_argument('--audit-dir',default='homologous_structure_ceiling/model_runs/afdb_consistency/apo_holo_candidate_audit/formal_pair_audit_20261013')
 ap.add_argument('--out-dir',default='docs/apo_holo_review_audit')
 ap.add_argument('--timestamp',default=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
 a=ap.parse_args(); root=Path(a.project_root); d=root/a.audit_dir; out=root/a.out_dir; out.mkdir(parents=True,exist_ok=True)
 files={'reviewer1_status':d/'reviewer_submissions/reviewer_1_submission_status.json','reviewer1_submission':d/'reviewer_submissions/reviewer_1_full_v1.tsv','reviewer1_template':d/'reviewer_templates/reviewer_1.tsv','reviewer2_template':d/'reviewer_templates/reviewer_2.tsv','adjudication_status':d/'evidence_enrichment_20261013/adjudication/adjudication_status.json','adjudication_tsv':d/'evidence_enrichment_20261013/adjudication/apo_holo_biological_adjudication.tsv','tier1_status':d/'tier1_validation/tier1_validation_status.json'}
 missing=[k for k,p in files.items() if not p.exists()]
 if missing: raise SystemExit('Missing required evidence files: '+','.join(missing))
 r1=read_json(files['reviewer1_status']); adj=read_json(files['adjudication_status']); tier=read_json(files['tier1_status'])
 counts={k:tsv_counts(files[k]) for k in ['reviewer1_submission','reviewer1_template','reviewer2_template','adjudication_tsv']}; r2judge=counts['reviewer2_template']['nonempty_decision_fields']
 report={'generated_at_utc':datetime.now(timezone.utc).isoformat(),'project_root':str(root),'audit_dir':str(d),'source_sha256':{k:sha(p) for k,p in files.items()},'reviewer1':{'status':r1.get('state'),'identity_label':r1.get('reviewer'),'decision_counts':r1.get('full',{}).get('decision_counts'),'state_counts':r1.get('full',{}).get('state_counts'),'rows':counts['reviewer1_submission']['rows'],'interpretation':'Submission identifies reviewer as Codex_biochemistry_reviewer_1; treat as automated/model-assisted preliminary screening, not independent human review.'},'reviewer2':{'template_rows':counts['reviewer2_template']['rows'],'nonempty_judgement_fields':r2judge,'interpretation':'No Reviewer 2 judgement is present in the template; independent second review is outstanding.'},'adjudication':{'status':adj.get('state'),'rows':adj.get('rows'),'decision_counts':adj.get('decision_counts'),'apo_state_counts':adj.get('apo_state_counts'),'holo_state_counts':adj.get('holo_state_counts'),'formal_common_mask_unblocked':adj.get('formal_common_mask_unblocked'),'interpretation':'The conservative adjudication table is a screening artifact; it does not establish human dual-review consensus.'},'tier1':{'status':tier.get('state'),'pairs':tier.get('tier1_pairs'),'excluded':tier.get('excluded'),'formal_metrics_allowed':tier.get('formal_metrics_allowed')},'conclusion':'Tier-1 confirmed pairs remain 0. Do not compute or report a formal apo/holo paired effect. Preserve automated exclusions as screening evidence; reopen only after independent human review and adjudication with source-linked evidence.'}
 jp=out/('apo_holo_review_evidence_'+a.timestamp+'.json'); mp=out/('apo_holo_review_evidence_'+a.timestamp+'.md')
 jp.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 lines=['# Apo/holo review evidence audit','',f"Generated UTC: {report['generated_at_utc']}",'',f"- Reviewer 1 record: {report['reviewer1']['identity_label']}; {report['reviewer1']['rows']} rows. This is not counted as independent human review.",f"- Reviewer 2: {report['reviewer2']['template_rows']} template rows; {sum(r2judge.values())} populated judgement fields.",f"- Conservative screening/adjudication: {adj.get('decision_counts')}; Tier-1 pairs: {tier.get('tier1_pairs')}.",'',report['conclusion'],'','## Provenance','', 'SHA-256 values for all input status and TSV files are recorded in the companion JSON.']
 mp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print(json.dumps({'json':str(jp),'markdown':str(mp),'tier1_pairs':tier.get('tier1_pairs'),'reviewer1_label':r1.get('reviewer'),'reviewer2_judgement_fields':sum(r2judge.values()),'adjudication_counts':adj.get('decision_counts')},ensure_ascii=False))
if __name__=='__main__': main()
