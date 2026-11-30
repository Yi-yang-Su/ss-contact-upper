#!/usr/bin/env python3
import argparse,csv,hashlib,json,platform
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def count_field(rows,key): return dict(sorted(Counter((r.get(key,'').strip() or '[blank]') for r in rows).items()))
def main():
 ap=argparse.ArgumentParser(description='Reproducible row-level and categorical audit of the apo/holo zero-inclusion screen; does not claim human adjudication.')
 ap.add_argument('--input-tsv',required=True); ap.add_argument('--tier1-status',required=True); ap.add_argument('--reviewer1-status',required=True); ap.add_argument('--reviewer2-template',required=True); ap.add_argument('--out-dir',required=True)
 a=ap.parse_args(); inp=Path(a.input_tsv); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
 with inp.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f,delimiter='\t'))
 if not rows: raise SystemExit('Input TSV is empty')
 if len({r['candidate_id'] for r in rows})!=len(rows): raise SystemExit('candidate_id is not unique')
 if any(r.get('decision','').strip()!='excluded' for r in rows): raise SystemExit('Input contains non-excluded rows; inspect before calling this a zero-inclusion audit')
 tier=json.loads(Path(a.tier1_status).read_text()); r1=json.loads(Path(a.reviewer1_status).read_text())
 with Path(a.reviewer2_template).open(newline='',encoding='utf-8-sig') as f: r2rows=list(csv.DictReader(f,delimiter='\t'))
 review_fields=['apo_state_evidence','holo_state_evidence','state_review_status','assembly_review_status','assembly_comparable','assembly_source','ligand_role','polymer_partner_review','construct_status','common_mask_status','family_id','reviewer_decision','reviewer_name','review_date','review_notes']
 r2filled={k:sum(bool(str(r.get(k,'')).strip()) for r in r2rows) for k in review_fields if r2rows and k in r2rows[0]}
 export_fields=['candidate_id','uniprot','apo_structure_id','holo_structure_id','biological_evidence_class','biological_basis','apo_state_evidence','holo_state_evidence','functional_ligand_status','functional_ligand_ids','polymer_partner_status','assembly_comparable','construct_status','quality_gate','common_mask_candidate_status','formal_common_mask_status','decision','exclusion_or_block_reason','evidence_references']
 exp=out/'zero_inclusion_exclusions.tsv'
 with exp.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=export_fields,delimiter='\t',lineterminator='\n',extrasaction='ignore'); w.writeheader(); w.writerows(rows)
 report={'generated_at_utc':datetime.now(timezone.utc).isoformat(),'python':platform.python_version(),'command':f'python3 {Path(__file__)} --input-tsv {inp} --tier1-status {a.tier1_status} --reviewer1-status {a.reviewer1_status} --reviewer2-template {a.reviewer2_template} --out-dir {out}','input_rows':len(rows),'unique_candidate_ids':len({r['candidate_id'] for r in rows}),'zero_inclusion':True,'tier1_confirmed_pairs':tier.get('tier1_pairs'),'formal_metrics_allowed':tier.get('formal_metrics_allowed'),'decision_counts':count_field(rows,'decision'),'exclusion_or_block_reason_counts':count_field(rows,'exclusion_or_block_reason'),'apo_state_counts':count_field(rows,'apo_state_evidence'),'holo_state_counts':count_field(rows,'holo_state_evidence'),'functional_ligand_status_counts':count_field(rows,'functional_ligand_status'),'polymer_partner_status_counts':count_field(rows,'polymer_partner_status'),'assembly_comparable_counts':count_field(rows,'assembly_comparable'),'construct_status_counts':count_field(rows,'construct_status'),'quality_gate_counts':count_field(rows,'quality_gate'),'common_mask_candidate_counts':count_field(rows,'common_mask_candidate_status'),'formal_common_mask_counts':count_field(rows,'formal_common_mask_status'),'reviewer1':{'status':r1.get('state'),'identity':r1.get('reviewer'),'decision_counts':r1.get('full',{}).get('decision_counts'),'human_independent_review':False},'reviewer2':{'template_rows':len(r2rows),'populated_judgement_fields':r2filled,'human_submission_present':False},'interpretation':'This is a machine-generated conservative screening/exclusion decomposition, not two-human adjudication. Automated exclusions are not independently verified biological negatives. No paired effect is estimable at zero Tier-1 pairs.','inputs':{},'outputs':{},'script_sha256':sha(Path(__file__))}
 for label,p in [('adjudication_tsv',inp),('tier1_status',Path(a.tier1_status)),('reviewer1_status',Path(a.reviewer1_status)),('reviewer2_template',Path(a.reviewer2_template))]: report['inputs'][label]={'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
 report['outputs'][str(exp)]={'sha256':sha(exp),'bytes':exp.stat().st_size}
 jp=out/'zero_inclusion_audit.json'
 md=out/'README.md'; lines=['# Apo/holo zero-inclusion audit','',f"Generated UTC: {report['generated_at_utc']}",'',f"Candidates: {len(rows)}; excluded: {len(rows)}; Tier-1: {tier.get('tier1_pairs')}; formal paired metrics allowed: {tier.get('formal_metrics_allowed')}.",'','This is an automated conservative screening decomposition, not independent human adjudication. Automated exclusion is not a confirmed biological negative. No paired effect is estimable.','', '## Mutually exclusive exclusion/block reasons','', '| Reason | Candidates |','|---|---:|']
 for k,v in report['exclusion_or_block_reason_counts'].items(): lines.append(f'| {k.replace("|","/")} | {v} |')
 lines += ['', '## Gate summaries','']
 for label,key in [('Apo state','apo_state_counts'),('Holo state','holo_state_counts'),('Functional ligand','functional_ligand_status_counts'),('Polymer partner','polymer_partner_status_counts'),('Assembly comparability','assembly_comparable_counts'),('Construct','construct_status_counts'),('Quality gate','quality_gate_counts'),('Common-mask candidate','common_mask_candidate_counts'),('Formal common mask','formal_common_mask_counts')]:
  lines.append(f"- {label}: "+'; '.join(f'{k}={v}' for k,v in report[key].items()))
 lines += ['', '## Reviewer status','',f"- Reviewer 1 artifact identity: {r1.get('reviewer')}; this audit does not count it as human independent review.",f"- Reviewer 2 template rows: {len(r2rows)}; populated judgement fields: {sum(r2filled.values())}.",'- Independent human review and adjudicator sign-off remain required for Tier-1 promotion.','', '## Reproduction and provenance','',f"- Script: {Path(__file__)}",f"- Script SHA-256: {sha(Path(__file__))}",'- Input and output SHA-256 values: companion zero_inclusion_audit.json','- Row-level excluded candidates and evidence references: zero_inclusion_exclusions.tsv']
 md.write_text('\n'.join(lines)+'\n',encoding='utf-8'); report['outputs'][str(md)]={'sha256':sha(md),'bytes':md.stat().st_size}; jp.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8'); (out/'zero_inclusion_audit.sha256').write_text(f'{sha(jp)}  {jp.name}\n',encoding='utf-8')
 done=out/'.zero_inclusion_audit.done'; done.write_text(report['generated_at_utc']+'\n',encoding='utf-8')
 print(json.dumps({'state':'complete_screening_audit_not_human_adjudication','rows':len(rows),'tier1_pairs':tier.get('tier1_pairs'),'reasons':report['exclusion_or_block_reason_counts'],'out_dir':str(out)},ensure_ascii=False))
if __name__=='__main__': main()
