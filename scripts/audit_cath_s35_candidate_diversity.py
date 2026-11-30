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
def read_fasta(p):
 seqs={}; key=None; chunks=[]
 with p.open() as f:
  for line in f:
   line=line.strip()
   if not line: continue
   if line.startswith('>'):
    if key is not None: seqs[key]=''.join(chunks)
    key=line[1:].split('|',1)[0]; chunks=[]
    if key in seqs: raise ValueError('Duplicate FASTA id: '+key)
   else: chunks.append(line)
  if key is not None: seqs[key]=''.join(chunks)
 return seqs
def main():
 ap=argparse.ArgumentParser(description='Audit CATH S35 sequence-cluster redundancy among one-per-H-level candidates; S35 is not a curated biological family label.')
 ap.add_argument('--input-tsv',required=True); ap.add_argument('--input-fasta',required=True); ap.add_argument('--out-dir',required=True)
 a=ap.parse_args(); tsv=Path(a.input_tsv); fasta=Path(a.input_fasta); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
 with tsv.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f,delimiter='\t'))
 if not rows: raise SystemExit('Empty candidate TSV')
 ids=[r['domain_id'] for r in rows]
 if len(ids)!=len(set(ids)): raise SystemExit('Duplicate domain_id in TSV')
 seqs=read_fasta(fasta)
 if set(ids)!=set(seqs): raise SystemExit(f'TSV/FASTA ID mismatch: tsv_only={len(set(ids)-set(seqs))}, fasta_only={len(set(seqs)-set(ids))}')
 bad=[r['domain_id'] for r in rows if not r.get('s35','').strip() or len(seqs[r['domain_id']])!=int(r['sequence_length'])]
 if bad: raise SystemExit('Missing S35 or sequence-length mismatch: '+','.join(bad[:10]))
 groups={}
 for r in rows: groups.setdefault(r['s35'].strip(),[]).append(r)
 reps=[]
 for s35,grp in sorted(groups.items(),key=lambda x:x[0]):
  r=min(grp,key=lambda x:x['domain_id']); reps.append(r)
 sizes=Counter(len(g) for g in groups.values())
 tsvo=out/'s35_proxy_representatives.tsv'; fastao=out/'s35_proxy_representatives.fasta'; disto=out/'s35_cluster_size_distribution.tsv'
 fields=list(rows[0].keys())
 with tsvo.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n'); w.writeheader(); w.writerows(reps)
 with fastao.open('w',encoding='utf-8') as f:
  for r in reps: f.write('>'+r['domain_id']+'|s35='+r['s35']+'|hlevel='+r['cath_h_level']+'\n'+seqs[r['domain_id']]+'\n')
 with disto.open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(['members_per_s35_cluster','cluster_count']); w.writerows(sorted(sizes.items()))
 now=datetime.now(timezone.utc).isoformat(); script=Path(__file__)
 record={'generated_at_utc':now,'python':platform.python_version(),'command':f'python3 {script} --input-tsv {tsv} --input-fasta {fasta} --out-dir {out}','input_rows':len(rows),'unique_hlevel_count':len(set(r['cath_h_level'] for r in rows)),'unique_s35_sequence_cluster_count':len(groups),'largest_s35_cluster_size':max(len(g) for g in groups.values()),'smallest_s35_cluster_size':min(len(g) for g in groups.values()),'cluster_size_frequency':{str(k):v for k,v in sorted(sizes.items())},'representative_rule':'lexicographically smallest domain_id per S35 identifier; deterministic; no performance-based selection','interpretation_boundary':'S35 is a sequence-identity clustering proxy, not a curated family label, not proof of evolutionary independence, and not novelty. Historical sequence/template screening and family adjudication remain required.','inputs':{str(tsv):{'sha256':sha(tsv),'bytes':tsv.stat().st_size},str(fasta):{'sha256':sha(fasta),'bytes':fasta.stat().st_size}},'outputs':{}}
 for p in [tsvo,fastao,disto]: record['outputs'][str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
 record['script_sha256']=sha(script); jp=out/'s35_proxy_audit.json'; jp.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8'); (out/'.s35_proxy_audit.done').write_text(now+'\n',encoding='utf-8'); print(json.dumps({'rows':len(rows),'s35_clusters':len(groups),'max_cluster':max(len(g) for g in groups.values()),'out_dir':str(out),'script_sha256':record['script_sha256']},ensure_ascii=False))
if __name__=='__main__': main()
