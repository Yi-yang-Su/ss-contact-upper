#!/usr/bin/env python3
"""Create a versioned 18-class + Other label audit from an existing coordinate-derived turn-window table.
This is CPU-only; it never changes the source table or invokes a predictor.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def read_tsv(p):
 with open(p,newline='',encoding='utf-8') as f: return list(csv.DictReader(f,delimiter='\t'))
def write_tsv(p,rows,fields):
 with open(p,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(rows)
def num(x):
 try:
  v=float(x); return v if math.isfinite(v) else None
 except (TypeError,ValueError): return None
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--input-windows',type=Path,required=True)
 ap.add_argument('--vendor-library',type=Path,required=True)
 ap.add_argument('--plan',type=Path,required=True)
 ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--limit-targets',type=int,default=8)
 a=ap.parse_args(); out=a.out.resolve()
 if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output is nonempty: {out}')
 out.mkdir(parents=True,exist_ok=True)
 spec=importlib.util.spec_from_file_location('turn_vendor',a.vendor_library.resolve()); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
 lib=mod.define_turn_library(); cutoff=float(mod.TURN_DIST_CUTOFF)
 labels=[]
 angle_names=['omega_1_2','phi2','psi2','omega_2_3','phi3','psi3','omega_3_4']
 medoids={k:[float(lib[k][n]) for n in ['medoid_omega2','medoid_phi2','medoid_psi2','medoid_omega3','medoid_phi3','medoid_psi3','medoid_omega4']] for k in lib}
 medoid_path=out/'turn18_medoids.json'
 medoid_path.write_text(json.dumps({'schema':'turn18_medoid_angles_v1','vendor_script_sha256':sha(a.vendor_library),'cutoff_D':cutoff,'angle_order':angle_names,'medoids':medoids},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 src=read_tsv(a.input_windows); targets=sorted({r['target_id'] for r in src})[:a.limit_targets]; selected=[r for r in src if r['target_id'] in set(targets)]
 if not selected: raise RuntimeError('No source rows selected')
 outrows=[]
 for r in selected:
  reason=''; label='unknown'; subtype=''; dmin=None; best=''
  dssp=(r.get('raw_dssp4') or '').strip()
  modeled=(r.get('modeled_mask4') or '').strip()
  geom=[num(r.get(k)) for k in angle_names]; ca=num(r.get('ca1_ca4_angstrom'))
  # Preserve existing uncertainty; missing/ambiguous evidence never becomes a negative.
  if r.get('label')=='unknown' or modeled!='1111' or len(dssp)!=4 or r.get('unknown_reason') or r.get('dssp_unknown_reason'):
   label='unknown'; reason='source_unknown_or_incomplete_evidence'
  elif any(v is None for v in geom) or ca is None:
   label='unknown'; reason='required_geometry_missing'
  elif dssp[1] in 'HGIE' or dssp[2] in 'HGIE':
   label='non_turn'; reason='middle_residue_regular_secondary_structure_excluded'
  elif ca>7.0:
   label='non_turn'; reason='ca1_ca4_above_7A'
  else:
   distances={k:sum(2.0*(1.0-math.cos(math.radians(x-y))) for x,y in zip(geom,vec))/7.0 for k,vec in medoids.items()}
   best=min(distances,key=lambda k:(distances[k],k)); dmin=distances[best]
   label='turn'
   if dmin<=cutoff: subtype=best; reason='geometry_positive_assigned_to_nearest_turn18_medoid'
   else: subtype='Other'; reason='geometry_positive_outside_all_turn18_medoid_cutoffs'
  outrows.append({'target_id':r['target_id'],'condition':r['condition'],'structure_role':r['structure_role'],
   'window_start_1based':r['window_start_1based'],'window_seq':r['window_seq'],
   'legacy_label_preserved':r['label'],'legacy_turn18_preserved':r.get('turn18',''),
   'label':label,'turn18_or_other':subtype,'label_reason':reason,
   'raw_dssp4':dssp,'modeled_mask4':modeled,'ca1_ca4_angstrom':r.get('ca1_ca4_angstrom',''),
   **{k:r.get(k,'') for k in angle_names},'nearest_medoid_D': '' if dmin is None else f'{dmin:.12g}',
   'nearest_medoid_type':best,'turn18_cutoff_D':f'{cutoff:.12g}'} )
 fields=list(outrows[0])
 output=out/'turn_windows_turn18_other_v1.tsv';write_tsv(output,outrows,fields)
 counts=Counter((x['structure_role'],x['label'],x['turn18_or_other'] or '<none>') for x in outrows)
 summary={'schema':'turn18_other_reclassification_summary_v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
  'input_path':str(a.input_windows.resolve()),'input_sha256':sha(a.input_windows),'vendor_script':str(a.vendor_library.resolve()),
  'vendor_script_sha256':sha(a.vendor_library),'plan_path':str(a.plan.resolve()),'plan_sha256':sha(a.plan),
  'target_limit':a.limit_targets,'targets':targets,'input_rows_selected':len(selected),'output_rows':len(outrows),
  'definitions':{'window':'existing coordinate-derived four-residue rows; source continuity/mask retained',
   'umbrella_turn':'modeled_mask4=1111, valid geometry, CA1-CA4 <= 7 A, and middle DSSP states not in H/G/I/E',
   'subtype':'nearest of frozen 18 medoid angle vectors using mean 2*(1-cos(delta_rad)) over seven omega/phi/psi angles; assign only when D <= vendor TURN_DIST_CUTOFF',
   'other':'umbrella-positive window with nearest-medoid D above cutoff','unknown':'source unknown/incomplete or required geometry absent',
   'classic_type':'not supplied by this output; legacy previous_class is not treated as canonical classical type'},
  'cutoff_D':cutoff,'counts':{'|'.join(k):v for k,v in sorted(counts.items())},
  'output_sha256':sha(output),'medoid_manifest':str(medoid_path),'medoid_manifest_sha256':sha(medoid_path),
  'python':platform.python_version(),'execution':'single-process CPU; no GPU/model inference'}
 (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 (out/'run_manifest.json').write_text(json.dumps({'schema':'turn18_other_reclassification_run_v1','inputs':{str(a.input_windows.resolve()):sha(a.input_windows),str(a.vendor_library.resolve()):sha(a.vendor_library),str(a.plan.resolve()):sha(a.plan)},'outputs':{'turn_windows_turn18_other_v1.tsv':sha(output),'turn18_medoids.json':sha(medoid_path),'summary.json':sha(out/'summary.json')},'summary_path':str(out/'summary.json')},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'state':'awaiting_independent_validation','targets':len(targets),'rows':len(outrows),'counts':summary['counts'],'out':str(out)},ensure_ascii=False))
if __name__=='__main__': main()
