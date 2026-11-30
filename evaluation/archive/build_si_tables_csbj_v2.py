"""TS02 B: lossless source-bound SI formatting; no statistical recomputation."""
from pathlib import Path
import csv,json,hashlib,collections,re
from openpyxl import Workbook,load_workbook
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.utils import get_column_letter
S=Path(__file__).resolve().parents[1]
R=S/'review/codex_ts02/02B'; O=S/'tables/publication/csbj_v2_si'
P=Path('./research/postprocessed_20261127/csbj_revision_tables_v1')
O.mkdir(exist_ok=True);R.mkdir(parents=True,exist_ok=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig'),delimiter='\t'))
def write(p,rs,keys=None):
 keys=keys or list(dict.fromkeys(k for r in rs for k in r))
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,keys,delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rs)
def bound(p,selected=None,section=''):
 source=read(p); hh=sha(p)
 if selected is None:selected=list(enumerate(source,1))
 return [dict(r,ts02_section=section,ts02_source_path=str(p),ts02_source_sha256=hh,ts02_source_data_row=str(i)) for i,r in selected]
idx=read(S/'tables/publication/TABLE_INDEX.tsv');audit=[];packs=[]
conflicts={'US-BRANCHES','US-PRECISION','US-LIMITS','US-XBENCH-A','US-XBENCH-B'}
for rec in idx:
 tid=rec['table_id'];sp=S/rec['full_precision_source'];ep=S/rec['editable_table']
 a=dict(table_id=tid,full_precision_source=str(sp),existing_tsv=str(ep),status='exists' if ep.exists() else 'missing',source_sha256=sha(sp) if sp.exists() else '',output_plan='',notes='')
 if not sp.exists():
  a.update(status='data_missing',output_plan='Await Claude source adjudication');audit.append(a);continue
 src=read(sp);ed=read(ep) if ep.exists() else []
 keys=list(src[0]);lookup=collections.defaultdict(list)
 for i,r in enumerate(src,1):lookup[tuple(r.get(k,'') for k in keys)].append(i)
 selected=[];errors=0
 for r in ed:
  k=tuple(r.get(k,'') for k in keys)
  if lookup[k]:selected.append((lookup[k][0],src[lookup[k][0]-1]))
  else:errors+=1
 if errors or not ed:
  inc=json.loads(rec['include']);exc=json.loads(rec['exclude'])
  def match(r,fil):return all(r.get(k) in (v if isinstance(v,list) else [v]) for k,v in fil.items())
  selected=[(i,r) for i,r in enumerate(src,1) if match(r,inc) and not(exc and match(r,exc))]
  a['notes']='Rebuilt from declared full-precision source; editable projection omitted/changed source columns.' if errors else 'Rebuilt from source.'
 assert len(selected)==int(rec['rows']),(tid,len(selected),rec['rows'])
 a['status']='needs_format' if not {'ts02_source_path','ts02_source_sha256'}<=set(ed[0] if ed else {}) else 'exists'
 outid=tid+'-LEGACY' if tid in conflicts else tid
 a['output_plan']=outid+'_csbj_v2.tsv/.md'
 if tid in conflicts:a['notes']+=' Stable-ID meaning changed in task sheet; legacy table retained separately, not silently replaced.'
 audit.append(a)
 packs.append((outid,rec['blueprint']+'; '+rec['analysis'],bound(sp,selected,'legacy_index'),rec['population']+' '+rec['statistical_design']))
write(R/'si_table_audit.tsv',audit)
def add(tid,title,paths,note=''):
 rs=[]
 for p in paths:
  p=Path(p);rs+=bound(p,section=p.stem)
 packs.append((tid,title,rs,note))
C=S/'supplementary/data/cath408_primary'
add('US-BRANCHES','Eleven-condition means and four-recycle observations',[C/'eleven_condition_means.tsv',C/'r4_observations.tsv'],'TS02 requested meaning. Original denominator table retained as US-BRANCHES-LEGACY.')
add('US-PRECISION','Cross-benchmark support sensitivity',[C/'crossbench_support_sensitivity.tsv'],'Task-sheet requested source is support sensitivity, not the current PDF paired-gain table. Old precision table retained as US-PRECISION-LEGACY.')
add('US-LIMITS','Historical workspace means and reference-transfer estimates',[C/'limits_historical_workspace_means.tsv',C/'limits_transfer_estimates.tsv'],'Subset labels retained: original200 and post408 must not be pooled.')
add('US-XBENCH-A','Historical 13-workspace endpoints, complete source',[S/'supplementary/data/round3_cross_dataset_benchmark.tsv'],'All 1287 saved rows; original 468-row subset retained as US-XBENCH-A-LEGACY.')
future=Path('./research/postprocessed_20261127/ts115_uniform_local_msa_r4_v1/T5c_ts115_uniform_local_r4_comparison.tsv')
packs.append(('US-XBENCH-B','TS115-CATH408 uniform-local four-recycle comparison',[dict(status='pending_replacement',expected_source_path=str(future),note='待替换；TS115 Part B 尚未交接。历史对照位于 S9，原池化端点位于 US-XBENCH-B-LEGACY。')],'No unaccepted TS115 uniform-local numbers inserted.'))
spec=[
('S1','Cohorts, CATH classes, local MSA depth and template support',[S/'supplementary/data/reviewer_evidence/S133_current.tsv',P/'T1_template_hit_rates_and_cohort_composition.tsv',P/'T1b_cath_class_and_msa_depth.tsv']),
('S2','Model and input disclosure',[S/'supplementary/data/cath408_extension/model_and_input_disclosure.tsv']),
('S3','Eleven conditions and historical/current precision',[C/'eleven_condition_means.tsv',S/'supplementary/data/reviewer_evidence/S134_current.tsv']),
('S4','AF2 pre-cutoff homology strata',[P/'T4b_B2_strata.tsv']),
('S5','408-domain accuracy levels and DSSP mapping sensitivity',[P/'T4d_limits_408_models_and_lit.tsv',P/'T4d_historical_reference_ranges_v3.tsv',P/'T4c_alphabet_mappings.tsv',P/'T4c_B3_dssp_rule.tsv']),
('S6','Historical rare-state support and per-state scores',[S/'tables/table_91_wp08_q8_rare_state_support.tsv',S/'tables/table_86_wp08_v2_per_state_support_R430.tsv']),
('S7','TURN subtype support, confusion and macro performance',[S/'supplementary/data/cath408_turn/turn_subtype_support.tsv',S/'supplementary/data/cath408_turn/turn_subtype_confusion.tsv',P/'T3_cath408_turn_precision_f1_mcc.tsv']),
('S8','Unified natural-reference primary contrasts',[P/'T4a_K1K6_primary.tsv']),
('S9','Historical and current cross-dataset comparisons',[S/'supplementary/data/round3_cross_dataset_benchmark.tsv',C/'crossbench_ts115_current.tsv',P/'T5b_ts115_historical_unmasked_vs_plddt50.tsv']),
('S10','Historical controls and their source populations',[P/'T6_appendix_historical_cohorts_and_ridge.tsv',S/'tables/table_136_dssp_stride_200_target_agreement.tsv',S/'tables/table_139_experimental_method_strata.tsv',S/'tables/table_65_s4pred_q3_joint_mask_comparison.tsv',S/'tables/table_66_psipred_single_sequence_vs_11_conditions.tsv']),
('S11','Frozen diagnostic validation and source groups',[C/'metrics_diagnostic_family_results.tsv',P/'T6_appendix_historical_cohorts_and_ridge.tsv']),
]

# Traced supplements: full saved rows, no statistic recalculation.
W=Path('./research/postprocessed_20261126/cath_scope_unified_20261126_r01/work')
extra_sources={
 'S7':[W/'turn_fixed_and_all_period_case_source_trajectory_v1/turn_case_quantitative_values.tsv'],
 'S8':[W/'Q5_registered_topology_source_quality_time_robustness_v2/registered_Q5_structural_and_sampling_robustness_values.tsv',
 W/'scope_all_alternate_common_Q5_independent_fold_sensitivity_v2/SCOPe_alternate_layer_cutoff_temporal_group_effects_values.tsv',
 W/'provider_U_six_path_independent_endpoint_values_v1/independent_provider_six_path_common_endpoints_bootstrap_values.tsv',
 W/'cross_provider_U_donor_primary_Q5_contact_independent_v2/provider_donor_U_primary_values.tsv',
 W/'provider_source_restricted_U_six_path_AB_C_geometry_v1/six_path_provider_common_Q5_values.tsv']}
for tid,title,paths in spec:paths.extend(extra_sources.get(tid,[]))

for tid,title,paths in spec:add(tid,title,paths,'Proposed S numbering only; not present as this number in the current PDF. All original field names/units and source rows retained.')
packs.append(('S12','Public repository and internal-source disposition',[dict(status='data_missing',note='No verified live repository/DOI or finalized 27-source disposition mapping supplied; await Claude/owner. No external publication performed.')],'Proposed S12; publication identifiers must not be invented.'))

qsource=W/'CATH_registered_coverage_pool_K_salt_and_sameH_query_sensitivity_statistics_v1/all_registered_context_specific_estimands_and_scope_values.tsv'
qrows=read(qsource);qsel=[(i,r) for i,r in enumerate(qrows,1) if r['endpoint']=='q5_exact']
assert len(qsel)==12770
next(x[2] for x in packs if x[0]=='S8').extend(bound(qsource,qsel,'CATH_Q5_registered_all_contexts'))
model_source=Path('./research/reproducibility/metric_alignment_fast_20261109/diagnostic_increment_p1_v1/outputs/FORMAL_C_INCREMENTAL_VALIDITY.json')
model_data=json.loads(model_source.read_text());model_rows=[]
def descend(x,path=''):
 if isinstance(x,dict):
  if all(k in x for k in ['mu','sd','beta','cols']):
   for k in ['mu','sd','beta','cols','lambda']:
    model_rows.append(dict(ts02_section='frozen_ridge_parameters',json_pointer=path+'/'+k,parameter=k,value_json=json.dumps(x[k],separators=(',',':')),ts02_source_path=str(model_source),ts02_source_sha256=sha(model_source),ts02_source_data_row='JSON pointer'))
   return
  for k,v in x.items():descend(v,path+'/'+k.replace('~','~0').replace('/','~1'))
 elif isinstance(x,list):
  for i,v in enumerate(x):descend(v,path+'/'+str(i))
descend(model_data)
next(x[2] for x in packs if x[0]=='S11').extend(model_rows)

gaps=[
dict(table_id='S2',status='needs_review',detail='Disclosure source preserved; completeness of per-model training cutoff and all effective parameters needs Claude review.'),
dict(table_id='S7',status='source_complete_needs_editorial_review',detail='Added 430 source rows for 23 target case trajectories; preserve fixed-case versus prescore-selected roles and source-level supports.'),
dict(table_id='S8',status='source_complete_needs_editorial_review',detail='Added 12770 Q5 registered-context rows plus topology/quality/time, SCOPe alternate, provider six-path and donor contrasts. Other endpoints remain available in the bound 127700-row native source; proposed SI selection awaits Claude.'),
dict(table_id='S11',status='needs_review',detail='Validation, T6 and all frozen model mu/sd/beta/cols/lambda JSON fields delivered; physical feature definitions in 02C M6.'),
dict(table_id='S12',status='data_missing',detail='Public repository/DOI and finalized 27-source disposition not available in task inputs.'),
dict(table_id='US-XBENCH-B',status='pending_replacement',detail=str(future)),
]
write(R/'table_scope_gaps.tsv',gaps)
wb=Workbook();wi=wb.active;wi.title='Index'
wi.append(['table_id','title','source_paths','data_rows','data_columns','status'])
receipt=[]
for number,(tid,title,rs,note) in enumerate(packs,1):
 keys=list(dict.fromkeys(k for r in rs for k in r));p=O/(tid+'_csbj_v2.tsv');write(p,rs,keys)
 # Native numerical lexemes are retained in TSV, Markdown and XLSX to avoid Excel's 15-digit rounding.
 def esc(v):return str(v).replace('|','&#124;').replace('\n','<br>')
 text='# '+tid+' — '+title+'\n\n'+note+'\n\nNative numerical values and lexical precision are unchanged. SS scores are not multiplied by 100; explicit source fields ending _pp or labelled percent retain those declared units. AP/TM/lDDT use native scales; MCC may be negative. FP counts remain integers. Heterogeneous sources retain each native unit and are not pooled. Sources and SHA-256 are recorded per row. Empty cells retain native missingness. Heterogeneous sections use the union of native fields.\n\n'
 text+='| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'
 text+=''.join('| '+' | '.join(esc(r.get(k,'')) for k in keys)+' |\n' for r in rs)
 md=p.with_suffix('.md');md.write_text(text,encoding='utf8')
 ws=wb.create_sheet(tid);ws.append(keys)
 for r in rs:
  ws.append([str(r.get(k,'')) for k in keys])
 for row in ws:
  for cell in row:
   if isinstance(cell.value,str):cell.data_type='s'
 ws.freeze_panes='A2'
 for j,k in enumerate(keys,1):
  width=min(60,max(len(k)+2,max((len(str(r.get(k,''))) for r in rs[:200]),default=0)+2))
  ws.column_dimensions[get_column_letter(j)].width=width
 tab=Table(displayName='SI'+str(number),ref=f'A1:{get_column_letter(len(keys))}{len(rs)+1}')
 tab.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True);ws.add_table(tab)
 sources='; '.join(dict.fromkeys(r.get('ts02_source_path',r.get('expected_source_path','')) for r in rs))
 status=rs[0].get('status','formatted_source_values')
 wi.append([tid,title,sources,len(rs),len(keys),status])
 receipt.append(dict(table_id=tid,title=title,rows=len(rs),columns=len(keys),tsv=str(p),tsv_sha256=sha(p),markdown=str(md),markdown_sha256=sha(md),sources=sources,status=status))
wi.freeze_panes='A2'
for j,w in enumerate([30,65,100,15,15,30],1):wi.column_dimensions[get_column_letter(j)].width=w
tab=Table(displayName='SIIndex',ref=f'A1:F{len(packs)+1}');tab.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True);wi.add_table(tab)
xlsx=O/'Supplementary_Tables_csbj_v2_skeleton.xlsx';wb.save(xlsx)
back=load_workbook(xlsx,read_only=True,data_only=False)
for tid,title,rs,note in packs:
 ws=back[tid];keys=list(dict.fromkeys(k for r in rs for k in r));assert ws.max_row==len(rs)+1 and ws.max_column==len(keys)
 for row,r in zip(ws.iter_rows(min_row=2,values_only=True),rs):
  assert tuple('' if v is None else str(v) for v in row)==tuple(str(r.get(k,'')) for k in keys),tid
back.close()
write(R/'table_outputs.tsv',receipt)
(R/'tables_receipt.json').write_text(json.dumps(dict(status='FORMATTED_WITH_EXPLICIT_GAPS',index_rows=len(idx),audit_counts=dict(collections.Counter(r['status'] for r in audit)),tables=len(packs),xlsx=str(xlsx),xlsx_sha256=sha(xlsx),xlsx_readback='all cells and dimensions exact',source_value_changes=0,scope_gaps=gaps,outputs=receipt),ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(dict(tables=len(packs),audit=dict(collections.Counter(r['status'] for r in audit)),xlsx_sha256=sha(xlsx)),ensure_ascii=False))
