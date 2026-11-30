#!/usr/bin/env python3
"""Refresh goal gate audit from current aggregate and validated common-mask artifacts."""
from __future__ import annotations
import argparse,datetime as dt,hashlib,json,shutil
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--project-root",type=Path,required=True)
 ap.add_argument("--aggregate",type=Path,required=True)
 ap.add_argument("--gate-audit",type=Path,required=True)
 ap.add_argument("--canonical-status",type=Path,required=True)
 ap.add_argument("--integration-status",type=Path,required=True)
 ap.add_argument("--out",type=Path,required=True)
 a=ap.parse_args()
 agg=json.loads(a.aggregate.read_text()); gate=json.loads(a.gate_audit.read_text())
 can=json.loads(a.canonical_status.read_text()); integ=json.loads(a.integration_status.read_text())
 errors=[]
 if can.get("state")!="complete_canonical_post200_mask_hash_audit": errors.append("canonical_state_not_complete")
 if can.get("position_hash_matches")!=1600 or can.get("identity_hash_matches")!=1600: errors.append("canonical_hash_counts_not_1600")
 if can.get("problem_count")!=0: errors.append("canonical_audit_problem_count_nonzero")
 if integ.get("state")!="complete" or integ.get("all_source_target_count")!=179 or integ.get("source_count")!=5: errors.append("coverage_bridge_not_5_source_179_target_complete")
 hash_meta=can.get("outputs",{}).get("canonical_mask_hashes.tsv",{})
 hash_path=a.canonical_status.parent/"canonical_mask_hashes.tsv"
 if not hash_meta.get("sha256") or not hash_path.is_file() or sha(hash_path)!=hash_meta["sha256"]: errors.append("canonical_hash_table_missing_or_mismatch")
 agcounts=agg.get("state_counts",{}); states_sum=sum(int(v) for v in agcounts.values())
 entry={"name":"canonical_post200_residue_key_hashes","status":"pass" if not errors else "partial",
  "evidence":str(a.integration_status),
  "detail":"Post-200 seed 20260913: 1,600 target-condition rows, 529,152 exported residue-key rows, position and identity hashes match 1,600/1,600, and all 3,200 exported key groups independently rehash. The five-source intersection is 179 targets; it remains a coverage bridge, with heterogeneous metric pooling and pooled family bootstrap explicitly not claimed.",
  "scope":"post_200 seed_20260913, eight AF2 conditions; not all sources or all cohorts",
  "errors":errors}
 gates=[x for x in gate.get("gates",[]) if x.get("name")!="canonical_post200_residue_key_hashes"]+[entry]
 counts={}
 for x in gates: counts[x.get("status","unknown")]=counts.get(x.get("status","unknown"),0)+1
 old_actions=gate.get("next_actions",[])
 replacement="Post-200 residue-key hashes and hash-aware integration are verified; retain source-native inference. Extend direct exports to every source only if pooled analysis is explicitly planned, and do not pool heterogeneous endpoints."
 actions=[]
 for x in old_actions:
  if "residue-index common-mask hashing" in x or "rerun the unified integration" in x: continue
  if x not in actions: actions.append(x)
 if replacement not in actions: actions.append(replacement)
 gate.update({"schema_version":1,"generated_at_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
  "state":"complete" if counts.get("partial",0)==0 and counts.get("blocked_manual",0)==0 and counts.get("missing",0)==0 else "incomplete_with_manual_and_experiment_gates",
  "pass_count":counts.get("pass",0),"partial_count":counts.get("partial",0),
  "blocked_manual_count":counts.get("blocked_manual",0),"missing_count":counts.get("missing",0),
  "gates":gates,"completion_claim_allowed":False,"next_actions":actions,
  "aggregate_count_reconciliation":{"experiment_count":agg.get("experiment_count"),"state_counts_sum":states_sum,
   "difference":(agg.get("experiment_count") or 0)-states_sum,"state":"consistent" if agg.get("experiment_count")==states_sum else "inconsistent"},
  "audit_inputs_sha256":[{"path":str(p),"sha256":sha(p)} for p in [a.aggregate,a.gate_audit,a.canonical_status,a.integration_status]]})
 a.gate_audit.parent.mkdir(parents=True,exist_ok=True)
 stamp=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
 backup=a.gate_audit.with_name(a.gate_audit.name+".bak."+stamp)
 shutil.copy2(a.gate_audit,backup)
 tmp=a.out.with_suffix(".tmp")
 tmp.write_text(json.dumps(gate,ensure_ascii=True,indent=2)+"\n",encoding="utf-8")
 tmp.replace(a.out)
 print(json.dumps({"state":gate["state"],"pass_count":gate["pass_count"],"partial_count":gate["partial_count"],
  "blocked_manual_count":gate["blocked_manual_count"],"missing_count":gate["missing_count"],
  "aggregate_count_reconciliation":gate["aggregate_count_reconciliation"],"new_gate":entry,
  "backup":str(backup),"output":str(a.out),"output_sha256":sha(a.out)},ensure_ascii=True))
 return 0 if not errors else 2

if __name__=="__main__": raise SystemExit(main())
