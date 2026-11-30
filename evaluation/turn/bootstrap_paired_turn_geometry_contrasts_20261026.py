#!/usr/bin/env python3
"""Paired family-bootstrap geometry contrasts with shared family draws across conditions."""
import argparse,csv,json,random,os
def read(p):
 with open(p,newline="") as f:return list(csv.DictReader(f,delimiter=chr(9)))
def main():
 p=argparse.ArgumentParser();p.add_argument("--target-metrics",required=True);p.add_argument("--baseline",required=True);p.add_argument("--cohort",required=True);p.add_argument("--out",required=True);p.add_argument("--bootstrap",type=int,default=5000);p.add_argument("--seed",type=int,default=20261026);a=p.parse_args()
 rows=read(a.target_metrics);groups={}
 for r in rows:
  if r["family_id"]:
   groups.setdefault((r["scope"],r["metric"],r["condition"]),{}).setdefault(r["family_id"],[]).append(float(r["mean"]))
 rng=random.Random(a.seed);out=[]
 sm=sorted({(s,m) for s,m,c in groups})
 for scope,metric in sm:
  conds=sorted(c for s,m,c in groups if s==scope and m==metric)
  if a.baseline not in conds:continue
  shared=set(groups[(scope,metric,a.baseline)])
  for cond in conds:
   shared &= set(groups[(scope,metric,cond)])
  fam=sorted(shared)
  if not fam:continue
  fmean={c:{f:sum(groups[(scope,metric,c)][f])/len(groups[(scope,metric,c)][f]) for f in fam} for c in conds}
  draws=[[fam[rng.randrange(len(fam))] for _ in fam] for _ in range(a.bootstrap)]
  for cond in conds:
   if cond==a.baseline:continue
   dif={f:fmean[cond][f]-fmean[a.baseline][f] for f in fam}
   obs=sum(dif.values())/len(fam);boot=sorted(sum(dif[x] for x in d)/len(d) for d in draws)
   out.append({"cohort":a.cohort,"baseline":a.baseline,"condition":cond,"scope":scope,"metric":metric,"n_paired_families":len(fam),"mean_family_paired_difference":obs,"ci_low":boot[int(.025*a.bootstrap)],"ci_high":boot[min(a.bootstrap-1,int(.975*a.bootstrap))],"bootstrap_repetitions":a.bootstrap,"seed":a.seed,"unit":"family","difference_direction":"condition_minus_baseline","shared_bootstrap_family_set":"true"})
 os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True)
 with open(a.out,"w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]) if out else ["cohort"],delimiter=chr(9));w.writeheader();w.writerows(out)
 print(json.dumps({"cohort":a.cohort,"baseline":a.baseline,"common_family_draws":len(fam) if sm else 0,"contrasts":len(out),"out":a.out},indent=2))
if __name__=="__main__":main()

