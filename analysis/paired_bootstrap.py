"""Target-paired percentile bootstrap. One independent target per TSV row."""
import argparse,csv,json
import numpy as np
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('tsv');p.add_argument('--unit',default='target_id');p.add_argument('--left',required=True);p.add_argument('--right',required=True);p.add_argument('--draws',type=int,default=10000);p.add_argument('--seed',type=int,default=2026);a=p.parse_args()
 rows=list(csv.DictReader(open(a.tsv),delimiter='\t'))
 if a.draws<100:p.error('at least 100 draws required')
 if len({r[a.unit] for r in rows})!=len(rows):p.error('unit IDs must be unique')
 d=np.array([float(r[a.right])-float(r[a.left]) for r in rows]);d=d[np.isfinite(d)]
 if len(d)<2:p.error('at least two finite paired units required')
 rng=np.random.default_rng(a.seed);means=np.array([rng.choice(d,len(d),replace=True).mean() for _ in range(a.draws)])
 print(json.dumps({'contrast':'right-minus-left','n':len(d),'mean':float(d.mean()),'ci95':np.quantile(means,[.025,.975]).tolist(),'draws':a.draws,'seed':a.seed},indent=2))
if __name__=='__main__':main()
