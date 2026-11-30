"""Score already-aligned, unmasked Q8 label strings with original SOV99."""
import argparse,json
from ss_upper_limit.constants import Q8_TO_Q3,Q8_TO_Q5,Q3_STATES,Q5_STATES,Q8_STATES
from ss_upper_limit.sov import compute_sov99
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--truth',required=True);p.add_argument('--prediction',required=True);a=p.parse_args()
 if not a.truth or len(a.truth)!=len(a.prediction):p.error('equal, nonempty aligned strings required')
 if set(a.truth+a.prediction)-set(Q8_STATES):p.error('labels must use Q8 alphabet HBEGITSC')
 out={}
 for name,mapping,states in [('q8',None,Q8_STATES),('q5',Q8_TO_Q5,Q5_STATES),('q3',Q8_TO_Q3,Q3_STATES)]:
  t=[mapping[x] if mapping else x for x in a.truth];r=[mapping[x] if mapping else x for x in a.prediction]
  out[name]={'exact':sum(x==y for x,y in zip(t,r))/len(t),'sov99':compute_sov99(t,r,states=states)['overall'],'residues':len(t)}
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
