from pathlib import Path
import json,csv,hashlib,math,sys,argparse
from Bio.PDB import PDBParser,Polypeptide
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def records(p):
 x=[]
 for l in p.read_text().splitlines():
  if not l or l.startswith('#'):continue
  if l.startswith('>'):x.append('')
  else:x[-1]+=l
 return x
def validate(directory,output):
 D=Path(directory);O=Path(output);O.mkdir()
 request=json.loads((D/'request.json').read_text());args=request['argv'];pp=D/'predictions'
 model=int(args[args.index('--model-order')+1]);seed=int(args[args.index('--random-seed')+1]);mode='single' if '--msa-mode' in args else 'msa'
 cfg=json.loads((pp/'config.json').read_text())
 assert cfg['model_type']=='alphafold2_ptm' and cfg['num_models']==1 and cfg['model_order']==[model] and cfg['random_seed']==seed and cfg['num_seeds']==1 and cfg['num_recycles']==4 and not cfg['use_templates'] and not cfg['use_dropout'],cfg
 assert cfg['max_seq']==(1 if mode=='single' else 512) and cfg['max_extra_seq']==(1 if mode=='single' else 5120)
 with (R/'prepared_inputs_v1/family_roster.tsv').open() as f:roster={x['target_id']:x for x in csv.DictReader(f,delimiter='\t')}
 out=[]
 for t in request['targets']:
  seq=roster[t]['sequence'];suffix=f'_rank_001_alphafold2_ptm_model_{model}_seed_{seed:03d}'
  p=pp/(t+'_unrelaxed'+suffix+'.pdb');score=pp/(t+'_scores'+suffix+'.json');values=json.loads(score.read_text())
  chain=list(PDBParser(QUIET=True).get_structure(t,p)[0]);assert len(chain)==1
  rr=list(chain[0]);assert len(rr)==len(seq)
  assert ''.join(Polypeptide.protein_letters_3to1_extended[x.resname] for x in rr)==seq
  assert [x.id for x in rr]==[(' ',i,' ') for i in range(1,len(seq)+1)]
  assert all(x.has_id(atom) for x in rr for atom in ['N','CA','C','O'])
  assert all(math.isfinite(float(v)) for x in rr for atom in x for v in atom.coord)
  assert len(values['plddt'])==len(seq) and all(0<=v<=100 for v in values['plddt'])
  dif=max(abs(v-x['CA'].bfactor) for v,x in zip(values['plddt'],rr));assert dif<=.011
  consumed=records(pp/(t+'.a3m'));source=R/'prepared_inputs_v1'/('af2_'+mode)/(t+('.a3m' if mode=='msa' else '.fasta'));assert consumed==records(source)
  out.append(dict(target_id=t,model=model,seed=seed,mode=mode,length=len(seq),coordinate=str(p),coordinate_sha256=sha(p),scores=str(score),scores_sha256=sha(score),consumed_input=str(pp/(t+'.a3m')),consumed_sha256=sha(pp/(t+'.a3m')),sequence_sha256=roster[t]['sequence_sha256'],plddt_max_difference=dif))
 with (O/'validated_outputs.tsv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]),delimiter='\t');w.writeheader();w.writerows(out)
 result=dict(status='PASS_INDEPENDENT_AF2_COORDINATE_INPUT_CONFIG',n=len(out),model=model,seed=seed,mode=mode,config_sha256=sha(pp/'config.json'),request_sha256=sha(D/'request.json'),output_table_sha256=sha(O/'validated_outputs.tsv'),validator_sha256=sha(Path(__file__)))
 (O/'receipt.json').write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--directory',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 print(json.dumps(validate(a.directory,a.out)))
