"""Explicit launch commands; dry-run unless --execute is supplied."""
from pathlib import Path
import argparse,json,subprocess,sys

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',choices=['af2','af3','boltz1','esmfold'],required=True)
 p.add_argument('--mode',choices=['single','msa'],required=True)
 p.add_argument('--input',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--recycles',type=int)
 p.add_argument('--seed',type=int,default=0)
 p.add_argument('--af3-script',type=Path)
 p.add_argument('--model-dir',type=Path)
 p.add_argument('--db-dir',type=Path)
 p.add_argument('--checkpoint',type=Path)
 p.add_argument('--cache',type=Path)
 p.add_argument('--execute',action='store_true')
 a=p.parse_args()
 if a.model=='esmfold' and a.mode!='single':p.error('ESMFold is a single-sequence model')
 if a.model=='af2':
  n=4 if a.recycles is None else a.recycles
  c=['colabfold_batch',str(a.input),str(a.output),'--model-type','alphafold2_ptm','--num-models','1','--model-order','1','--num-recycle',str(n),'--num-seeds','1','--random-seed',str(a.seed),'--recycle-early-stop-tolerance','0.0']
  if a.mode=='single':c+=['--msa-mode','single_sequence']
  elif a.input.suffix!='.a3m':p.error('AF2 MSA input must be a prepared .a3m; run msa first')
 elif a.model=='af3':
  if not all([a.af3_script,a.model_dir,a.db_dir]):p.error('AF3 requires --af3-script, --model-dir and --db-dir')
  x=json.loads(a.input.read_text())
  if x.get('modelSeeds')!=[a.seed]:p.error('AF3 JSON modelSeeds must equal [--seed]')
  proteins=[s['protein'] for s in x.get('sequences',[]) if 'protein' in s]
  if not proteins:p.error('AF3 JSON requires protein sequences')
  for protein in proteins:
   if a.mode=='single' and (protein.get('unpairedMsa')!='' or protein.get('pairedMsa')!='' or protein.get('templates')!=[]):p.error('single AF3 requires empty unpairedMsa, pairedMsa, templates')
   if a.mode=='msa' and not protein.get('unpairedMsa'):p.error('MSA AF3 requires precomputed unpairedMsa')
  c=[sys.executable,str(a.af3_script),'--json_path='+str(a.input),'--output_dir='+str(a.output),'--model_dir='+str(a.model_dir),'--db_dir='+str(a.db_dir),'--run_data_pipeline=false','--num_recycles='+str(10 if a.recycles is None else a.recycles),'--num_diffusion_samples=5','--flash_attention_implementation=xla']
 elif a.model=='boltz1':
  if not a.checkpoint or not a.cache:p.error('Boltz-1 requires --checkpoint and --cache; get weights separately')
  c=['boltz','predict',str(a.input),'--out_dir',str(a.output),'--cache',str(a.cache),'--checkpoint',str(a.checkpoint),'--model','boltz1','--accelerator','gpu','--devices','1','--recycling_steps',str(3 if a.recycles is None else a.recycles),'--sampling_steps','200','--diffusion_samples','5','--max_parallel_samples','1','--step_scale','1.638','--max_msa_seqs','8192','--subsample_msa','--num_subsampled_msa','1024','--num_workers','2','--seed',str(a.seed),'--output_format','mmcif','--no_kernels']
 else:
  c=[sys.executable,str(Path(__file__).resolve().parents[1]/'scripts/run_esmfold_predictions.py'),'--input-fasta',str(a.input),'--output-dir',str(a.output),'--num-recycles',str(4 if a.recycles is None else a.recycles),'--device','cuda','--fail-fast']
 print(json.dumps({'model':a.model,'mode':a.mode,'argv':c,'execute':a.execute},indent=2))
 if a.execute:
  if not a.input.is_file():p.error('input does not exist')
  if a.model=='boltz1':
   import yaml
   y=yaml.safe_load(a.input.read_text());proteins=[s['protein'] for s in y.get('sequences',[]) if 'protein' in s]
   if not proteins:p.error('Boltz YAML requires protein sequences')
   for protein in proteins:
    if a.mode=='single' and protein.get('msa')!='empty':p.error('single Boltz YAML requires msa: empty')
    if a.mode=='msa' and (not protein.get('msa') or protein['msa']=='empty'):p.error('MSA Boltz YAML requires a local MSA path')
  subprocess.run(c,check=True)

if __name__=='__main__':main()
