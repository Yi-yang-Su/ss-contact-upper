"""Frozen local ColabFold 1.6.1 / MMseqs2 18.8cc5c search command."""
import argparse,json,os,subprocess
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('fasta');p.add_argument('database');p.add_argument('output')
 p.add_argument('--threads',type=int,default=32)
 p.add_argument('--mmseqs',default='mmseqs')
 p.add_argument('--execute',action='store_true')
 a=p.parse_args()
 c=['colabfold_search',a.fasta,a.database,a.output,'--db1','uniref30_2103_db','--db3','colabfold_envdb_202108_db','--use-env','1','--use-templates','0','--filter','1','--prefilter-mode','0','--threads',str(a.threads),'--gpu','0','--db-load-mode','0','--mmseqs',a.mmseqs]
 print(json.dumps(c,indent=2))
 if a.execute:
  from importlib.metadata import version
  if version('colabfold')!='1.6.1':p.error('frozen recipe requires ColabFold 1.6.1')
  if subprocess.check_output([a.mmseqs,'version'],text=True).strip()!='18.8cc5c':p.error('frozen recipe requires MMseqs2 18.8cc5c')
  subprocess.run(c,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',MMSEQS_IGNORE_INDEX='1',OMP_NUM_THREADS=str(a.threads)))
if __name__=='__main__':main()
