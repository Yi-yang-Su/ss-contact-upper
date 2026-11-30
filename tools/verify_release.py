"""Verify release hashes, original index shape, privacy and prohibited payloads."""
from pathlib import Path
import csv,hashlib,json,re
root=Path(__file__).resolve().parents[1]
def main():
 errors=[];count=0
 for line in (root/'SHA256SUMS').read_text().splitlines():
  digest,name=line.split('  ',1);p=root/name;count+=1
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:errors.append('hash: '+name)
 rows=list(csv.DictReader((root/'data_index/DATA_INDEX_FROZEN.tsv').open(),delimiter='\t'))
 if not all(re.fullmatch('[a-f0-9]{64}',r['sha256']) for r in rows):errors.append('index SHA format')
 blocked=['166'+'.111','syy'+'@','/data'+'/syy']
 for path in root.rglob('*'):
  if not path.is_file() or any(x in path.parts for x in ['.git','__pycache__','.pytest_cache','.venv']):continue
  rel=str(path.relative_to(root))
  if path.stat().st_size>=100_000_000 or path.suffix.lower() in ['.pdb','.cif','.mmcif','.a3m','.pt','.pth','.ckpt','.pdf','.png']:errors.append('prohibited: '+rel)
  if path.name in ['manuscript_master.md','supplementary_master.md']:errors.append('protected: '+rel)
  text=path.read_text()
  if any(s in text for s in blocked):errors.append('privacy: '+rel)
 print(json.dumps({'payload_hashes_checked':count,'index_rows':len(rows),'errors':errors},indent=2))
 raise SystemExit(bool(errors))
if __name__=='__main__':main()
