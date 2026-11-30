"""Validate native B6 samples and write a single confidence-selected cell for each seed."""
from pathlib import Path
import argparse,csv,hashlib,json,math
import numpy as np
from Bio.PDB import MMCIFParser,Polypeptide

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/'b6_native_protocol_v2.json'

def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle,delimiter='\t'))

def write_rows(path,data):
    with path.open('x',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=data[0].keys(),delimiter='\t')
        writer.writeheader()
        writer.writerows(data)

def coordinate(path,expected_sequence):
    models=list(MMCIFParser(QUIET=True).get_structure(path.stem,str(path)))
    assert len(models)==1,(path,'models')
    chains=list(models[0])
    assert len(chains)==1,(path,'chains')
    residues=list(chains[0])
    assert [r.id[1:] for r in residues]==[(n,' ') for n in range(1,len(expected_sequence)+1)],path
    sequence=''.join(Polypeptide.protein_letters_3to1_extended[r.resname] for r in residues)
    assert sequence==expected_sequence,(path,'sequence')
    assert all(all(k in r for k in ('N','CA','C','O')) for r in residues),path
    assert all(np.isfinite(a.coord).all() for r in residues for a in r),path
    confidence=np.array([r['CA'].bfactor for r in residues])
    assert np.isfinite(confidence).all() and (confidence>=0).all() and (confidence<=100).all(),path
    return confidence

def af3(job,target,request):
    directory=job/'predictions'/target
    prepared=read(ROOT/'prepared_inputs_v1'/('af3_'+request['mode'])/(target+'.json'))
    seeds=request.get('seeds',[request.get('seed')])
    prepared['modelSeeds']=seeds
    submitted=job/'inputs'/(target+'.json')
    assert read(submitted)==prepared
    consumed=directory/(target+'_data.json')
    actual=read(consumed)
    for key in ('name','modelSeeds'):
        assert actual[key]==prepared[key],(consumed,key)
    assert len(actual['sequences'])==1
    protein=actual['sequences'][0]['protein']
    for key,value in prepared['sequences'][0]['protein'].items():
        assert protein[key]==value,(consumed,key)
    assert protein['modifications']==[]
    with (directory/(target+'_ranking_scores.csv')).open() as handle:
        records=list(csv.DictReader(handle))
    assert {(int(x['seed']),int(x['sample'])) for x in records}=={(s,i) for s in seeds for i in range(5)}
    assert len(records)==5*len(seeds)
    for record in records:
        seed=int(record['seed'])
        number=int(record['sample'])
        prefix=f'{target}_seed-{seed}_sample-{number}'
        parent=directory/f'seed-{seed}_sample-{number}'
        cif=parent/(prefix+'_model.cif')
        confidence=parent/(prefix+'_confidences.json')
        score=parent/(prefix+'_summary_confidences.json')
        ranking=float(record['ranking_score'])
        assert math.isclose(ranking,float(read(score)['ranking_score']),rel_tol=0,abs_tol=5.1e-3)
        data=read(confidence)
        assert len(data['atom_plddts'])==len(data['atom_chain_ids'])
        assert set(data['atom_chain_ids'])=={'A'} and all(0<=float(v)<=100 for v in data['atom_plddts'])
        yield seed,number,cif,confidence,score,ranking,consumed,None

def boltz(job,target,request):
    base=job/'predictions/boltz_results_inputs'
    directory=base/'predictions'/target
    actual=base/'processed/records'/(target+'.json')
    frozen=ROOT/'boltz_native_preprocessing_v2'/request['mode']/'processed'
    original=frozen/'records'/(target+'.json')
    assert read(actual)==read(original),(target,'native record')
    row=read(actual)['chains'][0]
    consumed=actual
    if request['mode']=='msa':
        consumed=base/'processed/msa'/(row['msa_id']+'.npz')
        with np.load(consumed,allow_pickle=False) as a,np.load(frozen/'msa'/consumed.name,allow_pickle=False) as b:
            assert a.files==b.files
            assert all(np.array_equal(a[name],b[name]) for name in a.files),(target,'native MSA')
    else:
        assert row['msa_id']==-1
    rankings=[]
    for number in range(5):
        cif=directory/(f'{target}_model_{number}.cif')
        confidence=directory/(f'plddt_{target}_model_{number}.npz')
        score=directory/(f'confidence_{target}_model_{number}.json')
        ranking=float(read(score)['confidence_score'])
        with np.load(confidence,allow_pickle=False) as data:
            values=data['plddt']*100
        rankings.append(ranking)
        yield request['seed'],number,cif,confidence,score,ranking,consumed,values
    assert rankings==sorted(rankings,reverse=True),(target,'native confidence ranks')

def main(args):
    job=args.job.resolve()
    request=read(job/'request.json')
    execution=read(job/'execution_receipt.json')
    assert execution['returncode']==0
    assert execution['request_sha256']==sha(job/'request.json')
    assert request['protocol_sha256']==sha(PROTOCOL)
    roster={row['target_id']:row for row in rows(ROOT/'prepared_inputs_v1/family_roster.tsv')}
    all_samples=[]
    selected=[]
    for target in request['targets']:
        info=roster[target]
        iterator=(af3 if args.model=='alphafold3' else boltz)(job,target,request)
        by_seed={}
        for seed,number,cif,confidence,score,ranking,consumed,values in iterator:
            assert math.isfinite(ranking)
            observed=coordinate(cif,info['sequence'])
            if values is not None:
                assert values.shape==observed.shape and np.allclose(values,observed,rtol=0,atol=.002)
            record=dict(target_id=target,family_id=info['family_id'],model=args.model,mode=request['mode'],seed=seed,
                        native_sample_index=number,native_ranked_index=args.model=='boltz1',ranking_score=ranking,
                        coordinate=str(cif),coordinate_sha256=sha(cif),confidence=str(confidence),confidence_sha256=sha(confidence),
                        summary=str(score),summary_sha256=sha(score),consumed_input=str(consumed),consumed_sha256=sha(consumed),
                        sequence_sha256=info['sequence_sha256'])
            all_samples.append(record)
            by_seed.setdefault(seed,[]).append(record)
        for group in by_seed.values():
            assert len(group)==5
            selected.append(min(group,key=lambda row:(-row['ranking_score'],row['native_sample_index'])))
    args.out.mkdir()
    write_rows(args.out/'all_samples.tsv',all_samples)
    write_rows(args.out/'validated_outputs.tsv',selected)
    result=dict(status='PASS_B6_NATIVE_INPUT_COORDINATES_SAMPLE_SELECTION',model=args.model,mode=request['mode'],
                n=len(selected),samples=len(all_samples),peak_mib=execution['peak_mib'],
                request_sha256=sha(job/'request.json'),execution_sha256=sha(job/'execution_receipt.json'),
                output_table_sha256=sha(args.out/'validated_outputs.tsv'),all_samples_sha256=sha(args.out/'all_samples.tsv'),
                script_sha256=sha(Path(__file__)))
    (args.out/'receipt.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['alphafold3','boltz1'],required=True)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
