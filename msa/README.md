# Local MSA generation

Use ColabFold 1.6.1 and MMseqs2 18.8cc5c in a separate environment.
Frozen local database prefixes: uniref30_2103_db and colabfold_envdb_202108_db.
The historical 200-target online MSA database snapshot is not established;
do not equate it with this documented local snapshot.

```bash
python msa/run_local.py query.fasta database/ outputs/msa
python msa/run_local.py query.fasta database/ outputs/msa --execute
```

Search is CPU-only, 32 threads by default. The recipe sets --filter 1,
--prefilter-mode 0, --use-env 1, --use-templates 0, --gpu 0, --db-load-mode 0.
The exact align/expandaln/filterresult/result2msa chain and qsc/max-accept
settings are recorded in FILTER_PROTOCOL.txt from the installed 1.6.1 source.
For --filter 1 the monomer filter overrides are align_eval=10, qsc=0.8 and
max_accept=100000 (see the installed source excerpt). The final result2msa
filter also uses qsc=0, max-seq-id=0.95, and the specified qid diversity bins.
Do not substitute current ColabFold defaults. Verify every output A3M's first
sequence against the input FASTA; raw depth and Neff are different quantities.
Database downloads and their upstream licences are described in NOTICE.
