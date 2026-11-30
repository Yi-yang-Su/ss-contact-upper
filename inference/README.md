# Model launchers

`python inference/run.py --help`. Commands are printed as JSON; `--execute`
starts the requested tool. Install each model in its own supported environment.
AF2 uses ColabFold 1.6.1, model 1, four recycles, early stopping disabled.
AF3 uses upstream JSON with explicit local MSAs or empty MSA/template fields;
the launcher uses 10 recycles and 5 diffusion samples from the frozen worker.
Boltz uses Boltz-1 checkpoints, 3 recycling steps and 5 diffusion samples.
Its YAML must explicitly use `msa: empty` for single sequence or a local MSA path
for MSA mode; no MSA server is requested. PyYAML is needed for execution.
ESMFold uses the original project script, four recycles, GPU device.
Check full frozen condition metadata before publication comparisons; historical
cohorts may use different recycle counts, masks and archived ESMFold outputs.

```bash
python inference/run.py --model af2 --mode single --input query.fasta --output outputs/af2
python inference/run.py --model af2 --mode msa --input query.a3m --output outputs/af2_msa
python inference/run.py --model esmfold --mode single --input query.fasta --output outputs/esm
```

AF3 and Boltz inputs must be prepared using their upstream documented schemas.
Prepared-input provenance and original workers are in analysis/extension/scripts.
Model weights and external tools are not downloaded or bundled by this launcher.
These launchers have command/validation smoke tests; new GPU inference was not
run as part of repository preparation.
