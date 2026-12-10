# Frozen evidence index

`DATA_INDEX_FROZEN.tsv` is a byte-identical copy of the frozen submission index
(3,269 indexed artifacts; SHA-256 `1fed0d4c645c09c92a2b8c6a94874b7b6b6dd3f7e40dd4be35f479ce52eab529`).
Fields: `source_key` (stable evidence ID), `project_file` (original relative artifact
name), `location` (original archive placement), `bytes`, and `sha256` (original artifact hash).
Blank `source_key` fields present in the frozen index are preserved; use `index_row`
together with `project_file` and `sha256` to identify such records.

`ARTIFACT_DOWNLOAD_MANIFEST.tsv` maps every indexed artifact to its public archival
disposition under the Zenodo open archive
[https://doi.org/10.5281/zenodo.24857099](https://doi.org/10.5281/zenodo.24857099)
(`ss_upper_limit_core_data.zip`, `ss_upper_limit_archive_data.zip`, and
`ss_upper_limit_natural_reference_reproduction.zip`, plus `Supplementary_Tables.xlsx`).
Artifacts labeled `internal_audit_source_not_redistributed` are internal pre-submission
verification scripts or intermediate archives not redistributed externally; the 27
manuscript-cited items are catalogued in `tables/csbj_v2_si/S12_csbj_v2.tsv`.
Manuscript text, raw MSAs, coordinates and third-party model weights are excluded from GitHub.
Verify archive checksums before use; `SOURCE_PROVENANCE.tsv` records both original and
public sanitized hashes for code and tables.
