# Frozen evidence index

DATA_INDEX_FROZEN.tsv is a byte-identical copy of the frozen submission index.
Fields: source_key (stable evidence ID), project_file (original relative artifact
name), location (original access statement), bytes, sha256 (original artifact hash).
The original includes blank source_key fields; they are preserved. Use the
physical index_row plus project_file and sha256 to identify such records.
These are evidence references, not a promise that every artifact is in GitHub.
ARTIFACT_DOWNLOAD_MANIFEST.tsv preserves every key/size/hash; empty URLs explicitly
mean the Zenodo deposit is pending. Do not construct download URLs from placeholders.
Manuscript text, raw alignments, coordinates and weights are excluded from GitHub.
After a deposit, use its files API to obtain URLs and verify SHA-256 before use.
The original hashes remain unchanged when a public code copy has been sanitized;
SOURCE_PROVENANCE.tsv records both original and public code hashes.
