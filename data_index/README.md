# Evidence and file indexes

[Data version 1.0.1](https://doi.org/10.5281/zenodo.25184397) accompanies this release. Use [PATH_GUIDE.md](PATH_GUIDE.md) to interpret labels and hashes.

| File | Scope |
|---|---|
| DATA_INDEX_FROZEN.tsv | Original 3,269 rows and SHA-256 values, preserved verbatim |
| PUBLIC_DATA_INDEX.tsv | Public disposition, source and normalized hashes for the same rows |
| ARTIFACT_DOWNLOAD_MANIFEST.tsv | ZIP download links and member paths where a file is included |
| PUBLIC_MEMBER_SHA256.tsv | Actual sizes and hashes for all 32,732 members of the three data ZIPs |
| SOURCE_PATH_MAP.tsv | Public source labels, aliases, versions and transformations |

Of the frozen index entries, 1,660 map to the core ZIP and 1,405 to the archive ZIP. Another 27 have an inventory entry in Table S12. The remaining 177 are internal sources. Neither of the last two groups has a public download URL. The natural-reference ZIP is covered separately by the member list and its internal manifest.

Use the public fields when checking extracted files. The original fields retain historical file identities. The full path map can be downloaded from this repository even when the web viewer does not render it.
