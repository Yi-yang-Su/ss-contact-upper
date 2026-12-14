# Locating an evidence record

Use the original D identifier or match the source path and SHA-256. IDX identifiers use the line number in the frozen index for records without an original key. Native V6 labels in S10 and S11 are independent of these identifiers. Two records sharing a number may describe different files.

A downloadable source has both a public archive and a member path. Check the archive against the root README and the extracted member against PUBLIC_MEMBER_SHA256.tsv. Where a path was normalized, the public hash can differ from the original source hash. Technical metadata and manifests may also have been updated. Blank public fields denote an inventory entry, internal reference or external dependency. A path label by itself does not promise a download.

The historical experiment environment is not included. Relative labels beginning with research, external, historical, environment, source-id or private-reference identify a source context. Local dependencies and project-specific working directories may be needed for historical scripts.
