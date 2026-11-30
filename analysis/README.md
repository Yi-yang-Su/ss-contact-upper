# Analysis

`paired_bootstrap.py` is a portable, target-paired percentile bootstrap CLI.
The input must have one unique independent unit per row; family-clustered
analyses require pre-aggregation or the original frozen estimator instead.
`extension/scripts/` contains the original AF2/AF3/Boltz workers, native scoring,
TURN scoring, and primary statistics plus their local import dependencies.
`ts115/scripts/` contains original frozen search/inference/summary sources.
These historical workflows require their source_relative layout (see
SOURCE_PROVENANCE.tsv), frozen inputs, separate model environments and external
tools. They are source archives and are not turnkey launchers after relocation.
