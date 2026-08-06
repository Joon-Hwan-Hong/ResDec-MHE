# Pre-SEA-AD figure renderers (archived)

These 28 scripts were last touched between 2026-04-30 and 2026-05-09, months before the SEA-AD
integration landed (dataset overhaul 2026-07-08, provenance gate 2026-07-09). They render figures against
a ROSMAP-only result set and a consensus definition that has since changed twice: the CMI exclusion
(`n_rank_methods` 11 -> 10) and the full-roster emission (EXP-116), neither of which existed when these
were written.

They are archived rather than deleted because the underlying analyses are live and the figures will be
rebuilt once the experiment set is final. Nothing here is a data producer.

**Selection rule:** last commit on or before 2026-05-09 AND no importer outside `tests/unit/archive/`,
which `pytest.ini` already excludes from collection. Verified per file, not sampled.

**Deliberately NOT archived**, because each has a live importer:
`make_step_b_trajectory_figure.py`, `make_step_d_5fold_figure.py`, `make_figures.py`,
`make_baseline_table.py`.

**Also not archived, and not a renderer:** `make_consensus_heatmap_figure.py` owns `compute_consensus`,
`resolve_method_json_paths` and the method-order constants, which `run_abundance_confound_check.py`,
`run_feature_xref_consensus.py` and the method-registry tests import. It is a data producer that happens
to draw a figure, and separating those two responsibilities is tracked work, not an archive move.
