# Archived plotting modules. Not live. Do not import from here.

Moved 2026-08-11. Every module here had **zero importers anywhere in the live tree** at the
time of the move, verified with two differently-shaped searches (module-path import pattern,
and plain filename mention) across `src/`, `scripts/` and `tests/`, excluding archive
directories. Their only consumers were `scripts/archive/figures_pre_seaad/` and
`tests/unit/archive/`, and `pytest.ini` ignores the latter.

    architecture_plots.py
    attribution_plots.py
    counterfactual_plots.py
    distributional_plots.py
    learning_curve_plots.py
    tabpfn_residual_plots.py
    weight_space_plots.py

These are pre-SEA-AD figure code. They predate the SEA-AD integration and the full-model
interpretability suite, so they have no bearing on current work and must not be cited,
imported, or used as a starting point for a new figure.

Two of them (`attribution_plots.py`, `tabpfn_residual_plots.py`) contain computation, an
attribution-versus-differential-expression Spearman concordance and a masked R2 helper
respectively. That computation was deliberately NOT extracted into `src/analysis/` during the
2026-08-11 compute-out-of-figures pass, because extracting it would have meant maintaining
code nothing calls. If any of it is ever needed again, move the computation to `src/analysis/`
at that point rather than importing from here.
