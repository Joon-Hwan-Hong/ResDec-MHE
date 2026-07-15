"""Tests for the ``--subject-column`` override added to ``scripts/data/run_liana.py``
(whole-model Task 0.4).

The SEA-AD LIANA build reuses ``run_liana.py`` verbatim except that its subjects
are keyed by ``donor_id`` (not ROSMAP's ``ROSMAP_IndividualID``). The only change
is a ``--subject-column`` CLI override that, when omitted, leaves the ROSMAP
behavior byte-unchanged (falls back to the config's ``data.subject_column``). These
tests pin: the override default is ``None`` (so ROSMAP is unaffected), the override
is captured when passed, the resolution helper prefers the CLI value only when
given, and the ``li.mt.rank_aggregate`` recipe (params + pinned CLI defaults) is
unchanged -- research integrity requires the SEA-AD CCC call to be identical to
ROSMAP's.
"""
from __future__ import annotations

import inspect

import scripts.data.run_liana as run_liana

_BASE_ARGV = ["--config", "configs/default.yaml", "--output-dir", "out/"]


# ── the --subject-column override ─────────────────────────────────────────────


def test_subject_column_default_is_none():
    # Omitted -> None -> resolve() falls back to the config value, so ROSMAP runs
    # exactly as before (no behavior change).
    args = run_liana.build_parser().parse_args(_BASE_ARGV)
    assert args.subject_column is None


def test_subject_column_override_captured():
    args = run_liana.build_parser().parse_args(
        _BASE_ARGV + ["--subject-column", "donor_id"]
    )
    assert args.subject_column == "donor_id"


def test_resolve_falls_back_to_config_when_cli_none():
    assert (
        run_liana.resolve_subject_column(None, "ROSMAP_IndividualID")
        == "ROSMAP_IndividualID"
    )


def test_resolve_cli_value_overrides_config():
    assert (
        run_liana.resolve_subject_column("donor_id", "ROSMAP_IndividualID")
        == "donor_id"
    )


# ── recipe lock: the rank_aggregate call + pinned CLI defaults must not drift ──


def test_rank_aggregate_params_byte_unchanged():
    src = inspect.getsource(run_liana.run_liana_single_subject)
    for token in (
        "groupby=cell_type_column",
        "resource_name=resource_name",
        "expr_prop=0.1",
        "min_cells=min_cells",
        "use_raw=True",  # LIANA reads adata.raw = raw counts
        "n_perms=n_perms",
        "seed=seed",
    ):
        assert token in src, f"rank_aggregate recipe token missing: {token!r}"


def test_pinned_cli_defaults_unchanged():
    args = run_liana.build_parser().parse_args(_BASE_ARGV)
    assert args.resource == "CellChatDB"
    assert args.min_cells == 10
    assert args.n_perms == 100
    assert args.seed == 42
