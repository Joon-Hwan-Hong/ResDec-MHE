"""Tests for the --cohort/--region seam on run_distributional_resilience.py.

The seam lets the distributional probes run on either ROSMAP (default, with the
deployed input and output paths) or one SEA-AD region, whose residual CSV,
pseudobulk directory, gene panel and output directory all come from the SEA-AD
substrate. What these prove:

  * the ROSMAP defaults resolve to exactly the paths the deployed run used, so
    the default invocation is unchanged;
  * ``--cohort seaad`` without a valid ``--region`` fails by name;
  * the SEA-AD branch resolves every path from the region, and an explicit flag
    still wins over the cohort default;
  * the flat provenance stamps land on the summary of BOTH subcommands, with
    ``input_shuffle`` present and equal to ``"none"``;
  * a real end-to-end wasserstein run over an on-disk SEA-AD-shaped substrate
    splits on the residual column and carries its stamps out to the payload.

The end-to-end case builds only DATA (per-donor ``.pt`` files and a residual
CSV); the split rule, the loader and the statistic are the production ones.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT  # noqa: F401

from scripts.resdec_mhe.interpretability import (  # noqa: E402
    run_distributional_resilience as mod,
)

_STAMP_KEYS = (
    "cohort", "region", "input_shuffle", "shuffle_seed_rule", "smoke", "estimand",
)


def _args(**kw) -> argparse.Namespace:
    """Build args from the REAL parser, then override.

    A hand-built ``Namespace`` carries only the keys typed into it, so any
    argument added to the producer later is silently absent and the first
    attribute access raises. That is exactly how ``--input-shuffle`` broke this
    file without anyone editing it. Starting from ``build_parser`` means a new
    flag arrives here already populated with its own default.
    """
    args = mod.build_parser().parse_args([kw.pop("subcommand", "wasserstein")])
    base = dict(
        cohort="rosmap", region=None, residual_csv=None, precomputed_dir=None,
        gene_names_npy=None, out_dir=None,
    )
    base.update(kw)
    for k, v in base.items():
        setattr(args, k, v)
    return args


def test_args_fixture_carries_every_parser_destination():
    """The fixture must expose every argument the REAL parser defines.

    This file broke without being edited when ``--input-shuffle`` was added to the
    producer, because the fixture hand-built a Namespace holding only the keys
    someone had typed into it, and the first attribute access on the new flag
    raised. That is the fifth instance of this shape in the project.

    Pinning fixture dests as a SUPERSET of parser dests means the next added flag
    fails here, on a one-line assertion naming the missing key, instead of inside
    whatever production code first happens to read it.
    """
    parser_dests = {
        a.dest for a in mod.build_parser()._actions
        if a.dest not in ("help",)
    }
    fixture_dests = set(vars(_args()))
    missing = parser_dests - fixture_dests
    assert not missing, (
        f"_args() is missing parser destinations {sorted(missing)}; build the "
        f"fixture from build_parser() rather than by hand"
    )


def _write_substrate(tmp_path, region, n_donors, n_ct, n_genes, seed=0):
    """Write a SEA-AD-shaped substrate: per-donor ``.pt`` + a residual CSV.

    Three donors get a NaN ``target`` (hence a NaN residual), matching the real
    per-region CSVs, so the split has to tolerate them.
    """
    rng = np.random.default_rng(seed)
    pb_root = tmp_path / "pseudobulk"
    (pb_root / region).mkdir(parents=True)
    donors = [f"H{i:03d}" for i in range(n_donors)]
    for i, donor in enumerate(donors):
        torch.save(
            {"pseudobulk": torch.tensor(
                rng.normal(size=(n_ct, n_genes)), dtype=torch.float32)},
            pb_root / region / f"{donor}.pt",
        )
    np.save(pb_root / "gene_names.npy", np.array([f"G{j}" for j in range(n_genes)]))

    target = rng.normal(size=n_donors)
    target[:3] = np.nan
    prediction = rng.normal(size=n_donors)
    res_dir = tmp_path / "composite_predictions" / region
    res_dir.mkdir(parents=True)
    residual_csv = res_dir / "residual_per_subject.csv"
    pd.DataFrame({
        "subject_id": donors,
        "target": target,
        "prediction": prediction,
        "residual": target - prediction,
    }).to_csv(residual_csv, index=False)
    return donors, pb_root, residual_csv


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #
def test_rosmap_defaults_are_the_deployed_paths():
    args = _args()
    mod._resolve_cohort_paths(args)
    assert args.residual_csv == (
        "outputs/canonical/interpretability/residual_per_subject.csv"
    )
    assert args.precomputed_dir == "data/precomputed"
    assert args.gene_names_npy == "data/precomputed/gene_names.npy"
    assert args.out_dir == (
        "outputs/canonical/interpretability/distributional_resilience"
    )


def test_parser_defaults_resolve_to_the_deployed_rosmap_paths():
    """Through the REAL parser: no path argument carries a concrete default."""
    args = mod.build_parser().parse_args(["wasserstein"])
    assert args.cohort == "rosmap"
    for name in ("residual_csv", "precomputed_dir", "gene_names_npy", "out_dir"):
        assert getattr(args, name) is None, name
    mod._resolve_cohort_paths(args)
    assert args.out_dir == (
        "outputs/canonical/interpretability/distributional_resilience"
    )


def test_parser_seaad_out_dir_lands_under_the_region_not_the_canonical_tree():
    args = mod.build_parser().parse_args(
        ["wasserstein", "--cohort", "seaad", "--region", "HIP"],
    )
    mod._resolve_cohort_paths(args)
    assert args.out_dir.startswith("outputs/replication/seaad/interpretability/HIP/")
    assert not args.out_dir.startswith("outputs/canonical/")
    assert args.precomputed_dir == "outputs/replication/seaad/pseudobulk/HIP"


def test_seaad_without_region_raises_by_name():
    with pytest.raises(ValueError, match="--region is required"):
        mod._resolve_cohort_paths(_args(cohort="seaad"))


def test_seaad_unknown_region_raises():
    with pytest.raises(ValueError, match="unknown SEA-AD region"):
        mod._resolve_cohort_paths(_args(cohort="seaad", region="DLPFC"))


@pytest.mark.parametrize("region", ["DFC", "LEC"])
def test_seaad_resolves_every_path_from_the_region(region):
    args = _args(cohort="seaad", region=region)
    mod._resolve_cohort_paths(args)
    assert args.residual_csv == (
        "outputs/replication/seaad/whole_model/composite_predictions/"
        f"{region}/residual_per_subject.csv"
    )
    assert args.precomputed_dir == f"outputs/replication/seaad/pseudobulk/{region}"
    assert args.gene_names_npy == "outputs/replication/seaad/pseudobulk/gene_names.npy"
    assert args.out_dir == (
        f"outputs/replication/seaad/interpretability/{region}/"
        "distributional_resilience"
    )


def test_explicit_flag_wins_over_the_cohort_default():
    args = _args(cohort="seaad", region="MTG", out_dir="/somewhere/else")
    mod._resolve_cohort_paths(args)
    assert args.out_dir == "/somewhere/else"
    # and the untouched paths still come from the region
    assert args.precomputed_dir.endswith("/MTG")


# --------------------------------------------------------------------------- #
# Stamps
# --------------------------------------------------------------------------- #
def test_stamp_writes_every_flat_key_on_rosmap():
    result = {"provenance": {}}
    mod._stamp(result, _args(), mod._ESTIMAND_WASSERSTEIN)
    assert set(_STAMP_KEYS) <= set(result)
    assert result["cohort"] == "rosmap"
    assert result["region"] is None
    assert result["input_shuffle"] == "none"
    assert result["smoke"] is False
    assert result["estimand"] == mod._ESTIMAND_WASSERSTEIN
    assert "label_scale" not in result["provenance"]


def test_stamp_carries_region_and_the_label_scale_property_on_seaad():
    result = {"provenance": {}}
    mod._stamp(result, _args(cohort="seaad", region="MEC"), mod._ESTIMAND_STABILITY)
    assert result["cohort"] == "seaad"
    assert result["region"] == "MEC"
    assert result["input_shuffle"] == "none"
    assert result["estimand"] == mod._ESTIMAND_STABILITY
    assert "rank-based" in result["provenance"]["label_scale"]


# --------------------------------------------------------------------------- #
# End to end on a real on-disk SEA-AD-shaped substrate
# --------------------------------------------------------------------------- #
def test_seaad_wasserstein_runs_end_to_end_and_stamps(tmp_path, monkeypatch):
    region = "LEC"
    donors, pb_root, residual_csv = _write_substrate(
        tmp_path, region, n_donors=24, n_ct=3, n_genes=5,
    )
    out_dir = tmp_path / "out"
    monkeypatch.setattr("sys.argv", [
        "run_distributional_resilience.py", "wasserstein",
        "--cohort", "seaad", "--region", region,
        "--residual-csv", str(residual_csv),
        "--precomputed-dir", str(pb_root / region),
        "--gene-names-npy", str(pb_root / "gene_names.npy"),
        "--out-dir", str(out_dir),
    ])
    assert mod.main() == 0

    payload = json.loads(
        (out_dir / "wasserstein_per_celltype_pseudobulk.json").read_text()
    )
    assert payload["cohort"] == "seaad"
    assert payload["region"] == region
    assert payload["input_shuffle"] == "none"
    assert payload["estimand"] == mod._ESTIMAND_WASSERSTEIN
    assert payload["provenance"]["n_cell_types"] == 3
    assert payload["provenance"]["n_genes"] == 5
    # The 3 NaN-target donors are excluded from both ends of the quartile split,
    # so the two groups cover a quarter of the 21 finite rows each.
    assert payload["n_resilient"] + payload["n_vulnerable"] < len(donors)
    assert payload["n_resilient"] > 0 and payload["n_vulnerable"] > 0


def test_seaad_split_is_taken_from_the_residual_column(tmp_path):
    """The resilient end is the LARGEST residual, not the largest target."""
    region = "FI"
    _write_substrate(tmp_path, region, n_donors=12, n_ct=2, n_genes=3, seed=7)
    residual_csv = tmp_path / "composite_predictions" / region / "residual_per_subject.csv"
    df = pd.read_csv(residual_csv)
    ids, is_resilient, n_res, n_vul = mod._split_resilient_vs_vulnerable(
        residual_csv, 0.25,
    )
    finite = df[np.isfinite(df["residual"])]
    top = finite.nlargest(n_res, "residual")["subject_id"].tolist()
    assert set(np.asarray(ids)[is_resilient]) == set(top)
