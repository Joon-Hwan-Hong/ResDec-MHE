"""Tests for the --cohort/--region seam on run_cmi_subsample_bootstrap.py.

The seam lets the KSG conditional-MI subsample bootstrap run on either ROSMAP
(default, conditioning on the three pathology columns ROSMAP measures) or one
SEA-AD region (conditioning on the one construct SEA-AD measures). What these
prove:

  * the ROSMAP defaults resolve to exactly the deployed paths and the deployed
    subsample size, so the default invocation is unchanged;
  * ``--cohort seaad`` without a valid ``--region`` fails by name;
  * the subsample size is DERIVED from the roster rather than hardcoded, and the
    derived ``m`` and ``m/n`` reach the payload;
  * a roster whose derived ``m`` falls below the estimator's ``min_samples`` is
    reported as such rather than repaired, and its NaN draws are counted as
    invalid instead of poisoning the subsample quantiles;
  * the SEA-AD inputs are the region's pseudobulk, the residual CSV's
    ``prediction`` column and the single SEA-AD pathology construct, with the
    conditioning dimension recorded;
  * every flat provenance stamp lands, with ``input_shuffle`` equal to ``"none"``.

The end-to-end case builds only DATA; the loader, the estimator and the
bootstrap are the production ones.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT  # noqa: F401

from tests.support.driver_args import args_for

from scripts.resdec_mhe.interpretability import (  # noqa: E402
    run_cmi_subsample_bootstrap as mod,
)

_STAMP_KEYS = (
    "cohort", "region", "input_shuffle", "shuffle_seed_rule", "smoke", "estimand",
)


def _args(**kw) -> argparse.Namespace:
    base = dict(
        cohort="rosmap", region=None, precomputed_dir=None, gene_names_npy=None,
        metadata_csv=mod._ROSMAP_METADATA_CSV, residual_csv=None, out_path=None,
        n_subsample=None, n_boot=2, n_jobs=1, seed=42,
        pred_root="outputs/canonical/p5_canonical_seed42", tabpfn_dir="data/canonical",
    )
    base.update(kw)
    # DERIVED from the driver's parser. The dict above names every dest the parser
    # declares today, so this changes nothing now; it is here so the next added flag
    # arrives with its deployed default rather than being absent.
    return args_for(mod, **base)


def _write_substrate(tmp_path, region, n_donors, n_ct, n_genes, seed=0):
    """A SEA-AD-shaped region: per-donor ``.pt`` files plus the residual CSV."""
    rng = np.random.default_rng(seed)
    pb_root = tmp_path / "pseudobulk"
    (pb_root / region).mkdir(parents=True)
    donors = [f"H{i:03d}" for i in range(n_donors)]
    for donor in donors:
        torch.save(
            {"pseudobulk": torch.tensor(
                rng.normal(size=(n_ct, n_genes)), dtype=torch.float32)},
            pb_root / region / f"{donor}.pt",
        )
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
    gpath = pd.Series(rng.normal(size=n_donors), index=donors)
    return donors, pb_root, residual_csv, prediction, gpath


def _patch_cohort(monkeypatch, donors, gpath):
    """Serve the roster and the pathology construct without the xlsx workbooks."""
    class _FakeCohort:
        @classmethod
        def from_config(cls, path, *, region):
            return cls()

        def pathology(self, name):
            assert name in mod._SEAAD_Z_COLS
            return gpath

    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(mod, "seaad_region_roster", lambda cohort: list(donors))


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #
def test_rosmap_defaults_are_the_deployed_paths():
    args = _args()
    mod._resolve_cohort_paths(args)
    assert args.precomputed_dir == "data/precomputed"
    assert args.gene_names_npy == "data/precomputed/gene_names.npy"
    assert args.out_path == (
        "outputs/canonical/interpretability/ct_ranking_nulls/"
        "cmi_subsample_bootstrap_ci.json"
    )


def test_parser_defaults_resolve_to_the_deployed_rosmap_paths():
    """Through the REAL parser: no path argument carries a concrete default."""
    args = mod.build_parser().parse_args([])
    assert args.cohort == "rosmap"
    for name in ("precomputed_dir", "gene_names_npy", "residual_csv", "out_path",
                 "n_subsample"):
        assert getattr(args, name) is None, name
    mod._resolve_cohort_paths(args)
    assert args.out_path == mod._ROSMAP_OUT_PATH


def test_parser_seaad_out_path_lands_under_the_region_not_the_canonical_tree():
    args = mod.build_parser().parse_args(["--cohort", "seaad", "--region", "HIP"])
    mod._resolve_cohort_paths(args)
    assert args.out_path.startswith("outputs/replication/seaad/interpretability/HIP/")
    assert not args.out_path.startswith("outputs/canonical/")
    assert args.precomputed_dir == "outputs/replication/seaad/pseudobulk/HIP"


def test_seaad_without_region_raises_by_name():
    with pytest.raises(ValueError, match="--region is required"):
        mod._resolve_cohort_paths(_args(cohort="seaad"))


def test_seaad_unknown_region_raises():
    with pytest.raises(ValueError, match="unknown SEA-AD region"):
        mod._resolve_cohort_paths(_args(cohort="seaad", region="DLPFC"))


@pytest.mark.parametrize("region", ["DFC", "V1C"])
def test_seaad_resolves_every_path_from_the_region(region):
    args = _args(cohort="seaad", region=region)
    mod._resolve_cohort_paths(args)
    assert args.precomputed_dir == f"outputs/replication/seaad/pseudobulk/{region}"
    assert args.residual_csv == (
        "outputs/replication/seaad/whole_model/composite_predictions/"
        f"{region}/residual_per_subject.csv"
    )
    assert args.out_path == (
        f"outputs/replication/seaad/interpretability/{region}/"
        "ct_ranking_nulls/cmi_subsample_bootstrap_ci.json"
    )


# --------------------------------------------------------------------------- #
# The subsample size is derived from the roster
# --------------------------------------------------------------------------- #
def test_rosmap_keeps_the_deployed_subsample_size():
    assert mod._resolve_n_subsample(_args(), 516) == 400


def test_explicit_subsample_size_wins_on_either_cohort():
    assert mod._resolve_n_subsample(_args(n_subsample=7), 516) == 7
    assert mod._resolve_n_subsample(
        _args(cohort="seaad", region="DFC", n_subsample=7), 80,
    ) == 7


@pytest.mark.parametrize("n_keep", [34, 40, 43, 77, 80, 81, 84])
def test_seaad_subsample_tracks_the_roster_and_stays_below_it(n_keep):
    m = mod._resolve_n_subsample(_args(cohort="seaad", region="DFC"), n_keep)
    assert m == int(mod._SUBSAMPLE_FRACTION * n_keep)
    assert 1 <= m < n_keep


def test_seaad_subsample_is_not_the_rosmap_constant():
    """A hardcoded 400 would be identical at every roster size."""
    sizes = {
        mod._resolve_n_subsample(_args(cohort="seaad", region="DFC"), n)
        for n in (34, 84)
    }
    assert len(sizes) == 2
    assert mod._ROSMAP_DEFAULT_N_SUBSAMPLE not in sizes


# --------------------------------------------------------------------------- #
# Non-finite draws
# --------------------------------------------------------------------------- #
def test_nonfinite_draws_are_counted_invalid_not_averaged(monkeypatch):
    """A draw below the estimator's floor returns NaN; it must not reach a quantile."""
    calls = {"n": 0}

    def _fake_cmi(pb, y, z, **kw):
        calls["n"] += 1
        value = 1.0 if calls["n"] == 1 else float("nan")
        return {"per_cell_type": [
            {"cell_type": "CT_A", "conditional_mi_given_pathology": value},
        ]}

    monkeypatch.setattr(mod, "conditional_mi_per_celltype", _fake_cmi)
    out = mod.cmi_subsample_bootstrap(
        np.zeros((40, 1, 2)), np.zeros(40), np.zeros((40, 1)),
        n_subsample=20, n_boot=5, seed=0, n_jobs=1,
    )
    entry = out["per_ct"]["CT_A"]
    assert entry["n_valid_boots"] == 0
    assert entry["n_boot_nonfinite"] == 5
    assert entry["ci_pr_lo"] is None
    assert out["subsample_below_min_samples"] is True
    assert out["m_over_n"] == pytest.approx(0.5)
    assert out["cmi_min_samples"] == mod._CMI_MIN_SAMPLES


# --------------------------------------------------------------------------- #
# SEA-AD inputs
# --------------------------------------------------------------------------- #
def test_seaad_y_is_the_prediction_column_and_z_is_one_dimensional(
    tmp_path, monkeypatch,
):
    region = "MTG"
    donors, pb_root, residual_csv, prediction, gpath = _write_substrate(
        tmp_path, region, n_donors=12, n_ct=2, n_genes=3,
    )
    _patch_cohort(monkeypatch, donors, gpath)
    args = _args(
        cohort="seaad", region=region, residual_csv=str(residual_csv),
        precomputed_dir=str(pb_root / region),
    )
    pb, y, z, ids = mod._load_seaad_inputs(args)
    assert ids == donors
    assert pb.shape == (12, 2, 3)
    on_disk = pd.read_csv(residual_csv)
    assert np.array_equal(y, on_disk["prediction"].to_numpy(dtype=float))
    assert y == pytest.approx(prediction)
    assert z.shape == (12, 1)
    assert np.array_equal(z[:, 0], gpath.to_numpy(dtype=float))
    # Y is the prediction, never the target or the residual (both carry NaN here).
    assert np.isfinite(y).all()


def test_seaad_missing_residual_csv_raises_naming_the_path(tmp_path, monkeypatch):
    args = _args(
        cohort="seaad", region="MTG",
        residual_csv=str(tmp_path / "absent.csv"),
        precomputed_dir=str(tmp_path),
    )
    with pytest.raises(FileNotFoundError, match="absent.csv"):
        mod._load_seaad_inputs(args)


def test_seaad_csv_without_prediction_column_raises(tmp_path, monkeypatch):
    region = "MTG"
    donors, pb_root, residual_csv, _, gpath = _write_substrate(
        tmp_path, region, n_donors=8, n_ct=2, n_genes=3,
    )
    df = pd.read_csv(residual_csv).drop(columns=["prediction"])
    df.to_csv(residual_csv, index=False)
    _patch_cohort(monkeypatch, donors, gpath)
    args = _args(
        cohort="seaad", region=region, residual_csv=str(residual_csv),
        precomputed_dir=str(pb_root / region),
    )
    with pytest.raises(ValueError, match="no 'prediction' column"):
        mod._load_seaad_inputs(args)


def test_seaad_csv_missing_a_roster_donor_raises(tmp_path, monkeypatch):
    region = "MTG"
    donors, pb_root, residual_csv, _, gpath = _write_substrate(
        tmp_path, region, n_donors=8, n_ct=2, n_genes=3,
    )
    df = pd.read_csv(residual_csv)
    df.iloc[1:].to_csv(residual_csv, index=False)
    _patch_cohort(monkeypatch, donors, gpath)
    args = _args(
        cohort="seaad", region=region, residual_csv=str(residual_csv),
        precomputed_dir=str(pb_root / region),
    )
    with pytest.raises(ValueError, match="missing 1 of region MTG's 8 roster donors"):
        mod._load_seaad_inputs(args)


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
def test_seaad_run_stamps_and_records_the_conditioning_dimension(
    tmp_path, monkeypatch,
):
    region = "AnG"
    donors, pb_root, residual_csv, _, gpath = _write_substrate(
        tmp_path, region, n_donors=40, n_ct=2, n_genes=3, seed=3,
    )
    _patch_cohort(monkeypatch, donors, gpath)
    out_path = tmp_path / "out" / "cmi.json"
    monkeypatch.setattr("sys.argv", [
        "run_cmi_subsample_bootstrap.py",
        "--cohort", "seaad", "--region", region,
        "--residual-csv", str(residual_csv),
        "--precomputed-dir", str(pb_root / region),
        "--out-path", str(out_path),
        "--n-boot", "3", "--n-jobs", "1",
    ])
    assert mod.main() == 0

    payload = json.loads(out_path.read_text())
    assert set(_STAMP_KEYS) <= set(payload)
    assert payload["cohort"] == "seaad"
    assert payload["region"] == region
    assert payload["input_shuffle"] == "none"
    assert payload["estimand"] == mod._ESTIMAND_CMI
    assert payload["conditioning_columns"] == list(mod._SEAAD_Z_COLS)
    assert payload["n_conditioning"] == 1
    assert "3" in payload["conditioning_note"]
    # m and m/n are derived from this roster and reach the reader.
    assert payload["n_subjects"] == 40
    assert payload["n_subsample"] == int(mod._SUBSAMPLE_FRACTION * 40)
    assert payload["m_over_n"] == pytest.approx(payload["n_subsample"] / 40)
    assert payload["subsample_below_min_samples"] is False
    assert len(payload["per_ct"]) == 2
