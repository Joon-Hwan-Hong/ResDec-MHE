"""Tests for the --cohort/--region seam on run_resilience_analyses.py's ``cmi``.

This producer writes the single-estimator ``conditional_mi_per_celltype_raw_max.json``
that the 11-method consensus and the transport driver read, so the seam has to put a
SEA-AD region's copy exactly where ``resolve_method_json_paths`` looks. What these
prove:

  * every path argument defaults to ``None`` in the REAL parser and resolves to the
    deployed ROSMAP paths, so the default invocation is unchanged;
  * the resolved output file IS the one the consensus builder resolves, on both
    cohorts, asserted against that function rather than a typed literal;
  * ``--cohort seaad`` off the ``cmi`` subcommand, without a valid ``--region``, or
    with a source that has no SEA-AD substrate, fails by name;
  * the SEA-AD inputs are the region roster, the residual CSV's ``prediction``
    column and the single SEA-AD pathology construct;
  * the conditioning dimension is 3 on ROSMAP and 1 on SEA-AD, and is recorded;
  * every flat provenance stamp lands, with ``input_shuffle`` equal to ``"none"``,
    and no seaad-only key appears on ROSMAP.

The end-to-end cases build only DATA; the loaders, the estimator and the CLI are
the production ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT  # noqa: F401

from scripts.resdec_mhe.interpretability import (  # noqa: E402
    make_consensus_heatmap_figure as consensus,
    run_resilience_analyses as mod,
)

_STAMP_KEYS = (
    "cohort", "region", "input_shuffle", "shuffle_seed_rule", "smoke", "estimand",
)

# The one method key this producer feeds in the consensus builder's registry.
_CONSENSUS_METHOD = "cmi"


def _parse(argv: list[str]):
    """Parse through the REAL parser, then resolve paths as ``main`` does."""
    args = mod.build_parser().parse_args(argv)
    mod._resolve_cohort_paths(args)
    return args


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #
def test_parser_carries_no_concrete_path_default():
    """A concrete default on any path would pin one cohort's path onto the other."""
    args = mod.build_parser().parse_args(["cmi"])
    assert args.cohort == "rosmap"
    assert args.region is None
    for name in ("canonical_dir", "captum_npz", "residual_csv", "metadata_csv",
                 "out_dir", "precomputed_dir"):
        assert getattr(args, name) is None, name


def test_rosmap_defaults_resolve_to_the_deployed_paths():
    args = _parse(["cmi"])
    assert args.canonical_dir == "outputs/canonical/p5_canonical_seed42"
    assert args.captum_npz == (
        "outputs/canonical/interpretability/captum_ig/composite_attributions.npz"
    )
    assert args.residual_csv == (
        "outputs/canonical/interpretability/residual_per_subject.csv"
    )
    assert args.metadata_csv == "data/metadata_ROSMAP/metadata.csv"
    # The conditional-MI output dir is the directory the CONSENSUS reads, not the
    # historical interpretability root: a fresh run must land where it is consumed.
    # Pinned as a literal here and asserted equal to the resolver in
    # test_rosmap_output_file_is_the_one_the_consensus_builder_resolves, so the two
    # cannot drift apart without one of them failing.
    assert args.out_dir == (
        "outputs/canonical/interpretability/whole_model/consensus_refresh/rosmap"
    )
    assert args.precomputed_dir == "data/precomputed"


def test_rosmap_defaults_resolve_the_same_way_on_every_subcommand():
    """``precomputed_dir`` exists only on ``cmi``; the shared paths do not."""
    for cmd in ("latent_class", "wasserstein", "stability"):
        args = _parse([cmd])
        assert args.out_dir == "outputs/canonical/interpretability"
        assert args.residual_csv == (
            "outputs/canonical/interpretability/residual_per_subject.csv"
        )
        assert not hasattr(args, "precomputed_dir")


def test_explicit_flag_wins_without_reverting_the_others(tmp_path):
    args = _parse(["--out-dir", str(tmp_path), "cmi"])
    assert args.out_dir == str(tmp_path)
    assert args.precomputed_dir == "data/precomputed"


@pytest.mark.parametrize("region", ["DFC", "V1C"])
def test_seaad_resolves_every_path_from_the_region(region):
    args = _parse(["--cohort", "seaad", "--region", region, "cmi"])
    assert args.precomputed_dir == f"outputs/replication/seaad/pseudobulk/{region}"
    assert args.residual_csv == (
        "outputs/replication/seaad/whole_model/composite_predictions/"
        f"{region}/residual_per_subject.csv"
    )
    assert args.out_dir == f"outputs/replication/seaad/interpretability/{region}"
    # No ROSMAP substrate leaks onto the SEA-AD path.
    assert args.canonical_dir is None
    assert args.captum_npz is None
    assert args.metadata_csv is None


@pytest.mark.parametrize("region", list(mod.SEAAD_REGIONS))
def test_seaad_output_file_is_the_one_the_consensus_builder_resolves(region):
    """Asserted against the real resolver, so the two cannot drift apart."""
    args = _parse(["--cohort", "seaad", "--region", region, "cmi"])
    written = Path(args.out_dir) / "conditional_mi_per_celltype_raw_max.json"
    expected = consensus.resolve_method_json_paths(
        cohort="seaad", region=region,
    )[_CONSENSUS_METHOD]
    assert str(written) == expected


def test_rosmap_output_file_is_the_one_the_consensus_builder_resolves():
    args = _parse(["cmi"])
    written = Path(args.out_dir) / "conditional_mi_per_celltype_raw_max.json"
    expected = consensus.resolve_method_json_paths(cohort="rosmap")[_CONSENSUS_METHOD]
    assert str(written) == expected


# --------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------- #
def test_seaad_without_region_raises_by_name():
    with pytest.raises(ValueError, match="--region is required"):
        _parse(["--cohort", "seaad", "cmi"])


def test_seaad_unknown_region_raises():
    with pytest.raises(ValueError, match="unknown SEA-AD region"):
        _parse(["--cohort", "seaad", "--region", "DLPFC", "cmi"])


@pytest.mark.parametrize("cmd", ["latent_class", "wasserstein", "stability"])
def test_seaad_on_a_subcommand_with_no_seaad_path_raises(cmd):
    with pytest.raises(ValueError, match="run_distributional_resilience.py"):
        _parse(["--cohort", "seaad", "--region", "DFC", cmd])


def test_seaad_attribution_source_raises_before_reading_anything(tmp_path):
    """The refusal fires on the source, not on an absent SEA-AD attribution NPZ."""
    args = _parse([
        "--cohort", "seaad", "--region", "DFC",
        "--out-dir", str(tmp_path), "cmi", "--source", "attribution",
    ])
    with pytest.raises(ValueError, match="not available on --cohort=seaad"):
        mod.cmd_cmi(args)


# --------------------------------------------------------------------------- #
# Substrate builders (DATA only)
# --------------------------------------------------------------------------- #
def _write_pseudobulk(pb_dir: Path, donors: list[str], n_ct: int, n_genes: int, rng):
    pb_dir.mkdir(parents=True, exist_ok=True)
    for donor in donors:
        torch.save(
            {"pseudobulk": torch.tensor(
                rng.normal(size=(n_ct, n_genes)), dtype=torch.float32)},
            pb_dir / f"{donor}.pt",
        )


def _write_seaad_substrate(tmp_path, region, n_donors, n_ct, n_genes, seed=0):
    """A SEA-AD-shaped region: per-donor ``.pt`` files plus the residual CSV."""
    rng = np.random.default_rng(seed)
    donors = [f"H{i:03d}" for i in range(n_donors)]
    pb_dir = tmp_path / "pseudobulk" / region
    _write_pseudobulk(pb_dir, donors, n_ct, n_genes, rng)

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
    return donors, pb_dir, residual_csv, prediction, gpath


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


def _write_rosmap_substrate(tmp_path, n_donors, n_ct, n_genes, seed=1):
    """A ROSMAP-shaped substrate: Captum NPZ, one fold's predictions, metadata, .pt."""
    rng = np.random.default_rng(seed)
    donors = [f"R{i:06d}" for i in range(n_donors)]
    pb_dir = tmp_path / "precomputed"
    _write_pseudobulk(pb_dir, donors, n_ct, n_genes, rng)

    captum_npz = tmp_path / "composite_attributions.npz"
    np.savez(
        captum_npz,
        subject_ids=np.array(donors, dtype=object),
        attributions=rng.normal(size=(n_donors, n_ct, n_genes)),
    )
    canonical_dir = tmp_path / "canonical"
    (canonical_dir / "fold0").mkdir(parents=True)
    np.savez(
        canonical_dir / "fold0" / "val_predictions_best.npz",
        subject_ids=np.array(donors, dtype=object),
        predictions=rng.normal(size=n_donors),
    )
    metadata_csv = tmp_path / "metadata.csv"
    pd.DataFrame({
        "ROSMAP_IndividualID": donors,
        "gpath": rng.normal(size=n_donors),
        "amylsqrt": rng.normal(size=n_donors),
        "tangsqrt": rng.normal(size=n_donors),
    }).to_csv(metadata_csv, index=False)
    return donors, pb_dir, captum_npz, canonical_dir, metadata_csv


# --------------------------------------------------------------------------- #
# SEA-AD inputs
# --------------------------------------------------------------------------- #
def test_seaad_y_is_the_prediction_column_and_z_is_one_dimensional(
    tmp_path, monkeypatch,
):
    region = "MTG"
    donors, pb_dir, residual_csv, prediction, gpath = _write_seaad_substrate(
        tmp_path, region, n_donors=12, n_ct=2, n_genes=3,
    )
    _patch_cohort(monkeypatch, donors, gpath)
    args = _parse([
        "--cohort", "seaad", "--region", region,
        "--residual-csv", str(residual_csv), "cmi",
        "--precomputed-dir", str(pb_dir),
    ])
    attrs, ids, y, z = mod._load_seaad_cmi_inputs(args)
    assert attrs is None
    assert ids == donors
    on_disk = pd.read_csv(residual_csv)
    assert np.array_equal(y, on_disk["prediction"].to_numpy(dtype=float))
    assert y == pytest.approx(prediction)
    assert z.shape == (12, 1)
    assert np.array_equal(z[:, 0], gpath.to_numpy(dtype=float))
    # Y is the prediction, never the target or the residual (both carry NaN here).
    assert np.isfinite(y).all()


def test_seaad_missing_residual_csv_raises_naming_the_path(tmp_path):
    args = _parse([
        "--cohort", "seaad", "--region", "MTG",
        "--residual-csv", str(tmp_path / "absent.csv"), "cmi",
    ])
    with pytest.raises(FileNotFoundError, match="absent.csv"):
        mod._load_seaad_cmi_inputs(args)


def test_seaad_csv_without_prediction_column_raises(tmp_path, monkeypatch):
    region = "MTG"
    donors, pb_dir, residual_csv, _, gpath = _write_seaad_substrate(
        tmp_path, region, n_donors=8, n_ct=2, n_genes=3,
    )
    pd.read_csv(residual_csv).drop(columns=["prediction"]).to_csv(
        residual_csv, index=False)
    _patch_cohort(monkeypatch, donors, gpath)
    args = _parse([
        "--cohort", "seaad", "--region", region,
        "--residual-csv", str(residual_csv), "cmi",
        "--precomputed-dir", str(pb_dir),
    ])
    with pytest.raises(ValueError, match="no 'prediction' column"):
        mod._load_seaad_cmi_inputs(args)


def test_seaad_csv_missing_a_roster_donor_raises(tmp_path, monkeypatch):
    region = "MTG"
    donors, pb_dir, residual_csv, _, gpath = _write_seaad_substrate(
        tmp_path, region, n_donors=8, n_ct=2, n_genes=3,
    )
    pd.read_csv(residual_csv).iloc[1:].to_csv(residual_csv, index=False)
    _patch_cohort(monkeypatch, donors, gpath)
    args = _parse([
        "--cohort", "seaad", "--region", region,
        "--residual-csv", str(residual_csv), "cmi",
        "--precomputed-dir", str(pb_dir),
    ])
    with pytest.raises(ValueError, match="missing 1 of region MTG's 8 roster donors"):
        mod._load_seaad_cmi_inputs(args)


# --------------------------------------------------------------------------- #
# End to end, both cohorts
# --------------------------------------------------------------------------- #
def test_seaad_run_stamps_and_records_the_conditioning_dimension(
    tmp_path, monkeypatch,
):
    region = "AnG"
    donors, pb_dir, residual_csv, _, gpath = _write_seaad_substrate(
        tmp_path, region, n_donors=40, n_ct=2, n_genes=3, seed=3,
    )
    _patch_cohort(monkeypatch, donors, gpath)
    out_dir = tmp_path / "out"
    monkeypatch.setattr("sys.argv", [
        "run_resilience_analyses.py",
        "--cohort", "seaad", "--region", region,
        "--residual-csv", str(residual_csv),
        "--out-dir", str(out_dir),
        "cmi", "--source", "raw", "--aggregation", "max",
        "--precomputed-dir", str(pb_dir),
    ])
    mod.main()

    payload = json.loads(
        (out_dir / "conditional_mi_per_celltype_raw_max.json").read_text())
    assert set(_STAMP_KEYS) <= set(payload)
    assert payload["cohort"] == "seaad"
    assert payload["region"] == region
    assert payload["input_shuffle"] == "none"
    assert payload["estimand"] == mod._ESTIMAND_CMI
    assert payload["smoke"] is False
    assert payload["conditioning_columns"] == list(mod._SEAAD_Z_COLS)
    assert payload["n_conditioning"] == 1
    assert "3" in payload["conditioning_note"]
    assert payload["config"]["n_pathology_features"] == 1
    assert len(payload["per_cell_type"]) == 2
    # The cohort discriminator the whole-model consumers bind to stays absent.
    assert "fold_ensembled" not in payload


def test_rosmap_run_records_three_conditioning_columns_and_no_seaad_key(
    tmp_path, monkeypatch,
):
    donors, pb_dir, captum_npz, canonical_dir, metadata_csv = _write_rosmap_substrate(
        tmp_path, n_donors=40, n_ct=2, n_genes=3,
    )
    out_dir = tmp_path / "out"
    monkeypatch.setattr("sys.argv", [
        "run_resilience_analyses.py",
        "--captum-npz", str(captum_npz),
        "--canonical-dir", str(canonical_dir),
        "--metadata-csv", str(metadata_csv),
        "--out-dir", str(out_dir),
        "cmi", "--source", "raw", "--aggregation", "max",
        "--precomputed-dir", str(pb_dir),
    ])
    mod.main()

    payload = json.loads(
        (out_dir / "conditional_mi_per_celltype_raw_max.json").read_text())
    assert payload["cohort"] == "rosmap"
    assert payload["region"] is None
    assert payload["conditioning_columns"] == list(mod._ROSMAP_Z_COLS)
    assert payload["n_conditioning"] == 3
    assert payload["config"]["n_pathology_features"] == 3
    assert "conditioning_note" not in payload
    assert "fold_ensembled" not in payload
    assert len(payload["per_cell_type"]) == 2
    assert all(
        np.isfinite(r["conditional_mi_given_pathology"])
        for r in payload["per_cell_type"]
    )


def test_rosmap_attribution_source_still_runs(tmp_path, monkeypatch):
    """The Captum NPZ is still the row-order source and the 2D X on rosmap."""
    donors, pb_dir, captum_npz, canonical_dir, metadata_csv = _write_rosmap_substrate(
        tmp_path, n_donors=40, n_ct=2, n_genes=3, seed=5,
    )
    out_dir = tmp_path / "out"
    monkeypatch.setattr("sys.argv", [
        "run_resilience_analyses.py",
        "--captum-npz", str(captum_npz),
        "--canonical-dir", str(canonical_dir),
        "--metadata-csv", str(metadata_csv),
        "--out-dir", str(out_dir),
        "cmi", "--source", "attribution",
    ])
    mod.main()
    payload = json.loads(
        (out_dir / "conditional_mi_per_celltype_attribution.json").read_text())
    assert payload["config"]["input_was_vector"] is False
    assert payload["n_conditioning"] == 3
