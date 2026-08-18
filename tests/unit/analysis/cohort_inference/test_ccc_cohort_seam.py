"""Tests for the --cohort/--region seam on run_ccc_moderation.py.

The seam lets the directed CCC-moderation analysis run on either ROSMAP (default)
or one SEA-AD region. What these prove:

  * the ROSMAP defaults resolve to exactly the deployed paths, so the default
    invocation is unchanged, and no path argument carries a concrete argparse
    default that could pin one cohort's path onto the other;
  * ``--cohort seaad`` without a valid ``--region`` fails by name, and its outputs
    land under the region rather than in the canonical ROSMAP tree;
  * the SEA-AD inputs are the region's donor roster, the region's LIANA directory,
    the primary SEA-AD cognition outcome and the one global pathology construct
    SEA-AD carries, with a cell-count directory that must be the same directory the
    roster came from;
  * the inclusion rule (a LIANA parquet plus both construct values) is shared by
    the two arms;
  * the assembled-matrix cache carries the cohort and the region and refuses a
    cache built for another one, so a region cannot score another region's
    channels under its own name;
  * both the manifest and the cache sidecar stamp cohort, region and the two
    construct names, and the rosmap arm stamps ``region=None`` even when a stray
    ``--region`` is passed.

The SEA-AD end-to-end cases run on REAL on-disk inputs for one region, because a
test that builds its own substrate cannot see the wiring to the deployed layout.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.resdec_mhe.resilience_ops import run_ccc_moderation as mod

_E_SRC = "Deep-layer intratelencephalic"
_I_TGT = "MGE interneuron"
_PAIR = f"{_E_SRC}>{_I_TGT}"

# One real SEA-AD region, the largest roster, so the on-disk cases exercise the
# deployed layout rather than a fixture's imitation of it.
_REAL_REGION = "MTG"
_REAL_LIANA_DIR = mod.DEFAULT_LIANA_ROOT / f"seaad_{_REAL_REGION}"
_REAL_PSEUDOBULK_DIR = mod.DEFAULT_PSEUDOBULK_ROOT / _REAL_REGION

_real_inputs = pytest.mark.skipif(
    not (_REAL_LIANA_DIR.is_dir() and _REAL_PSEUDOBULK_DIR.is_dir()),
    reason=f"SEA-AD {_REAL_REGION} LIANA / pseudobulk inputs not on disk",
)


def _channel_index():
    return pd.MultiIndex.from_tuples(
        [(_E_SRC, _I_TGT, "L1", "R1"), (_I_TGT, _E_SRC, "L2", "R2")],
        names=["source", "target", "ligand_complex", "receptor_complex"],
    )


def _cache_inputs():
    """A tiny (Xwide, n_detected, n_used) triple for the cache-identity cases."""
    channels = _channel_index()
    subj = ["s1", "s2", "s3"]
    Xwide = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], index=subj, columns=channels
    )
    counts = pd.Series([3, 3], index=channels)
    return Xwide, counts, counts, subj


def _write_rosmap_substrate(root, n=12):
    """A ROSMAP-shaped cohort: R<id>.pt cell counts, LIANA parquets, metadata CSV."""
    liana_dir = root / "liana"
    pt_dir = root / "precomputed"
    liana_dir.mkdir(parents=True)
    pt_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    subj = [f"R{i}" for i in range(n)]
    for i, sid in enumerate(subj):
        torch.save(
            {
                "cell_type_order": [_E_SRC, _I_TGT, "Astrocyte"],
                "cell_counts": torch.tensor(
                    [100 + i, 200 + 2 * i, 300 + 3 * i], dtype=torch.int64
                ),
            },
            pt_dir / f"{sid}.pt",
        )
        rows = [
            (_E_SRC, _I_TGT, "L1", "R1", float(rng.normal() * 0.5 + 2.0)),
            (_I_TGT, _E_SRC, "L2", "R2", float(rng.normal() * 0.5 + 2.0)),
        ]
        df = pd.DataFrame(
            rows,
            columns=[
                "source", "target", "ligand_complex", "receptor_complex", "lr_means",
            ],
        )
        df["subject_id"] = sid
        df.to_parquet(liana_dir / f"liana_{sid}.parquet")
    meta_csv = root / "metadata.csv"
    pd.DataFrame(
        {
            "ROSMAP_IndividualID": subj,
            "cogn_global": rng.normal(size=n),
            "gpath": rng.normal(size=n),
        }
    ).to_csv(meta_csv, index=False)
    return liana_dir, pt_dir, meta_csv, subj


def _patch_cohort(monkeypatch, *, roster, pseudobulk_dir, outcome, pathology):
    """Serve the roster and both constructs without the four xlsx workbooks."""
    seen = {}

    class _FakeProvenance:
        def __init__(self):
            self.source_paths = {"pseudobulk": str(pseudobulk_dir)}

    class _FakeCohort:
        provenance = _FakeProvenance()

        @classmethod
        def from_config(cls, path, *, region):
            seen["config_path"] = path
            seen["region"] = region
            return cls()

        def outcome(self, name):
            seen["outcome_name"] = name
            return outcome

        def pathology(self, name):
            seen["pathology_name"] = name
            return pathology

    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(mod, "seaad_region_roster", lambda cohort: list(roster))
    return seen


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #
def test_parser_carries_no_concrete_path_default():
    """A concrete argparse default would pin one cohort's path onto the other."""
    args = mod.build_parser().parse_args([])
    assert args.cohort == "rosmap"
    assert args.region is None
    for name in ("liana_dir", "precomputed_dir", "metadata_csv", "out_dir"):
        assert getattr(args, name) is None, name


def test_rosmap_defaults_are_the_deployed_paths():
    args = mod.build_parser().parse_args([])
    mod._resolve_cohort_paths(args)
    assert args.liana_dir == mod._DEFAULT_LIANA
    assert args.precomputed_dir == mod._DEFAULT_PRECOMPUTED
    assert args.metadata_csv == mod._DEFAULT_METADATA
    assert args.out_dir == mod._DEFAULT_OUT


@pytest.mark.parametrize("region", ["DFC", "V1C"])
def test_seaad_paths_land_under_the_region_not_the_canonical_tree(region):
    args = mod.build_parser().parse_args(["--cohort", "seaad", "--region", region])
    mod._resolve_cohort_paths(args)
    assert args.liana_dir == mod.DEFAULT_LIANA_ROOT / f"seaad_{region}"
    assert args.precomputed_dir == mod.DEFAULT_PSEUDOBULK_ROOT / region
    assert args.out_dir == mod._SEAAD_OUT_ROOT / region
    assert args.out_dir.name == region
    assert "outputs/canonical" not in str(args.out_dir)
    # The ROSMAP metadata CSV is never resolved onto the seaad arm.
    assert args.metadata_csv is None


def test_seaad_without_region_raises_by_name():
    args = mod.build_parser().parse_args(["--cohort", "seaad"])
    with pytest.raises(ValueError, match="--region is required"):
        mod._resolve_cohort_paths(args)


def test_seaad_unknown_region_raises():
    args = mod.build_parser().parse_args(["--cohort", "seaad", "--region", "DLPFC"])
    with pytest.raises(ValueError, match="unknown SEA-AD region"):
        mod._resolve_cohort_paths(args)


def test_an_explicit_flag_wins_without_reverting_the_others(tmp_path):
    args = mod.build_parser().parse_args(
        ["--cohort", "seaad", "--region", "MEC", "--out-dir", str(tmp_path)]
    )
    mod._resolve_cohort_paths(args)
    assert args.out_dir == tmp_path
    assert args.liana_dir == mod.DEFAULT_LIANA_ROOT / "seaad_MEC"
    assert args.precomputed_dir == mod.DEFAULT_PSEUDOBULK_ROOT / "MEC"


# --------------------------------------------------------------------------- #
# Cohort sources and the shared inclusion rule
# --------------------------------------------------------------------------- #
def test_seaad_sources_are_the_roster_and_the_seaad_constructs(monkeypatch, tmp_path):
    roster = ["H1", "H2", "H3"]
    outcome = pd.Series([1.0, 2.0, 3.0], index=roster)
    pathology = pd.Series([0.1, 0.2, 0.3], index=roster)
    seen = _patch_cohort(
        monkeypatch,
        roster=roster,
        pseudobulk_dir=tmp_path,
        outcome=outcome,
        pathology=pathology,
    )
    ids, out_series, path_series = mod._seaad_cohort_sources(
        region="MTG", precomputed_dir=tmp_path, config_path=mod._SEAAD_COHORT_CONFIG
    )
    assert ids == roster
    assert seen["region"] == "MTG"
    assert seen["outcome_name"] == mod._SEAAD_OUTCOME == "harmonized_composite"
    assert seen["pathology_name"] == mod._SEAAD_PATHOLOGY == "neuropath_gpath_mirror"
    assert out_series is outcome
    assert path_series is pathology


def test_seaad_precomputed_dir_must_be_the_roster_directory(monkeypatch, tmp_path):
    """Counts from one directory and a roster from another are two donor sets."""
    _patch_cohort(
        monkeypatch,
        roster=["H1"],
        pseudobulk_dir=tmp_path / "real",
        outcome=pd.Series([1.0], index=["H1"]),
        pathology=pd.Series([0.1], index=["H1"]),
    )
    with pytest.raises(ValueError, match="is not region MTG's pseudobulk directory"):
        mod._seaad_cohort_sources(
            region="MTG",
            precomputed_dir=tmp_path / "other",
            config_path=mod._SEAAD_COHORT_CONFIG,
        )


def test_join_drops_subjects_without_liana_or_a_construct_value(tmp_path):
    liana_dir = tmp_path / "liana"
    liana_dir.mkdir()
    for sid in ("a", "b", "d"):
        pd.DataFrame({"x": [1]}).to_parquet(liana_dir / f"liana_{sid}.parquet")
    candidates = ["a", "b", "c", "d", "e"]
    outcome = pd.Series(
        [1.0, np.nan, 3.0, 4.0], index=["a", "b", "c", "d"], dtype=float
    )
    pathology = pd.Series(
        [0.1, 0.2, 0.3, np.nan], index=["a", "b", "c", "d"], dtype=float
    )

    ids, cogn, gpath = mod._join_cohort(
        candidate_ids=candidates,
        outcome_by_id=outcome,
        pathology_by_id=pathology,
        liana_dir=liana_dir,
    )
    # 'c' and 'e' have no parquet, 'b' has no outcome, 'd' has no pathology.
    assert ids == ["a"]
    assert cogn == pytest.approx([1.0])
    assert gpath == pytest.approx([0.1])


# --------------------------------------------------------------------------- #
# Cache identity
# --------------------------------------------------------------------------- #
def test_cache_round_trips_under_the_same_cohort_and_region(tmp_path):
    Xwide, n_detected, n_used, subj = _cache_inputs()
    cache_path = tmp_path / "_assembled.parquet"
    mod._write_cache(
        cache_path, Xwide, n_detected, n_used,
        S6=("A", "B"), liana_dir=tmp_path, cohort="seaad", region="MTG",
    )
    sidecar = json.loads(cache_path.with_suffix(".meta.json").read_text())
    assert sidecar["cohort"] == "seaad"
    assert sidecar["region"] == "MTG"

    Xback, _, _ = mod._assemble_with_cache(
        liana_dir=tmp_path, subject_ids=subj, S6=("A", "B"),
        cache_path=cache_path, use_cache=True, cohort="seaad", region="MTG",
    )
    assert Xback.index.tolist() == subj
    assert Xback.shape == (3, 2)


@pytest.mark.parametrize(
    ("cohort", "region", "match"),
    [
        ("seaad", "DFC", "region='MTG' in the cache, expected 'DFC'"),
        ("rosmap", None, "cohort='seaad' in the cache, expected 'rosmap'"),
    ],
)
def test_cache_refuses_another_cohort_or_region(tmp_path, cohort, region, match):
    """A region reading another region's assembly would score its channels."""
    Xwide, n_detected, n_used, subj = _cache_inputs()
    cache_path = tmp_path / "_assembled.parquet"
    mod._write_cache(
        cache_path, Xwide, n_detected, n_used,
        S6=("A", "B"), liana_dir=tmp_path, cohort="seaad", region="MTG",
    )
    with pytest.raises(ValueError, match=match):
        mod._assemble_with_cache(
            liana_dir=tmp_path, subject_ids=subj, S6=("A", "B"),
            cache_path=cache_path, use_cache=True, cohort=cohort, region=region,
        )


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
def test_rosmap_run_stamps_the_cohort_and_forces_region_none(tmp_path):
    """A stray --region must never reach a ROSMAP artifact, which has no region."""
    liana_dir, pt_dir, meta_csv, _ = _write_rosmap_substrate(tmp_path / "in")
    out_dir = tmp_path / "out"
    assert mod.main([
        "--region", "MTG",
        "--liana-dir", str(liana_dir),
        "--precomputed-dir", str(pt_dir),
        "--metadata-csv", str(meta_csv),
        "--out-dir", str(out_dir),
        "--k-detected", "1", "--n-min", "10", "--n-perm", "20", "--n-jobs", "1",
    ]) == 0

    prov = json.loads((out_dir / "manifest.json").read_text())["provenance"]
    assert prov["cohort"] == "rosmap"
    assert prov["region"] is None
    assert prov["outcome_construct"] == "cogn_global"
    assert prov["pathology_moderator_construct"] == "gpath"
    assert prov["seaad_cohort_config"] is None
    assert prov["metadata_csv_sha256"] == mod._sha256_of_file(meta_csv)
    # The deployed ROSMAP wording, unchanged by the seam.
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["base_independent_note"].startswith(
        "Reads raw cogn_global + gpath + LIANA + cell counts;"
    )
    sidecar = json.loads((out_dir / "_assembled.meta.json").read_text())
    assert sidecar["cohort"] == "rosmap"
    assert sidecar["region"] is None


@_real_inputs
def test_seaad_region_runs_on_the_real_on_disk_inputs(tmp_path):
    out_dir = tmp_path / "out"
    assert mod.main([
        "--cohort", "seaad", "--region", _REAL_REGION,
        "--out-dir", str(out_dir),
        "--substrate-pairs", _PAIR,
        "--n-perm", "200", "--n-jobs", "4",
    ]) == 0

    manifest = json.loads((out_dir / "manifest.json").read_text())
    prov = manifest["provenance"]
    assert prov["cohort"] == "seaad"
    assert prov["region"] == _REAL_REGION
    assert prov["outcome_construct"] == "harmonized_composite"
    assert prov["pathology_moderator_construct"] == "neuropath_gpath_mirror"
    assert prov["seaad_cohort_config"] == str(mod._SEAAD_COHORT_CONFIG)
    assert prov["liana_dir"] == str(_REAL_LIANA_DIR)
    assert prov["precomputed_dir"] == str(_REAL_PSEUDOBULK_DIR)
    assert prov["metadata_csv_sha256"] is None

    # The cohort is the region's donor roster restricted to donors with a LIANA
    # parquet and both constructs, so it is non-empty and no larger than the roster.
    n_roster = len(list(_REAL_PSEUDOBULK_DIR.glob("*.pt")))
    assert 0 < manifest["cohort_n"] <= n_roster

    per_channel = pd.read_csv(out_dir / "per_channel.csv")
    assert len(per_channel) > 0
    assert set(per_channel["source"]) == {_E_SRC}
    assert set(per_channel["target"]) == {_I_TGT}
    # The deployed inclusion gates keep a non-empty tested set on this roster, and
    # every channel the fit reports as 'ok' carries a finite coefficient.
    assert manifest["channels"]["tested"] > 0
    ok = per_channel[per_channel["status"] == "ok"]
    assert len(ok) > 0
    assert np.isfinite(ok["beta_int"].to_numpy()).all()
    assert np.isfinite(ok["q_storey"].to_numpy()).all()

    sidecar = json.loads((out_dir / "_assembled.meta.json").read_text())
    assert sidecar["cohort"] == "seaad"
    assert sidecar["region"] == _REAL_REGION
    assert sidecar["liana_dir"] == str(_REAL_LIANA_DIR)


@_real_inputs
def test_seaad_wrong_precomputed_dir_raises_against_the_real_roster(tmp_path):
    """The guard fires against the REAL adapter, not a stubbed provenance block."""
    other = mod.DEFAULT_PSEUDOBULK_ROOT / "DFC"
    with pytest.raises(ValueError, match="is not region MTG's pseudobulk directory"):
        mod.main([
            "--cohort", "seaad", "--region", _REAL_REGION,
            "--precomputed-dir", str(other),
            "--out-dir", str(tmp_path / "out"),
            "--substrate-pairs", _PAIR,
            "--n-jobs", "1",
        ])


@_real_inputs
def test_seaad_regions_have_disjoint_liana_and_out_paths():
    """No two regions resolve to the same inputs or the same out-dir."""
    liana, out = set(), set()
    for region in mod.SEAAD_REGIONS:
        args = mod.build_parser().parse_args(
            ["--cohort", "seaad", "--region", region]
        )
        mod._resolve_cohort_paths(args)
        liana.add(args.liana_dir)
        out.add(args.out_dir)
    assert len(liana) == len(out) == len(mod.SEAAD_REGIONS)
    assert Path(mod._DEFAULT_OUT) not in out


def test_seaad_outcome_override_reaches_the_COHORT_CALL(monkeypatch, tmp_path):
    """``--seaad-outcome`` must change which series is FETCHED, not just a label.

    Third instance of one defect shape in this codebase (the two replication drivers
    were the first two, both on 2026-08-17): an outcome override that is recorded in
    provenance while the fit keeps reading the module constant. Here the constant is
    read in TWO places, ``_seaad_cohort_sources`` (the actual input) and ``main``'s
    ``outcome_construct`` (the label), so threading only the label would produce a run
    labelled corrected and fit on the uncorrected outcome.

    ``_patch_cohort`` records the name handed to ``cohort.outcome()``, so this asserts
    the value that actually reached the cohort.
    """
    roster = ["H1", "H2", "H3"]
    outcome = pd.Series([1.0, 2.0, 3.0], index=roster)
    pathology = pd.Series([0.1, 0.2, 0.3], index=roster)
    seen = _patch_cohort(
        monkeypatch,
        roster=roster,
        pseudobulk_dir=tmp_path,
        outcome=outcome,
        pathology=pathology,
    )
    mod._seaad_cohort_sources(
        region="MTG",
        precomputed_dir=tmp_path,
        config_path=mod._SEAAD_COHORT_CONFIG,
        outcome_name="harmonized_composite_copath",
    )
    assert seen["outcome_name"] == "harmonized_composite_copath"
    # The pathology is NOT parameterized and must not drift with the outcome.
    assert seen["pathology_name"] == mod._SEAAD_PATHOLOGY


def test_seaad_outcome_defaults_to_the_shipped_construct():
    """Omitting the flag leaves every existing ccc_moderation artifact's meaning intact."""
    args = mod.build_parser().parse_args(["--cohort", "seaad", "--region", "MTG"])
    assert args.seaad_outcome == mod._SEAAD_OUTCOME == "harmonized_composite"
