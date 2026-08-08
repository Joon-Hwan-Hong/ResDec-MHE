"""Tests for residual-based resilient/vulnerable selection on the SEA-AD CF path.

``run_counterfactuals.py --cohort seaad`` selects the subjects it perturbs the same way
ROSMAP does: over that region's SEA-AD residual CSV, top-N largest residual = resilient
and top-N smallest = vulnerable, which is what fixes each subject's counterfactual target
DIRECTION. These tests prove:

  * the n largest / n smallest FINITE residuals are selected, and neither a NaN nor an
    infinite residual can occupy a slot.
  * the summary's ``n_resilient_targeted`` / ``n_vulnerable_targeted`` are NONZERO, and
    every regime it reports is ``resilient`` or ``vulnerable``.
  * only the SELECTED donors are batched (the unselected roster is never built).
  * ``dm.val_dataloader()`` is untouched on the seaad path (SEA-AD donors are not part
    of any ROSMAP train/val split, so there is no val filter to apply).
  * the summary records what defined the regimes: cohort, region, the CSV, and the
    residual's meaning.
  * every way the selection can be wrong RAISES, and does so before the checkpoint
    load: an absent CSV, a CSV disjoint from the region roster, duplicate or
    non-numeric ids, selection sizes that select nothing, and an output directory
    holding a different run.

They are GPU-free and run NO real model / counterfactual search: the checkpoint pick,
the model load, the head assert, the batched search, the cohort build, the splits /
age stats and the batch provider are all monkeypatched, and the residual CSV is a
real file written into ``tmp_path``.
"""
from __future__ import annotations

import argparse
import ast
import os
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT
from tests.support.driver_args import args_for

from scripts.resdec_mhe.interpretability import run_counterfactuals as mod


# --------------------------------------------------------------------------- #
# Fixture cohort + fakes
# --------------------------------------------------------------------------- #
# Residuals chosen so the ranking is unambiguous: d5 > d0 > d2 (resilient end),
# d6 < d1 < d4 (vulnerable end). d3 is unlabelled, so its residual is NaN. d8 / d9 are
# the non-finite pair that nlargest / nsmallest would happily rank first: pandas drops
# NaN on its own, so the infinities are what the np.isfinite filter actually earns.
_RESIDUALS = {
    "d0": 1.5, "d1": -2.0, "d2": 0.75, "d3": float("nan"),
    "d4": -0.5, "d5": 3.25, "d6": -4.0, "d7": 0.1,
    "d8": float("inf"), "d9": float("-inf"),
}
_ROSTER = sorted(_RESIDUALS)


class _FakeHead:
    """Stands in for DeterministicPredictionHead so the head-type assert passes."""


class _FakeModel:
    def __init__(self):
        self.encoder = SimpleNamespace(prediction_head=_FakeHead())
        # Records the freeze the driver owes. The driver calls ``requires_grad_(False)``
        # on the model it just loaded, so a stand-in without this method is not a model
        # the driver can accept. A real nn.Module returns self, so the fake does too.
        self.requires_grad_calls: list[bool] = []

    def requires_grad_(self, flag: bool):
        self.requires_grad_calls.append(bool(flag))
        return self


class _FakeDataModule:
    """dm stub whose ``val_dataloader`` is a spy (the seaad path must never call it)."""

    def __init__(self):
        self.batch_size = None
        self.val_dataloader_calls = 0

    def val_dataloader(self):
        self.val_dataloader_calls += 1
        return []


class _FakeCohort:
    last_region = None

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        return pd.Series([0.0] * len(_ROSTER), index=list(_ROSTER))


def _fake_batch(subject_ids, n_ct=31, n_genes=8):
    n = len(subject_ids)
    return {
        "subject_ids": list(subject_ids),
        "pseudobulk": torch.zeros(n, n_ct, n_genes),
        "region_pseudobulk": torch.zeros(n, 6, n_ct, n_genes),
        "region_mask": torch.zeros(n, 6, dtype=torch.bool),
    }


def _write_residual_csv(path: Path, residuals: dict[str, float] = _RESIDUALS) -> Path:
    """A SEA-AD residual CSV in the ROSMAP schema (subject_id FIRST, then the 3 values)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "subject_id": list(residuals),
            "target": [0.0] * len(residuals),
            "prediction": [-r for r in residuals.values()],
            "residual": list(residuals.values()),
        }
    ).to_csv(path, index=False)
    return path


def _args(tmp_out: Path, **overrides) -> argparse.Namespace:
    """A Namespace with every field main() reads; defaults drive the seaad path.

    Seeded from the REAL parser rather than listed by hand. A hand-listed fixture goes
    stale the moment the producer gains a flag, turning every test in the file into an
    AttributeError; that has now happened twice in this producer (once here when
    --input-shuffle landed), so the fixture is derived instead of restated.

    The derivation runs through the shared ``args_for`` rather than being spelled out
    here, so an override naming a dest the parser does not declare raises instead of
    setting an attribute nothing reads.
    """
    base = dict(
        config="configs/resdec_mhe/canonical.yaml",
        fold=0,
        canonical_dir="outputs/canonical/p5_canonical_seed42",
        splits_path="outputs/splits.json",
        # A path that does not exist: the seaad path must never fall back to the ROSMAP
        # --residual-csv, so any regression that reads it fails on a missing file.
        residual_csv=str(tmp_out / "MUST_NOT_BE_READ.csv"),
        seaad_residual_csv=None,
        device="cpu",
        out_dir=str(tmp_out),
        metadata_path="/fake",
        precomputed_dir=None,
        n_resilient=2,
        n_vulnerable=2,
        max_steps=2,
        lr=0.05,
        tol=1e-3,
        lambda_start=1e-3,
        lambda_max=1e3,
        lambda_mult=2.0,
        top_k=5,
        target_delta=0.5,
        target_mode="relative",
        seed=42,
        no_compile=True,
        per_subject=False,
        on_gpu=False,
        record_trajectory=False,
        cohort="seaad",
        region="MTG",
    )
    base.update(overrides)
    return args_for(mod, **base)


@pytest.fixture(autouse=True)
def _no_cf_env(monkeypatch):
    """Every parser default here reads a ``CF_*`` environment variable, so an operator
    shell exporting one silently changes what these tests exercise (``CF_INPUT_SHUFFLE``
    would run a FLOOR arm through the observed-arm assertions)."""
    for name in [k for k in os.environ if k.startswith("CF_")]:
        monkeypatch.delenv(name, raising=False)


def test_the_fixture_supplies_every_attribute_main_actually_reads(tmp_path):
    """THE DEFECT THIS NAMES, and it has now bitten this producer twice: ``main`` reads
    an ``args`` attribute the fixture does not supply, which surfaces as an
    AttributeError in every test in the file rather than as one clear failure.

    Reads the DEMAND side. Asserting the fixture is a superset of the PARSER would be
    vacuous now that ``_args`` is built from the parser and only updated.
    """
    tree = ast.parse(Path(mod.__file__).read_text())
    main_fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    read = {
        node.attr for node in ast.walk(main_fn)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name) and node.value.id == "args"
    }
    assert read, "main() reads no args attributes; the scan targets the wrong node"
    missing = read - set(vars(_args(tmp_path)))
    assert not missing, f"main() reads args.{sorted(missing)} which the fixture lacks"


def _install_fakes(monkeypatch) -> dict:
    """Fake the heavy machinery main() drives; record the search inputs and the batched donors."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _FakeDataModule()
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), dm, None),
    )
    monkeypatch.setattr(mod, "DeterministicPredictionHead", _FakeHead)
    monkeypatch.setattr(mod, "git_sha", lambda p: "fakesha")
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)

    recorded: dict = {"dm": dm, "batched_donors": []}

    def _fake_provider(region, cohort, **kwargs):
        recorded["batched_donors"].append(list(kwargs["donors"]))
        return _fake_batch(kwargs["donors"])

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    def _fake_run_batched(model, subject_batches, regime_map, device, args, mad_spec=None):
        recorded["regime_map"] = dict(regime_map)
        recorded["mad_spec"] = mad_spec
        recorded["order"] = [sid for sid, _ in subject_batches]
        return {
            "results": [
                {"subject_id": sid, "regime": regime_map[sid]}
                for sid, _ in subject_batches
            ],
            "__elapsed_min__": 0.0,
        }

    monkeypatch.setattr(mod, "_run_batched", _fake_run_batched)
    return recorded


def _summary(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "counterfactuals_fold0.json").read_text())


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def test_selects_largest_and_smallest_finite_residuals(monkeypatch, tmp_path):
    """resilient = the n largest residuals, vulnerable = the n smallest."""
    recorded = _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    assert mod.main(_args(tmp_path, seaad_residual_csv=str(csv))) == 0

    regime_map = recorded["regime_map"]
    assert {s for s, r in regime_map.items() if r == "resilient"} == {"d5", "d0"}
    assert {s for s, r in regime_map.items() if r == "vulnerable"} == {"d6", "d1"}


def test_nan_residual_donor_is_never_selected(monkeypatch, tmp_path):
    """End-to-end contract: an unlabelled donor never reaches a counterfactual.

    This does NOT pin the isfinite filter, which is what
    ``test_infinite_residual_donors_are_never_selected`` is for: pandas drops NaN inside
    nlargest / nsmallest on its own, so this passes with the filter removed. It is kept
    because the contract itself is worth asserting at the driver's boundary.
    """
    recorded = _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    mod.main(_args(tmp_path, seaad_residual_csv=str(csv), n_resilient=4, n_vulnerable=3))

    assert "d3" not in recorded["regime_map"]


def test_infinite_residual_donors_are_never_selected(monkeypatch, tmp_path):
    """The isfinite filter's real work: nlargest / nsmallest rank an infinity first.

    pandas drops NaN inside nlargest / nsmallest on its own, so a NaN-only fixture
    passes with the filter deleted. An infinite residual is not dropped, and would
    otherwise take the top slot at both ends.
    """
    recorded = _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    mod.main(_args(tmp_path, seaad_residual_csv=str(csv), n_resilient=3, n_vulnerable=3))

    assert "d8" not in recorded["regime_map"]
    assert "d9" not in recorded["regime_map"]


def test_summary_targeted_counts_are_nonzero(monkeypatch, tmp_path):
    """The placeholder path reported 0/0; real selection reports the requested counts."""
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))

    summary = _summary(tmp_path)
    assert summary["n_resilient_targeted"] == 2
    assert summary["n_vulnerable_targeted"] == 2


def test_every_donor_carries_a_real_regime(monkeypatch, tmp_path):
    """Each attributed donor is resilient or vulnerable, so its target direction is a
    selection result and never a uniform stand-in.

    The ``_SEAAD_PLACEHOLDER_REGIME`` assertion is a NAME-level tripwire against that
    stand-in being reintroduced under its old name, not coverage: the two assertions
    after it are what pin the behaviour.
    """
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))

    assert not hasattr(mod, "_SEAAD_PLACEHOLDER_REGIME")
    raw = (tmp_path / "counterfactuals_fold0.json").read_text()
    assert "unselected" not in raw
    assert {r["regime"] for r in _summary(tmp_path)["results"]} == {
        "resilient", "vulnerable",
    }


def test_only_selected_donors_are_batched(monkeypatch, tmp_path):
    """Only the selected donors are loaded; building the whole roster to discard most of
    it is wasted .pt / parquet reading."""
    recorded = _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))

    assert recorded["batched_donors"] == [["d5"], ["d0"], ["d6"], ["d1"]]


def test_val_dataloader_is_still_untouched(monkeypatch, tmp_path):
    """SEA-AD donors sit outside every ROSMAP fold split, so there is no val filter."""
    recorded = _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))

    assert recorded["dm"].val_dataloader_calls == 0


# --------------------------------------------------------------------------- #
# Failure modes that would otherwise be silent
# --------------------------------------------------------------------------- #
def test_absent_residual_csv_raises(monkeypatch, tmp_path):
    """A missing CSV must name the pass that builds it, not fall back to a placeholder."""
    _install_fakes(monkeypatch)

    with pytest.raises(FileNotFoundError, match="residual"):
        mod.main(_args(tmp_path, seaad_residual_csv=str(tmp_path / "absent.csv")))


def test_selection_is_validated_before_the_checkpoint_load(monkeypatch, tmp_path):
    """A bad selection should cost a second, not a model load plus a torch.compile."""
    _install_fakes(monkeypatch)

    def _boom(*a, **k):
        raise AssertionError("the model must not load before the selection is valid")

    monkeypatch.setattr(mod, "load_fold_model_and_val_batches", _boom)
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", _boom)

    with pytest.raises(FileNotFoundError, match="residual"):
        mod.main(_args(tmp_path, seaad_residual_csv=str(tmp_path / "absent.csv")))


def test_csv_without_a_residual_column_raises_by_name(monkeypatch, tmp_path):
    """A bare KeyError names neither the file nor the schema, on a path whose whole
    point is to fail cheaply and legibly."""
    _install_fakes(monkeypatch)
    csv = tmp_path / "residual_per_subject.csv"
    pd.DataFrame({"subject_id": ["d0", "d1"], "target": [0.0, 1.0]}).to_csv(
        csv, index=False
    )

    with pytest.raises(ValueError, match="residual"):
        mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))


def test_non_numeric_residual_column_raises_by_name(monkeypatch, tmp_path):
    """np.isfinite on an object column raises a TypeError that names nothing."""
    _install_fakes(monkeypatch)
    csv = tmp_path / "residual_per_subject.csv"
    pd.DataFrame(
        {
            "subject_id": ["d0", "d1"],
            "target": [0.0, 1.0],
            "prediction": [0.0, 1.0],
            "residual": ["high", "low"],
        }
    ).to_csv(csv, index=False)

    with pytest.raises(ValueError, match="non-numeric"):
        mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))


@pytest.mark.parametrize(
    ("sizes", "match"),
    [
        ({"n_resilient": -1}, ">= 0"),
        ({"n_vulnerable": -1}, ">= 0"),
        ({"n_resilient": 0, "n_vulnerable": 0}, "both 0"),
    ],
)
def test_degenerate_selection_sizes_raise(monkeypatch, tmp_path, sizes, match):
    """nlargest(-1) returns an EMPTY frame rather than raising, so a negative count
    silently drops that end; 0/0 would be mis-diagnosed as an empty residual pool."""
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    with pytest.raises(ValueError, match=match):
        mod.main(_args(tmp_path, seaad_residual_csv=str(csv), **sizes))


def test_duplicate_subject_id_in_the_csv_raises(monkeypatch, tmp_path):
    """A repeated id would let one donor occupy several selection slots."""
    _install_fakes(monkeypatch)
    csv = tmp_path / "residual_per_subject.csv"
    pd.DataFrame(
        {
            "subject_id": ["d0", "d0", "d1"],
            "target": [0.0, 0.0, 0.0],
            "prediction": [-1.0, -2.0, 1.0],
            "residual": [1.0, 2.0, -1.0],
        }
    ).to_csv(csv, index=False)

    with pytest.raises(ValueError, match="duplicate"):
        mod.main(_args(tmp_path, seaad_residual_csv=str(csv), n_resilient=1, n_vulnerable=1))


def test_csv_disjoint_from_the_roster_raises(monkeypatch, tmp_path):
    """A wrong-region CSV would otherwise select nothing and write a plausible empty run."""
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(
        tmp_path / "residual_per_subject.csv", residuals={"other0": 1.0, "other1": -1.0}
    )

    with pytest.raises(ValueError, match="no donor"):
        mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))


def test_pool_too_small_for_both_ends_raises(monkeypatch, tmp_path):
    """Overlapping ends would label one donor twice and double-count it in the batch."""
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(
        tmp_path / "residual_per_subject.csv", residuals={"d0": 1.0, "d1": -1.0}
    )

    with pytest.raises(ValueError, match="both"):
        mod.main(_args(tmp_path, seaad_residual_csv=str(csv), n_resilient=2, n_vulnerable=2))


# --------------------------------------------------------------------------- #
# What the summary records about the selection
# --------------------------------------------------------------------------- #
def test_summary_records_the_selection_provenance(monkeypatch, tmp_path):
    """The artifact where a reader meets 'resilient' must say what defined it."""
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))

    summary = _summary(tmp_path)
    assert summary["cohort"] == "seaad"
    assert summary["region"] == "MTG"
    assert summary["residual_csv"] == str(csv)
    assert "MODEL residual" in summary["regime_definition"]
    assert "RADC" in summary["regime_definition"]


def test_rosmap_summary_records_its_own_provenance(monkeypatch, tmp_path):
    """The same stamp on the deployed path, with region None and the ROSMAP CSV."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _FakeDataModule()
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), dm, None),
    )
    monkeypatch.setattr(mod, "DeterministicPredictionHead", _FakeHead)
    monkeypatch.setattr(mod, "git_sha", lambda p: "fakesha")
    monkeypatch.setattr(
        mod, "_run_batched", lambda *a, **k: {"results": [], "__elapsed_min__": 0.0}
    )
    csv = _write_residual_csv(tmp_path / "rosmap_residuals.csv")

    mod.main(_args(tmp_path, cohort="rosmap", region=None, residual_csv=str(csv)))

    summary = _summary(tmp_path)
    assert summary["cohort"] == "rosmap"
    assert summary["region"] is None
    assert summary["residual_csv"] == str(csv)


# --------------------------------------------------------------------------- #
# Output collisions
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("field", "override"),
    [
        ("target_mode", {"target_mode": "absolute"}),
        ("region", {"region": "DFC"}),
        ("target_delta", {"target_delta": 0.3}),
    ],
)
def test_a_different_run_into_one_out_dir_raises(monkeypatch, tmp_path, field, override):
    """counterfactuals_fold{f}.json is named by fold alone, so every field that changes
    what the file means has to be compared, not just the Wachter mode."""
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    mod.main(_args(tmp_path, seaad_residual_csv=str(csv)))

    with pytest.raises(ValueError, match=field):
        mod.main(_args(tmp_path, seaad_residual_csv=str(csv), **override))


def test_a_stray_unreadable_file_does_not_abort_the_run(monkeypatch, tmp_path):
    """The gate runs before the model load on BOTH cohorts, so a file it does not own
    must not take a deployed run down with it."""
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")
    (tmp_path / "counterfactuals_fold8.json").write_bytes(b"\xff\xfe not utf-8")
    (tmp_path / "counterfactuals_fold9.json").write_text("[1, 2, 3]")

    assert mod.main(_args(tmp_path, seaad_residual_csv=str(csv))) == 0


def test_rerunning_the_same_target_mode_is_allowed(monkeypatch, tmp_path):
    """Re-running one mode overwrites its own output, which is not a collision."""
    _install_fakes(monkeypatch)
    csv = _write_residual_csv(tmp_path / "residual_per_subject.csv")

    args = _args(tmp_path, seaad_residual_csv=str(csv), target_mode="relative")
    assert mod.main(args) == 0
    assert mod.main(args) == 0


def test_builder_output_feeds_the_selection_unchanged(monkeypatch, tmp_path):
    """Round trip: the builder's CSV is read by the CF loader with no adapter between.

    The loader falls back to the FIRST column as its id column, so this is what pins the
    builder's column ORDER, not just its column names.
    """
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as builder

    pred_dir = tmp_path / "composite_predictions"
    pred_dir.mkdir(parents=True)
    # y_pred 0 in every fold, so the fold-mean prediction is 0 and residual == target.
    for fold in range(2):
        np.savez(
            pred_dir / f"predictions_fold{fold}.npz",
            subject_ids=np.array(_ROSTER, dtype=object),
            y_true=np.array([_RESIDUALS[d] for d in _ROSTER], dtype=np.float64),
            y_pred=np.zeros(len(_ROSTER), dtype=np.float64),
        )
    (pred_dir / "provenance.json").write_text(
        json.dumps({"region": "MTG", "n_folds": 2})
    )
    out_csv = tmp_path / "residual_per_subject.csv"
    assert builder.main(
        argparse.Namespace(
            region="MTG", predictions_dir=pred_dir, out_csv=out_csv, n_folds=2,
        )
    ) == 0

    recorded = _install_fakes(monkeypatch)
    mod.main(_args(tmp_path, seaad_residual_csv=str(out_csv)))

    regime_map = recorded["regime_map"]
    assert {s for s, r in regime_map.items() if r == "resilient"} == {"d5", "d0"}
    assert {s for s, r in regime_map.items() if r == "vulnerable"} == {"d6", "d1"}


def test_seaad_residual_csv_defaults_to_the_region_scoped_path(monkeypatch):
    """The default is region-derived, so the seaad path can never read the ROSMAP CSV."""
    monkeypatch.delenv("CF_SEAAD_RESIDUAL_CSV", raising=False)
    args = mod.build_parser().parse_args(["--cohort", "seaad", "--region", "MTG"])
    assert args.seaad_residual_csv is None
    resolved = mod._resolve_seaad_residual_csv(args)
    assert resolved.parts[-2:] == ("MTG", "residual_per_subject.csv")
    assert "composite_predictions" in resolved.parts


def test_out_dir_defaults_per_cohort(monkeypatch):
    """A shared default would drop SEA-AD results into the ROSMAP canonical tree."""
    monkeypatch.delenv("CF_OUT_DIR", raising=False)
    parser = mod.build_parser()

    rosmap = mod._resolve_out_dir(parser.parse_args([]))
    seaad = mod._resolve_out_dir(
        parser.parse_args(["--cohort", "seaad", "--region", "MTG"])
    )

    assert rosmap.parts[:2] == ("outputs", "canonical")
    assert seaad.parts[:3] == ("outputs", "replication", "seaad")
    assert seaad.name == "MTG"
