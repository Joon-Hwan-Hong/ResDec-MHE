"""Tests for the SEA-AD predict-only composite pass (run_composite_predictions.py).

The pass runs ONE unoccluded composite prediction per donor per fold and saves it,
so a downstream residual CSV can be built without re-running any attribution sweep.
``y_hat = y_base + f_hat_1``: the base half is the deployed per-fold SEA-AD
``tabpfn_outer`` map, the residual half is the deployed encoder+head forward. These
tests prove:

  * one ``predictions_fold{f}.npz`` per fold, carrying EXACTLY the three pinned keys.
  * ``subject_ids`` is the region's full donor roster, in roster order, and a batch
    order that departs from it RAISES before the forward runs.
  * ``y_pred`` is the arithmetic sum of the fold's base map and the fold's residual
    forward (not one or the other, and not a fold-averaged value).
  * ``y_true`` is the SEA-AD cognition the model batch carries, NaN included.
  * a base map whose donor set differs from the roster in EITHER direction RAISES,
    rather than defaulting the difference to NaN (the silent ``.get(sid, np.nan)``
    failure mode the LOCO consumers have).
  * the provenance sidecar records the base map and bracket, and an output tree
    belonging to another run or another fold count is refused.
  * ``--region`` is required.

They are GPU-free and run NO real model forward / TabPFN: the checkpoint pick, the
model load, the cohort build, the batch provider, the splits / age stats and the
encoder forward are all monkeypatched, and the base maps are real npz files written
into ``tmp_path``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

from scripts.resdec_mhe.whole_model import run_composite_predictions as mod
from tests.support.driver_args import args_for


# --------------------------------------------------------------------------- #
# Fixture cohort: 5 donors, one of them without a cognitive label (the SEA-AD
# roster-vs-scored gap that makes the whole-model map full-roster).
# --------------------------------------------------------------------------- #
_ROSTER = ["d0", "d1", "d2", "d3", "d4"]
_COGNITION = {"d0": 0.5, "d1": -1.25, "d2": 2.0, "d3": float("nan"), "d4": 0.75}


class _FakeCohort:
    """SeaadCohort stub: ``outcome()`` supplies the roster index seaad_region_roster reads."""

    last_region = None

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        return pd.Series([_COGNITION[d] for d in _ROSTER], index=list(_ROSTER))


def _fake_batch(donors):
    """A SEA-AD donor-chunk batch carrying the keys this driver reads."""
    n = len(donors)
    return {
        "subject_ids": list(donors),
        "pseudobulk": torch.zeros(n, 2, 4),
        "region_pseudobulk": torch.zeros(n, 6, 2, 4),
        "cognition": torch.tensor(
            [[_COGNITION[d]] for d in donors], dtype=torch.float32
        ),
    }


def _write_base_maps(
    tabpfn_dir: Path, base_by_fold: list[list[float]], donors: list[str] = _ROSTER
) -> None:
    """Write real ``tabpfn_outer_fold{f}.npz`` files in the deployed compute_outer schema."""
    tabpfn_dir.mkdir(parents=True, exist_ok=True)
    for fold, base in enumerate(base_by_fold):
        np.savez(
            tabpfn_dir / f"tabpfn_outer_fold{fold}.npz",
            val_subject_ids=np.array(donors, dtype=object),
            y_true=np.array(
                [_COGNITION.get(d, 0.0) for d in donors], dtype=np.float32
            ),
            y_tabpfn=np.asarray(base, dtype=np.float32),
            sigma_tabpfn=np.zeros(len(donors), dtype=np.float32),
            train_n=7,
        )


def _args(tmp_path: Path, **overrides) -> argparse.Namespace:
    """A Namespace with every field main() reads; defaults drive a 2-fold SEA-AD run."""
    base = dict(
        config=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
        pred_root=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
        splits_path=_WORKTREE_ROOT / "outputs/splits.json",
        metadata_path=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        precomputed_dir=_WORKTREE_ROOT / "data/precomputed",
        tabpfn_dir=tmp_path / "tabpfn_outer",
        out_dir=tmp_path / "composite_predictions",
        region="MTG",
        base_bracket="raw",
        n_folds=2,
        device="cpu",
        seaad_encoder_chunk=2,
    )
    base.update(overrides)
    # DERIVED from the driver's own parser: the dict above is applied as OVERRIDES on top of
    # `build_parser().parse_args([])`, so a dest the parser gains later arrives at its REAL
    # default instead of being absent and surfacing as AttributeError inside main().
    return args_for(mod, **base)


def _install_fakes(monkeypatch, residual_by_fold: list[list[float]]) -> dict:
    """Fake the heavy machinery (ckpt / model load / cohort / provider / forward).

    Returns a dict recording the donor lists the batch provider was asked for.
    """
    monkeypatch.chdir(_WORKTREE_ROOT)
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "pick_max_r2_ckpt", lambda p: _WORKTREE_ROOT / "fake" / "best.ckpt"
    )
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (object(), object(), None),
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(mod, "move_batch_to_device", lambda b, d, **k: b)
    monkeypatch.setattr(mod, "git_sha", lambda p: "fakesha")

    recorded: dict = {"donors": []}

    def _fake_provider(region, cohort, **kwargs):
        recorded["donors"].append(list(kwargs["donors"]))
        return _fake_batch(kwargs["donors"])

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    calls = {"n": 0}

    def _fake_forward(model, chunk_batches):
        """Return one residual per donor IN THE BATCHES' OWN ORDER.

        Indexing the fold's residual vector by the donor's roster position, rather than
        returning the vector wholesale, is what lets a misaligned batch order show up as
        a wrong y_pred instead of passing unnoticed.
        """
        residual = residual_by_fold[calls["n"]]
        calls["n"] += 1
        donors = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
        return np.asarray(
            [residual[_ROSTER.index(d)] for d in donors], dtype=np.float64
        )

    monkeypatch.setattr(mod, "deployed_residual_forward_chunked", _fake_forward)
    return recorded


# --------------------------------------------------------------------------- #
# Guard
# --------------------------------------------------------------------------- #
def test_region_is_required(tmp_path):
    """--region is the SEA-AD region to predict; None raises before any load."""
    with pytest.raises(ValueError, match="region"):
        mod.main(_args(tmp_path, region=None))


# --------------------------------------------------------------------------- #
# Output contract
# --------------------------------------------------------------------------- #
def test_writes_one_npz_per_fold_with_the_pinned_keys(monkeypatch, tmp_path):
    """One predictions_fold{f}.npz per fold, each carrying exactly the 3 pinned keys."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])

    assert mod.main(_args(tmp_path)) == 0

    out_dir = tmp_path / "composite_predictions"
    written = sorted(p.name for p in out_dir.glob("predictions_fold*.npz"))
    assert written == ["predictions_fold0.npz", "predictions_fold1.npz"]
    for name in written:
        with np.load(out_dir / name, allow_pickle=True) as d:
            assert set(d.keys()) == {"subject_ids", "y_true", "y_pred"}


def test_subject_ids_are_the_full_roster_in_roster_order(monkeypatch, tmp_path):
    """Every fold scores the FULL region roster (ROSMAP folds do not partition SEA-AD)."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])

    mod.main(_args(tmp_path))

    for fold in range(2):
        with np.load(
            tmp_path / "composite_predictions" / f"predictions_fold{fold}.npz",
            allow_pickle=True,
        ) as d:
            assert [str(s) for s in d["subject_ids"]] == _ROSTER


def test_y_pred_is_base_plus_residual_per_fold(monkeypatch, tmp_path):
    """y_hat = y_base + f_hat_1, per fold, with no fold averaging at this stage."""
    residual_by_fold = [[0.1, 0.2, 0.3, 0.4, 0.5], [-1.0, -2.0, -3.0, -4.0, -5.0]]
    base_by_fold = [[1.0, 2.0, 3.0, 4.0, 5.0], [10.0, 20.0, 30.0, 40.0, 50.0]]
    _install_fakes(monkeypatch, residual_by_fold)
    _write_base_maps(tmp_path / "tabpfn_outer", base_by_fold)

    mod.main(_args(tmp_path))

    for fold in range(2):
        with np.load(
            tmp_path / "composite_predictions" / f"predictions_fold{fold}.npz",
            allow_pickle=True,
        ) as d:
            np.testing.assert_allclose(
                d["y_pred"],
                np.asarray(base_by_fold[fold]) + np.asarray(residual_by_fold[fold]),
                rtol=0, atol=1e-6,
            )
            assert np.isfinite(d["y_pred"]).all()


def test_y_true_is_the_batch_cognition_including_nan(monkeypatch, tmp_path):
    """The unlabelled donor keeps its NaN outcome rather than being dropped or imputed."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])

    mod.main(_args(tmp_path))

    with np.load(
        tmp_path / "composite_predictions" / "predictions_fold0.npz", allow_pickle=True
    ) as d:
        np.testing.assert_allclose(
            d["y_true"],
            np.array([_COGNITION[s] for s in _ROSTER], dtype=np.float64),
            rtol=0, atol=1e-6, equal_nan=True,
        )


def test_base_map_missing_a_roster_donor_raises(monkeypatch, tmp_path):
    """A short base map RAISES, naming the donor: the .get(sid, np.nan) default is silent."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(
        tmp_path / "tabpfn_outer", [[1.0] * 4, [2.0] * 4], donors=_ROSTER[:4]
    )

    with pytest.raises(ValueError, match="d4"):
        mod.main(_args(tmp_path))


def test_base_map_with_a_donor_the_roster_lacks_raises(monkeypatch, tmp_path):
    """The mirror direction: a map covering donors this region does not have was built
    for a different region or a different roster vintage, and its rows would not line
    up with the residual even though every roster donor is present."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(
        tmp_path / "tabpfn_outer",
        [[1.0] * 6, [2.0] * 6],
        donors=[*_ROSTER, "dFOREIGN"],
    )

    with pytest.raises(ValueError, match="dFOREIGN"):
        mod.main(_args(tmp_path))


def test_batch_order_departing_from_the_roster_raises_before_the_forward(
    monkeypatch, tmp_path
):
    """base + residual compose by POSITION, so a reordered batch would silently pair
    each donor's base with another donor's residual."""
    _install_fakes(monkeypatch, [[0.1, 0.2, 0.3, 0.4, 0.5]])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5])

    def _boom(*a, **k):
        raise AssertionError("the forward must not run on a misaligned batch order")

    monkeypatch.setattr(mod, "deployed_residual_forward_chunked", _boom)
    shuffled = ["d2", "d0", "d4", "d1", "d3"]
    monkeypatch.setattr(
        mod, "_seaad_chunk_batches",
        lambda args, cfg, fold, splits, cohort: [_fake_batch(shuffled)],
    )

    with pytest.raises(ValueError, match="roster"):
        mod.main(_args(tmp_path, n_folds=1))


def test_writes_a_provenance_sidecar(monkeypatch, tmp_path):
    """The npz keys are pinned to three, so the base bracket is only recoverable here.

    ``tabpfn_dir`` carries the bracket as a path component, and the output path does
    not, so without this sidecar a raw-bracket and a light-bracket run are
    indistinguishable once written.
    """
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])

    mod.main(_args(tmp_path))

    prov = json.loads(
        (tmp_path / "composite_predictions" / "provenance.json").read_text()
    )
    assert prov["region"] == "MTG"
    assert prov["tabpfn_dir"] == str(tmp_path / "tabpfn_outer")
    assert prov["n_folds"] == 2
    assert prov["seaad_encoder_chunk"] == 2
    assert prov["git_commit"] == "fakesha"
    assert len(prov["ckpt_per_fold"]) == 2


def test_provenance_is_written_before_the_folds_run(monkeypatch, tmp_path):
    """An interrupted run must still be identifiable: predictions with no record of the
    bracket that produced them are the exact loss the sidecar exists to prevent."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])

    def _die_on_first_fold(*a, **k):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(mod, "process_fold", _die_on_first_fold)

    with pytest.raises(RuntimeError, match="interrupted"):
        mod.main(_args(tmp_path))

    prov = json.loads(
        (tmp_path / "composite_predictions" / "provenance.json").read_text()
    )
    assert prov["folds_written"] == 0
    assert prov["base_bracket"] == "raw"


def test_light_bracket_gets_its_own_default_out_dir(tmp_path):
    """Both base brackets are populated on disk for all 10 regions, so a shared default
    would let the sensitivity arm overwrite the primary result."""
    parser = mod.build_parser()
    raw = mod._resolve_out_dir(parser.parse_args(["--region", "MTG"]))
    light = mod._resolve_out_dir(
        parser.parse_args(["--region", "MTG", "--base-bracket", "light"])
    )
    assert raw.name == "MTG"
    assert light == raw / "light"


def test_out_dir_holding_output_from_another_base_map_raises(monkeypatch, tmp_path):
    """--base-bracket separates the arms by default, but --tabpfn-dir can still be
    pointed at another bracket's map while the arm label stays raw. The sidecar is then
    the only thing that notices, so it is checked before anything is written."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])
    mod.main(_args(tmp_path))

    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_light", [[9.0] * 5, [9.0] * 5])
    with pytest.raises(ValueError, match="tabpfn_dir"):
        mod.main(_args(tmp_path, tabpfn_dir=tmp_path / "tabpfn_light"))


def test_out_dir_holding_another_regions_output_raises(monkeypatch, tmp_path):
    """SEA-AD donor ids are shared across regions, so nothing in the npz would reveal
    that a second region had overwritten the first."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])
    mod.main(_args(tmp_path))

    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    with pytest.raises(ValueError, match="region"):
        mod.main(_args(tmp_path, region="DFC"))


def test_stale_fold_files_beyond_n_folds_raise(monkeypatch, tmp_path):
    """A shorter re-run must not leave a longer run's folds to be averaged in: stale
    files carry the same roster and the same y_true, so nothing downstream sees them."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])
    out_dir = tmp_path / "composite_predictions"
    out_dir.mkdir(parents=True)
    (out_dir / "predictions_fold4.npz").write_bytes(b"stale")
    # A hand-named neighbour matches the same glob and must be skipped, not crash it.
    (out_dir / "predictions_fold_old.npz").write_bytes(b"unrelated")

    with pytest.raises(ValueError, match="predictions_fold4"):
        mod.main(_args(tmp_path))


def test_a_missing_checkpoint_raises_before_any_fold_runs(monkeypatch, tmp_path):
    """Resolving 5 checkpoints is a directory listing; a missing fold-4 checkpoint must
    not surface after four folds of GPU time."""
    _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])

    def _pick(path):
        if path.parent.name == "fold1":
            raise FileNotFoundError(f"no checkpoint in {path}")
        return path / "best.ckpt"

    monkeypatch.setattr(mod, "pick_max_r2_ckpt", _pick)

    def _boom(*a, **k):
        raise AssertionError("no fold may run before every checkpoint resolves")

    monkeypatch.setattr(mod, "process_fold", _boom)

    with pytest.raises(FileNotFoundError, match="fold1"):
        mod.main(_args(tmp_path))


def test_donor_chunks_cover_the_roster_contiguously(monkeypatch, tmp_path):
    """The encoder chunking is a memory bound only: chunk-concatenation == roster order."""
    recorded = _install_fakes(monkeypatch, [[0.1] * 5, [0.2] * 5])
    _write_base_maps(tmp_path / "tabpfn_outer", [[1.0] * 5, [2.0] * 5])

    mod.main(_args(tmp_path, n_folds=1, seaad_encoder_chunk=2))

    assert recorded["donors"] == [["d0", "d1"], ["d2", "d3"], ["d4"]]


# --------------------------------------------------------------------------- #
# The residual CSV built from those per-fold predictions (A3b)
# --------------------------------------------------------------------------- #
def _write_predictions(
    pred_dir: Path,
    y_pred_by_fold: list[list[float]],
    y_true: list[float] | None = None,
    donors: list[str] = _ROSTER,
    provenance: dict | None = None,
) -> Path:
    """Write the composite pass's output: the per-fold npz files plus the sidecar."""
    pred_dir.mkdir(parents=True, exist_ok=True)
    if y_true is None:
        y_true = [_COGNITION[d] for d in donors]
    for fold, y_pred in enumerate(y_pred_by_fold):
        np.savez(
            pred_dir / f"predictions_fold{fold}.npz",
            subject_ids=np.array(donors, dtype=object),
            y_true=np.asarray(y_true, dtype=np.float64),
            y_pred=np.asarray(y_pred, dtype=np.float64),
        )
    if provenance is not None:
        (pred_dir / "provenance.json").write_text(json.dumps(provenance))
    else:
        (pred_dir / "provenance.json").write_text(
            json.dumps({"region": "MTG", "n_folds": len(y_pred_by_fold)})
        )
    return pred_dir


def _csv_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    base = dict(
        region="MTG",
        predictions_dir=tmp_path / "composite_predictions",
        out_csv=tmp_path / "residual_per_subject.csv",
        n_folds=2,
    )
    base.update(overrides)
    # Derived from build_seaad_residual_csv's parser, NOT the composite driver's: this fixture
    # drives a different module, and `predictions_dir` / `out_csv` are dests only that parser
    # declares. Deriving from the wrong module would raise here rather than silently setting
    # attributes nothing reads.
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as _csv_mod
    return args_for(_csv_mod, **base)


def test_residual_csv_has_the_rosmap_schema_with_subject_id_first(tmp_path):
    """The CF consumer falls back to the FIRST column as its id column, so order matters."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    _write_predictions(
        tmp_path / "composite_predictions", [[1.0] * 5, [3.0] * 5]
    )
    assert csv_mod.main(_csv_args(tmp_path)) == 0

    df = pd.read_csv(tmp_path / "residual_per_subject.csv")
    assert list(df.columns) == ["subject_id", "target", "prediction", "residual"]


def test_residual_equals_target_minus_prediction(tmp_path):
    """The pinned definition, mirroring ROSMAP: residual = observed - model composite."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    _write_predictions(
        tmp_path / "composite_predictions",
        [[1.0, 2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0, 7.0]],
    )
    csv_mod.main(_csv_args(tmp_path))

    df = pd.read_csv(tmp_path / "residual_per_subject.csv")
    np.testing.assert_allclose(
        df["residual"], df["target"] - df["prediction"],
        rtol=0, atol=1e-6, equal_nan=True,
    )


def test_prediction_is_the_per_donor_mean_over_folds(tmp_path):
    """Every ROSMAP-trained fold scores the whole SEA-AD roster, so the folds ensemble."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    _write_predictions(
        tmp_path / "composite_predictions",
        [[1.0, 2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0, 7.0]],
    )
    csv_mod.main(_csv_args(tmp_path))

    df = pd.read_csv(tmp_path / "residual_per_subject.csv").set_index("subject_id")
    np.testing.assert_allclose(
        df.loc[_ROSTER, "prediction"], [2.0, 3.0, 4.0, 5.0, 6.0], rtol=0, atol=1e-9
    )


def test_unlabelled_donor_keeps_a_nan_residual_row(tmp_path):
    """The row stays so the roster is whole; the CF consumer's finite filter drops it."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    _write_predictions(tmp_path / "composite_predictions", [[1.0] * 5, [3.0] * 5])
    csv_mod.main(_csv_args(tmp_path))

    df = pd.read_csv(tmp_path / "residual_per_subject.csv")
    residual = df.set_index("subject_id")["residual"].to_dict()
    assert len(df) == len(_ROSTER)
    assert np.isnan(residual["d3"])
    assert np.isfinite(residual["d0"])


def test_missing_fold_file_raises(tmp_path):
    """Four folds where five were intended still averages cleanly, so it must be caught."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    _write_predictions(
        tmp_path / "composite_predictions", [[1.0] * 5],
        provenance={"region": "MTG", "n_folds": 2},
    )

    with pytest.raises(FileNotFoundError, match="predictions_fold1"):
        csv_mod.main(_csv_args(tmp_path))


def test_outcome_disagreeing_across_folds_raises(tmp_path):
    """y_true is one cohort construct; a per-fold disagreement means a different one."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    pred_dir = tmp_path / "composite_predictions"
    _write_predictions(
        pred_dir, [[1.0] * 5], provenance={"region": "MTG", "n_folds": 2}
    )
    np.savez(
        pred_dir / "predictions_fold1.npz",
        subject_ids=np.array(_ROSTER, dtype=object),
        y_true=np.arange(5, dtype=np.float64),
        y_pred=np.full(5, 3.0),
    )

    with pytest.raises(ValueError, match="y_true"):
        csv_mod.main(_csv_args(tmp_path))


def test_roster_disagreeing_across_folds_raises(tmp_path):
    """A fold short of a donor would otherwise fail as a bare KeyError when the frame
    is assembled, long after the cause."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    pred_dir = tmp_path / "composite_predictions"
    _write_predictions(
        pred_dir, [[1.0] * 5], provenance={"region": "MTG", "n_folds": 2}
    )
    np.savez(
        pred_dir / "predictions_fold1.npz",
        subject_ids=np.array(_ROSTER[:4], dtype=object),
        y_true=np.array([_COGNITION[d] for d in _ROSTER[:4]], dtype=np.float64),
        y_pred=np.full(4, 3.0),
    )

    with pytest.raises(ValueError, match="roster"):
        csv_mod.main(_csv_args(tmp_path))


def test_stale_extra_folds_are_caught_by_the_sidecar(tmp_path):
    """The staleness no other guard can see: leftover folds share the roster and the
    y_true of fresh ones, so only the recorded fold count separates them."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    pred_dir = _write_predictions(
        tmp_path / "composite_predictions",
        [[1.0] * 5, [3.0] * 5, [99.0] * 5],
        provenance={"region": "MTG", "n_folds": 3},
    )
    assert (pred_dir / "predictions_fold2.npz").is_file()

    with pytest.raises(ValueError, match="n_folds"):
        csv_mod.main(_csv_args(tmp_path, n_folds=2))


def test_region_disagreeing_with_the_sidecar_raises(tmp_path):
    """SEA-AD donor ids are shared across regions, so a wrong-region directory would
    otherwise pass every roster check."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    _write_predictions(
        tmp_path / "composite_predictions", [[1.0] * 5, [3.0] * 5],
        provenance={"region": "DFC", "n_folds": 2},
    )

    with pytest.raises(ValueError, match="region"):
        csv_mod.main(_csv_args(tmp_path))


def test_absent_sidecar_raises(tmp_path):
    """Without it the fold count cannot be verified at all."""
    from scripts.resdec_mhe.resilience_ops import build_seaad_residual_csv as csv_mod

    pred_dir = _write_predictions(
        tmp_path / "composite_predictions", [[1.0] * 5, [3.0] * 5]
    )
    (pred_dir / "provenance.json").unlink()

    with pytest.raises(FileNotFoundError, match="provenance"):
        csv_mod.main(_csv_args(tmp_path))


def test_pathology_mode_defaults_to_composite_and_zeros_needs_its_own_out_dir():
    """Fails if the default mode changes or a zeros run can write into the primary tree."""
    import importlib.util
    import pytest
    from pathlib import Path

    path = Path(__file__).resolve().parents[4] / "scripts/resdec_mhe/whole_model/run_composite_predictions.py"
    spec = importlib.util.spec_from_file_location("rcp_mode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args(["--region", "DFC"])
    assert args.pathology_mode == "composite"
    zeros = mod.build_parser().parse_args(["--region", "DFC", "--pathology-mode", "zeros"])
    with pytest.raises(ValueError, match="explicit --out-dir"):
        mod.main(zeros)
