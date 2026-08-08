"""Tests for ``--distance`` on run_counterfactuals.py: the MAD-weighted L1 seam.

``--distance mad_l1`` swaps the Wachter objective's squared-L2 term for the reference's
MAD-weighted L1, taken over the fold's TRAIN subjects. That touches four things a wrong
implementation would get past every other test in this tree, so each has a test here:

  * THE FEATURE ORDER OF THE MAD VECTOR. The search optimises the flattened
    ``region_pseudobulk[:, slot, :, :]``, so cell type c owns positions
    ``[c * n_gene, (c + 1) * n_gene)``. A transposed or re-ordered reference has the
    right LENGTH and gives every feature another feature's price; the run completes and
    the numbers mean nothing. ``test_a_transposed_reference_is_caught`` is the guard.
  * WHICH SUBJECTS DEFINE IT. The searched subjects are held out by construction, and
    letting one into the reference would let its own value set the price of moving it.
  * WHICH SLOT IT WAS BUILT FOR. The caller resolves the slot from one subject's batch
    and the runner from the merged batch, so the two are compared rather than assumed
    equal.
  * THE RUN IDENTITY. An l2sq and a mad_l1 summary are structurally identical and the
    filename carries only the fold, so without ``distance`` in the identity the two
    share a directory and one's delta sidecar is read as the other's.

Plus the inertness guard: the default path must reach the solver with
``distance="l2sq"`` and no weights at all, or every deployed counterfactual number
moves.

And the pre-flight ACTIVATION gate, which is a fifth thing a wrong implementation gets
past everything else: a ``mad_l1`` ladder whose top rung cannot clear the proximal
threshold returns ``x_cf == x_init`` for every subject, having spent the full evaluation
budget doing it. The formula behind the gate is an algebraic identity in the solver's own
step, so the test that matters is the one comparing it against a hand-computed value on a
fixture that DISCRIMINATES: a factor of 2, a min instead of a max over features, ``1/MAD``
instead of ``MAD``, and dropping the perturbable mask each give a different answer there.

GPU-free and model-free: the checkpoint pick, the model load, the head assert, the
closure builders and the searches themselves are monkeypatched.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT
from tests.support.driver_args import args_for

from scripts.resdec_mhe.interpretability import run_counterfactuals as mod

_PFC = mod.PFC_REGION_IDX
_N_REGIONS = 6


@pytest.fixture(autouse=True)
def _no_cf_env(monkeypatch):
    """Every parser default here reads a ``CF_*`` environment variable, so an operator
    shell carrying one silently changes what these tests exercise."""
    for name in [k for k in os.environ if k.startswith("CF_")]:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class _FakeHead:
    """Stands in for DeterministicPredictionHead so the head-type assert passes."""


class _FakeModel:
    def __init__(self):
        self.encoder = SimpleNamespace(prediction_head=_FakeHead())
        # Records the freeze the driver owes. None means it was never called, which is
        # the state that let ~20000 backward passes accumulate parameter gradients no
        # one reads. A real nn.Module returns self here, so the fake does too.
        self.requires_grad_calls: list[bool] = []

    def requires_grad_(self, flag: bool):
        self.requires_grad_calls.append(bool(flag))
        return self


class _FakeDataModule:
    """dm stub exposing both loaders, each a spy over a fixed list of batches."""

    def __init__(self, val_batches=(), train_batches=()):
        self._val = list(val_batches)
        self._train = list(train_batches)
        self.batch_size = None
        self.val_dataloader_calls = 0
        self.train_dataloader_calls = 0

    def val_dataloader(self):
        self.val_dataloader_calls += 1
        return list(self._val)

    def train_dataloader(self):
        self.train_dataloader_calls += 1
        return list(self._train)


def _batch(subject_ids, blocks, *, slot=_PFC, n_ct=None, n_gene=None):
    """A collated batch whose ``region_pseudobulk`` carries ``blocks`` in ``slot``.

    ``blocks`` is ``[B, n_ct, n_gene]``. Every other region slot stays zero, which is the
    deployed ROSMAP shape for PFC-only subjects.
    """
    blocks = np.asarray(blocks, dtype=np.float32)
    if blocks.ndim == 2:
        blocks = blocks[None, ...]
    B, bc, bg = blocks.shape
    n_ct = bc if n_ct is None else n_ct
    n_gene = bg if n_gene is None else n_gene
    rp = torch.zeros(B, _N_REGIONS, n_ct, n_gene)
    rp[:, slot, :, :] = torch.from_numpy(blocks)
    mask = torch.zeros(B, _N_REGIONS, dtype=torch.bool)
    mask[:, slot] = True
    return {
        "subject_ids": list(subject_ids),
        "pseudobulk": rp[:, _PFC, :, :].clone(),
        "region_pseudobulk": rp,
        "region_mask": mask,
        # ``_stack_subject_batches`` merges the cell branch too, so these must be
        # present and shaped even though the search never reads them: the cell
        # embedding is precomputed once and held constant across every step.
        "cell_data": torch.zeros(0, n_gene),
        "cell_offsets": torch.zeros(B, n_ct + 1, dtype=torch.long),
    }


def _distinct_block(n_ct: int, n_gene: int) -> np.ndarray:
    """``D[c, g] = 10 * (c + 1) + (g + 1)``: all entries distinct, and asymmetric.

    Distinctness is what makes a permuted feature order detectable at all, and the
    asymmetry is what makes a TRANSPOSED build detectable specifically: ``D.T`` holds the
    same 15 values in a different order, so a length check cannot see it and only a
    position-by-position comparison can.
    """
    return (
        10.0 * (np.arange(n_ct, dtype=np.float64)[:, None] + 1.0)
        + (np.arange(n_gene, dtype=np.float64)[None, :] + 1.0)
    )


def _reference_with_mad(block: np.ndarray, sids, *, slot=_PFC) -> list[dict]:
    """Three train batches whose per-feature MAD is EXACTLY ``block``.

    Values ``-block, 0, +block`` have median 0 and absolute deviations
    ``block, 0, block``, whose median is ``block``. So the expected MAD is known in
    closed form and can be compared position by position rather than approximately.
    """
    return [
        _batch([sid], sign * block, slot=slot)
        for sid, sign in zip(sids, (-1.0, 0.0, 1.0))
    ]


def _args(tmp_out: Path, **overrides):
    """Args from the driver's OWN parser, so a new dest cannot go missing by hand."""
    settings = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "fold": 0,
        "canonical_dir": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "device": "cpu",
        "out_dir": str(tmp_out),
        "metadata_path": "/fake",
        "n_resilient": 1,
        "n_vulnerable": 1,
        "max_steps": 2,
        "top_k": 3,
        "no_compile": True,
    }
    settings.update(overrides)
    return args_for(mod, **settings)


def _install_main_fakes(monkeypatch, *, dm, capture=None, activation=None):
    """Fake everything main() drives that needs a GPU, a checkpoint or a model.

    Returns the loaded-model stub so a caller can assert on what the driver did to it.
    """
    model = _FakeModel()
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (model, dm, None),
    )
    monkeypatch.setattr(mod, "DeterministicPredictionHead", _FakeHead)
    monkeypatch.setattr(mod, "git_sha", lambda p: "fakesha")

    def _fake_run_batched(model, subject_batches, regime_map, device, args, mad_spec=None):
        if capture is not None:
            capture["mad_spec"] = mad_spec
            capture["order"] = [sid for sid, _ in subject_batches]
        # The key is always present, as the real runner always emits it, so a summary
        # field reading it is exercised rather than defaulted away.
        return {
            "results": [], "__elapsed_min__": 0.0, "__deltas__": [],
            "__lambda_activation__": activation,
        }

    monkeypatch.setattr(mod, "_run_batched", _fake_run_batched)
    return model


# --------------------------------------------------------------------------- #
# The flag itself
# --------------------------------------------------------------------------- #
def test_the_default_distance_is_the_deployed_squared_L2():
    """Every deployed counterfactual number is measured under l2sq, so the flag's
    default is the only value that keeps them reproducible from an unadorned command."""
    args = mod.build_parser().parse_args([])
    assert args.distance == "l2sq"
    assert mod.build_parser().parse_args(["--distance", "mad_l1"]).distance == "mad_l1"


def test_mad_l1_under_per_subject_is_REFUSED_rather_than_silently_squared_L2(tmp_path):
    """THE DEFECT THIS NAMES: the legacy single-subject solver minimises the squared L2
    only. Wiring nothing there leaves ``--per-subject --distance mad_l1`` producing
    squared-L2 counterfactuals in an output directory labelled mad_l1, which is
    unrecoverable after the fact."""
    with pytest.raises(ValueError, match="per-subject"):
        mod.main(_args(tmp_path, distance="mad_l1", per_subject=True))


# --------------------------------------------------------------------------- #
# The MAD reference: feature order, subjects, slot
# --------------------------------------------------------------------------- #
def _mad_spec_for(monkeypatch, *, train_batches, train_ids, slot=_PFC,
                  searched=(), tmp_out="/tmp/unused", fold=0):
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": list(train_ids)} for _ in range(5)]},
    )
    dm = _FakeDataModule(train_batches=train_batches)
    return mod._fold_train_mad(
        _args(Path(tmp_out), fold=fold, distance="mad_l1"),
        dm, region_slot=slot, searched_subject_ids=list(searched),
    ), dm


def test_a_transposed_reference_is_caught(monkeypatch):
    """THE LOAD-BEARING GUARD, and the failure it names is silent by construction.

    The search optimises ``region_pseudobulk[:, slot, :, :]`` flattened in C order, so
    cell type c owns ``[c * n_gene, (c + 1) * n_gene)``. A reference flattened from the
    transpose has the SAME LENGTH and the SAME MULTISET of values, so no shape check, no
    finite check and no summary statistic can see the difference. Every feature simply
    gets another feature's price, the search converges, and the artifact is meaningless.

    The reference block here has all-distinct, asymmetric entries and a MAD that is known
    in closed form, so the assertion is position by position against
    ``block.reshape(-1)``: the transposed build produces ``block.T.reshape(-1)``, a
    permutation of the same numbers, and fails.
    """
    n_ct, n_gene = 3, 5
    block = _distinct_block(n_ct, n_gene)
    sids = ["t0", "t1", "t2"]
    spec, _ = _mad_spec_for(
        monkeypatch,
        train_batches=_reference_with_mad(block, sids),
        train_ids=sids,
    )

    assert spec.mad.shape == (n_ct * n_gene,)
    # Position by position, in the search's own flatten.
    assert spec.mad.tolist() == pytest.approx(block.reshape(-1).tolist())
    # And explicitly NOT the transpose, which carries the same values in another order.
    assert spec.mad.tolist() != pytest.approx(block.T.reshape(-1).tolist())
    # Cell type c's block really is contiguous at [c * n_gene, (c + 1) * n_gene).
    for c in range(n_ct):
        assert spec.mad[c * n_gene:(c + 1) * n_gene].tolist() == pytest.approx(
            block[c].tolist()
        )


def test_a_feature_with_no_observed_dispersion_is_excluded_not_priced(monkeypatch):
    """A zero-MAD feature has no empirical scale to price a move in. Excluding it is the
    mechanism under test; flooring it would make the floor a free parameter setting how
    cheap the sparsest genes are."""
    n_ct, n_gene = 3, 5
    block = _distinct_block(n_ct, n_gene)
    block[1, 2] = 0.0  # one feature constant across the reference subjects
    sids = ["t0", "t1", "t2"]
    spec, _ = _mad_spec_for(
        monkeypatch,
        train_batches=_reference_with_mad(block, sids),
        train_ids=sids,
    )

    flat_idx = 1 * n_gene + 2
    assert spec.perturbable.dtype == np.bool_
    assert not spec.perturbable[flat_idx]
    assert int(spec.perturbable.sum()) == n_ct * n_gene - 1
    assert spec.mad[flat_idx] == 0.0


def test_the_reference_is_the_folds_TRAIN_subjects_and_carries_their_values(monkeypatch):
    """Wachter takes the MAD over the training set, and this driver already has that
    seam (the FiLM age statistics read the same ``splits["folds"][fold]["train"]``).

    Asserted against the SPLIT: the ids the split names are what must define the
    reference, both in count and in the value they imply, which is known here in closed
    form. The two complementary directions have their own tests: a searched subject
    reaching the reference is refused below, and the end-to-end mad_l1 test pins that the
    searched subjects' own values never enter the MAD the search receives.
    """
    n_ct, n_gene = 2, 4
    block = _distinct_block(n_ct, n_gene)
    train_ids = ["train_a", "train_b", "train_c"]
    spec, dm = _mad_spec_for(
        monkeypatch,
        train_batches=_reference_with_mad(block, train_ids),
        train_ids=train_ids,
        searched=["cf_0", "cf_1"],
    )
    assert dm.train_dataloader_calls == 1
    assert spec.n_reference_subjects == len(train_ids)
    assert spec.mad.tolist() == pytest.approx(block.reshape(-1).tolist())


def test_a_searched_subject_inside_the_reference_is_REFUSED(monkeypatch):
    """A subject in both sets would set the price of moving its own value. Refused
    rather than dropped: dropping it would change the reference population without
    changing anything the artifact records about it."""
    n_ct, n_gene = 2, 4
    block = _distinct_block(n_ct, n_gene)
    ids = ["train_a", "cf_0", "train_c"]
    with pytest.raises(ValueError, match="both in the MAD reference"):
        _mad_spec_for(
            monkeypatch,
            train_batches=_reference_with_mad(block, ids),
            train_ids=ids,
            searched=["cf_0"],
        )


def test_a_loader_yielding_a_non_TRAIN_subject_is_REFUSED(monkeypatch):
    """The reference is named for the fold's train split, so the loader is checked
    against that split rather than trusted to be wired to it."""
    n_ct, n_gene = 2, 4
    block = _distinct_block(n_ct, n_gene)
    with pytest.raises(ValueError, match="not in fold 0's train split"):
        _mad_spec_for(
            monkeypatch,
            train_batches=_reference_with_mad(block, ["train_a", "stranger", "train_c"]),
            train_ids=["train_a", "train_c"],
        )


def test_the_reference_is_read_from_the_slot_the_search_perturbs(monkeypatch):
    """The reference is ONE region slot's block. Reading a different slot returns the
    zeros the other slots hold for a PFC-only subject, which is an all-zero MAD rather
    than a wrong-but-plausible one, so this also pins which slot was read."""
    n_ct, n_gene = 2, 4
    block = _distinct_block(n_ct, n_gene)
    sids = ["t0", "t1", "t2"]
    batches = _reference_with_mad(block, sids, slot=2)

    spec, _ = _mad_spec_for(
        monkeypatch, train_batches=batches, train_ids=sids, slot=2,
    )
    assert spec.region_slot == 2
    assert spec.mad.tolist() == pytest.approx(block.reshape(-1).tolist())

    with pytest.raises(ValueError, match="every feature has zero MAD"):
        _mad_spec_for(monkeypatch, train_batches=batches, train_ids=sids, slot=_PFC)


# --------------------------------------------------------------------------- #
# What reaches the solver
# --------------------------------------------------------------------------- #
def _capture_solver_kwargs(monkeypatch, args, *, mad_spec=None, n_ct=2, n_gene=3):
    """Drive the REAL ``_run_batched`` with stubbed closures and a stubbed solver."""
    seen: dict = {}

    def _fake_search(f_and_grad_batch, x_init, target_y, **kwargs):
        seen.update(kwargs)
        seen["n_features"] = int(np.asarray(x_init).shape[1])
        return []

    monkeypatch.setattr(mod, "find_counterfactual_mode_a_adaptive_batch", _fake_search)

    def _fake_closure(model, merged, device, region_slot=_PFC):
        n_features = n_ct * n_gene

        def f_and_grad_batch(X):
            B = np.asarray(X).shape[0]
            # A UNIT gradient, not a zero one. A model whose gradient vanishes at x_init
            # has no direction to move in at any λ, which the mad_l1 activation gate
            # refuses by design, so a zero placeholder would make these tests exercise
            # that refusal instead of the weights reaching the solver.
            return np.zeros(B), np.ones((B, n_features))

        return f_and_grad_batch, n_features, (n_ct, n_gene)

    monkeypatch.setattr(mod, "_build_batched_pfc_only_closure", _fake_closure)

    subject_batches = [
        ("S1", _batch(["S1"], np.zeros((n_ct, n_gene)))),
        ("S2", _batch(["S2"], np.zeros((n_ct, n_gene)))),
    ]
    out = mod._run_batched(
        _FakeModel(), subject_batches, {"S1": "resilient", "S2": "vulnerable"},
        "cpu", args, mad_spec=mad_spec,
    )
    return seen, out


def test_the_default_path_reaches_the_solver_with_l2sq_and_NO_weights(monkeypatch, tmp_path):
    """INERTNESS. ``mad`` and ``perturbable`` are passed as None EXPLICITLY, not
    omitted, so the deployed path is a fully specified call that cannot inherit a
    weighting."""
    seen, _ = _capture_solver_kwargs(monkeypatch, _args(tmp_path))
    assert seen["distance"] == "l2sq"
    assert seen["mad"] is None
    assert seen["perturbable"] is None


def test_mad_l1_reaches_the_solver_with_full_length_weights(monkeypatch, tmp_path):
    """The weights must span the WHOLE optimised vector, one price per feature of the
    flattened ``(n_cell_type, n_gene)`` block, in a bool mask of the same length."""
    n_ct, n_gene = 31, 4785
    mad = np.abs(np.random.default_rng(0).normal(size=n_ct * n_gene)) + 1e-3
    perturbable = mad > 0.0
    spec = mod._MadSpec(mad, perturbable, _PFC, 400)

    seen, _ = _capture_solver_kwargs(
        monkeypatch, _args(tmp_path, distance="mad_l1"),
        mad_spec=spec, n_ct=n_ct, n_gene=n_gene,
    )
    assert seen["distance"] == "mad_l1"
    assert seen["mad"] is not None
    assert seen["mad"].shape == (148335,)
    assert seen["perturbable"].shape == (148335,)
    assert seen["perturbable"].dtype == np.bool_
    # The weights span exactly the vector the search optimises.
    assert seen["n_features"] == seen["mad"].shape[0]


def test_a_reference_built_for_ANOTHER_SLOT_is_refused(monkeypatch, tmp_path):
    """THE DEFECT THIS NAMES: the caller resolves the perturbed slot from ONE subject's
    batch and the runner from the MERGED batch. If those ever disagree, every feature is
    priced in another slot's dispersion and the run completes normally."""
    n_ct, n_gene = 2, 3
    spec = mod._MadSpec(
        np.ones(n_ct * n_gene), np.ones(n_ct * n_gene, dtype=bool), _PFC + 3, 400,
    )
    with pytest.raises(ValueError, match="another slot's dispersion"):
        _capture_solver_kwargs(
            monkeypatch, _args(tmp_path, distance="mad_l1"),
            mad_spec=spec, n_ct=n_ct, n_gene=n_gene,
        )


def test_mad_l1_with_NO_reference_is_refused(monkeypatch, tmp_path):
    """Falling through to the solver's own default would run a squared-L2 search under a
    mad_l1 label, which is the one outcome no downstream reader could detect."""
    with pytest.raises(ValueError, match="no MAD reference"):
        _capture_solver_kwargs(monkeypatch, _args(tmp_path, distance="mad_l1"))


# --------------------------------------------------------------------------- #
# The run-identity gate
# --------------------------------------------------------------------------- #
def test_the_distance_is_part_of_the_runs_identity(tmp_path):
    args = _args(tmp_path)
    assert mod._run_identity(args, None)["distance"] == "l2sq"
    args.distance = "mad_l1"
    assert mod._run_identity(args, None)["distance"] == "mad_l1"


def test_a_mad_l1_run_is_REFUSED_in_an_l2sq_directory(tmp_path):
    """Drives the real gate, not the identity dict: the dict being right is worth
    nothing if the gate never reads that key. The two summaries are structurally
    identical and the filename carries only the fold, so the sidecar ``.npz`` from one
    would be read as the other's."""
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"distance": "l2sq", "cohort": "rosmap"})
    )
    args = _args(tmp_path, distance="mad_l1")
    with pytest.raises(ValueError, match="distance"):
        mod._assert_out_dir_matches_run(tmp_path, mod._run_identity(args, None))


def test_an_l2sq_run_is_REFUSED_in_a_mad_l1_directory(tmp_path):
    """The gate has to hold in BOTH directions, or the deployed arm can overwrite the
    diagnostic arm it exists to be compared against."""
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"distance": "mad_l1", "cohort": "rosmap"})
    )
    args = _args(tmp_path, distance="l2sq")
    with pytest.raises(ValueError, match="distance"):
        mod._assert_out_dir_matches_run(tmp_path, mod._run_identity(args, None))


def test_a_mad_l1_run_is_REFUSED_by_a_summary_that_PREDATES_the_flag(tmp_path):
    """Absence is the real shape on disk: none of the deployed counterfactual summaries
    carries ``distance``, so the gate's "absent key means no opinion" rule would let a
    mad_l1 run overwrite a deployed squared-L2 arm. Absence PROVES l2sq here, because
    the pre-flag call sites left both solvers at their ``distance="l2sq"`` default."""
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"cohort": "rosmap", "target_mode": "relative"})
    )
    args = _args(tmp_path, distance="mad_l1")
    with pytest.raises(ValueError, match="distance"):
        mod._assert_out_dir_matches_run(tmp_path, mod._run_identity(args, None))


def test_an_l2sq_rerun_into_a_pre_flag_directory_is_still_ALLOWED(tmp_path):
    """The absent-key default must not block reproducing the deployed arm itself."""
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"cohort": "rosmap", "target_mode": "relative"})
    )
    mod._assert_out_dir_matches_run(
        tmp_path, mod._run_identity(_args(tmp_path), None),
    )


# --------------------------------------------------------------------------- #
# Provenance in the emitted summary
# --------------------------------------------------------------------------- #
_PROVENANCE_KEYS = (
    "distance", "n_features_perturbable", "n_features_excluded_zero_mad",
    "mad_reference",
)


def _run_main(monkeypatch, tmp_path, *, distance, train_block=None, capture=None,
              activation=None):
    monkeypatch.chdir(_WORKTREE_ROOT)
    n_ct, n_gene = 3, 5
    cf_ids = ["cf_0", "cf_1"]
    train_ids = ["train_a", "train_b", "train_c"]
    val_batches = [
        _batch([sid], np.full((n_ct, n_gene), 0.5, dtype=np.float64)) for sid in cf_ids
    ]
    block = _distinct_block(n_ct, n_gene) if train_block is None else train_block
    dm = _FakeDataModule(
        val_batches=val_batches,
        train_batches=_reference_with_mad(block, train_ids),
    )
    model = _install_main_fakes(monkeypatch, dm=dm, capture=capture, activation=activation)
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": list(train_ids)} for _ in range(5)]},
    )
    monkeypatch.setattr(
        mod.pd, "read_csv",
        lambda path: pd.DataFrame({"subject_id": cf_ids, "residual": [1.0, -1.0]}),
    )
    rc = mod.main(_args(tmp_path, distance=distance))
    assert rc == 0
    if capture is not None:
        capture["model"] = model
    return json.loads((tmp_path / "counterfactuals_fold0.json").read_text()), dm


def test_the_loaded_model_is_FROZEN_before_the_search_runs(monkeypatch, tmp_path):
    """The search differentiates w.r.t. the INPUT, and the model is never updated.

    But the closure calls plain ``.backward()``, which prunes nothing, so without an
    explicit freeze every one of ~21000 steps computes and accumulates a ``.grad`` for
    every parameter and discards it. The two sibling gradient producers already freeze
    (see ``test_gradient_parameter_freeze.py``); this driver is the third and was the
    one left out.

    Asserted on the LOADED model rather than on a source pattern, and asserted to be
    exactly one call with False: a freeze applied twice, or applied with True, or applied
    after the closure is built would all satisfy a looser check while leaving the first
    forward saving what the freeze exists to drop.
    """
    capture: dict = {}
    _run_main(monkeypatch, tmp_path, distance="l2sq", capture=capture)

    assert capture["model"].requires_grad_calls == [False]


def test_all_four_provenance_keys_are_PRESENT_and_null_on_the_l2sq_path(
    monkeypatch, tmp_path,
):
    """A missing key and a null key must mean different things: missing says the
    artifact predates the field, null says the run recorded that it does not apply. A
    consumer cannot recover the excluded count from the delta array, because an excluded
    feature and a feature the search declined to move both read as exactly 0.0 there."""
    summary, dm = _run_main(monkeypatch, tmp_path, distance="l2sq")
    for key in _PROVENANCE_KEYS:
        assert key in summary, f"{key} absent from the l2sq summary"
    assert summary["distance"] == "l2sq"
    assert summary["n_features_perturbable"] is None
    assert summary["n_features_excluded_zero_mad"] is None
    assert summary["mad_reference"] is None
    # The squared-L2 path never touches the training split.
    assert dm.train_dataloader_calls == 0
    assert "‖x - x_init‖²" in summary["loss"]


def test_all_four_provenance_keys_are_POPULATED_on_the_mad_l1_path(
    monkeypatch, tmp_path,
):
    """The counts travel WITH the number because excluding features changes the feature
    space the search ran in, so a per-cell-type score over a reduced set is not
    comparable to one over the full set."""
    n_ct, n_gene = 3, 5
    block = _distinct_block(n_ct, n_gene)
    block[0, 0] = 0.0
    block[2, 4] = 0.0
    capture: dict = {}
    summary, dm = _run_main(
        monkeypatch, tmp_path, distance="mad_l1", train_block=block, capture=capture,
    )
    assert summary["distance"] == "mad_l1"
    assert summary["n_features_perturbable"] == n_ct * n_gene - 2
    assert summary["n_features_excluded_zero_mad"] == 2
    assert summary["mad_reference"] == "fold_train_subjects"
    assert "MAD_j" in summary["loss"]
    assert dm.train_dataloader_calls == 1
    # The reference that reached the search is the one the summary describes.
    assert int(capture["mad_spec"].perturbable.sum()) == n_ct * n_gene - 2
    assert capture["mad_spec"].region_slot == _PFC
    assert capture["mad_spec"].n_reference_subjects == 3
    # The SEARCHED subjects carry a constant 0.5 block, so had either of them reached
    # the reference the MAD would no longer be the train block. The count alone cannot
    # see that (a constant addition leaves the zero-MAD features zero), so the value is
    # what pins it.
    assert capture["order"] == ["cf_0", "cf_1"]
    assert capture["mad_spec"].mad.tolist() == pytest.approx(block.reshape(-1).tolist())


# --------------------------------------------------------------------------- #
# The pre-flight activation gate
# --------------------------------------------------------------------------- #
def _drive_run_batched(monkeypatch, args, *, g_rows, mad_spec=None, n_ct=2, n_gene=2):
    """Drive the REAL ``_run_batched`` with a closure of KNOWN gradient and no solver.

    The gradient is the whole input to the gate that the run does not already hold on the
    CPU, so fixing it here is what makes the activating λ a known quantity. The solver is
    stubbed, so a test can also assert the gate fired BEFORE the multi-hour search rather
    than merely alongside it.

    Every subject starts at ``y = 0`` and the parser's own ``--target-mode relative
    --target-delta 0.5`` is left in place, so each initial residual is exactly ±0.5, which
    is the deployed setting the gate was derived for.
    """
    g_rows = np.asarray(g_rows, dtype=np.float64)
    B, n_features = g_rows.shape
    assert n_features == n_ct * n_gene, "the fixture gradient must span the whole slice"
    seen: dict = {}

    def _fake_search(f_and_grad_batch, x_init, target_y, **kwargs):
        seen["reached_the_search"] = True
        seen.update(kwargs)
        return []

    monkeypatch.setattr(mod, "find_counterfactual_mode_a_adaptive_batch", _fake_search)

    def _fake_closure(model, merged, device, region_slot=_PFC):
        def f_and_grad_batch(X):
            return np.zeros(np.asarray(X).shape[0]), g_rows.copy()

        return f_and_grad_batch, n_features, (n_ct, n_gene)

    monkeypatch.setattr(mod, "_build_batched_pfc_only_closure", _fake_closure)

    sids = [f"S{i}" for i in range(B)]
    subject_batches = [(s, _batch([s], np.zeros((n_ct, n_gene)))) for s in sids]
    regimes = {
        s: ("resilient" if i % 2 == 0 else "vulnerable") for i, s in enumerate(sids)
    }
    out = mod._run_batched(
        _FakeModel(), subject_batches, regimes, "cpu", args, mad_spec=mad_spec,
    )
    return seen, out


# The hand-computed fixture. ``mad`` and ``perturbable`` disagree at feature 3: the mask
# excludes it although its MAD is nonzero, which `mad_weights` never produces but the
# solver explicitly ALLOWS as a narrowing, and which is the only way to tell a max over
# the perturbable features from a max over all of them.
_FORMULA_MAD = np.array([0.5, 2.0, 1.0, 4.0])
_FORMULA_PERTURBABLE = np.array([True, True, True, False])
_FORMULA_G = np.array([
    [1.0, 0.2, 0.1, 100.0],   # priced (perturbable only): 0.5, 0.4, 0.1  -> max 0.5
    [0.2, 0.1, 0.05, 0.0],    # priced:                    0.1, 0.2, 0.05 -> max 0.2
    [0.0, 0.0, 0.0, 7.0],     # priced:                    0, 0, 0        -> max 0
])
_FORMULA_RESIDUAL = np.array([-0.5, 0.5, -0.5])
# λ_activate = 1 / (2 |r| max_j |g_j| MAD_j): 1/(2·0.5·0.5)=2, 1/(2·0.5·0.2)=5, 1/0=inf.
_FORMULA_EXPECTED = [2.0, 5.0, np.inf]


def _wrong_variants_on_the_fixture() -> dict[str, list[float]]:
    """Each way the expression can be got wrong, EVALUATED on the same fixture.

    Computed rather than hand-typed: a hand-typed wrong value that happened to equal the
    right one would silently turn the discrimination check below into a tautology.
    """
    g = np.abs(_FORMULA_G)
    r = np.abs(_FORMULA_RESIDUAL)
    mask = _FORMULA_PERTURBABLE
    priced = g[:, mask] * _FORMULA_MAD[mask][None, :]

    def _inv(denom):
        out = np.full(denom.shape, np.inf)
        np.divide(1.0, denom, out=out, where=denom > 0.0)
        return out.tolist()

    return {
        "min over j instead of max": _inv(2.0 * r * priced.min(axis=1)),
        "no factor of 2": _inv(r * priced.max(axis=1)),
        "1/MAD instead of MAD": _inv(
            2.0 * r * (g[:, mask] / _FORMULA_MAD[mask][None, :]).max(axis=1)
        ),
        "perturbable mask dropped": _inv(
            2.0 * r * (g * _FORMULA_MAD[None, :]).max(axis=1)
        ),
    }


def test_the_activation_lambda_matches_the_hand_computed_formula():
    """THE ALGEBRA. Everything else here is plumbing around this one expression, and it
    is an identity in the solver's own step rather than an estimate, so it is checked
    against a value computed by hand and not against a re-implementation.

    ``lr`` and the per-row clip scale appear on BOTH sides of the proximal step's
    survival test and cancel, which is why neither is an argument here. A variant that
    kept either would have to be given a value, and no value of it changes the answer.
    """
    got = mod.lambda_activation_per_subject(
        _FORMULA_G, _FORMULA_RESIDUAL, _FORMULA_MAD, _FORMULA_PERTURBABLE,
    )
    assert got.tolist() == _FORMULA_EXPECTED
    # The fixture DISCRIMINATES: every wrong variant differs from the right answer on it,
    # so the equality above can actually fail under each of them.
    for name, wrong in _wrong_variants_on_the_fixture().items():
        assert wrong != _FORMULA_EXPECTED, f"the fixture cannot detect: {name}"


def test_a_subject_no_lambda_can_move_gets_an_INFINITE_activation_rather_than_a_number():
    """A zero initial residual and an all-zero masked gradient both mean the survival
    test ``2 λ |r| |g| MAD > 1`` has a left side that is identically zero, so no λ moves
    that subject. Reporting a finite λ there would claim a rung exists that does not."""
    g = np.array([[1.0, 0.2, 0.1, 100.0], [0.0, 0.0, 0.0, 7.0]])
    zero_residual = mod.lambda_activation_per_subject(
        g, np.array([0.0, 0.5]), _FORMULA_MAD, _FORMULA_PERTURBABLE,
    )
    assert zero_residual[0] == np.inf     # residual is zero
    assert zero_residual[1] == np.inf     # gradient vanishes on every perturbable feature


def test_the_gate_REFUSES_a_ladder_that_can_move_NOTHING_before_the_search_starts(
    monkeypatch, tmp_path,
):
    """THE DEFECT THIS NAMES, and it is silent by construction: every rung of a mad_l1
    ladder whose top λ cannot clear the proximal threshold is a fixed point from its first
    step, so the run completes normally, writes a well-formed artifact, and returns
    ``x_cf == x_init`` for every subject after spending its whole evaluation budget.
    Nothing in the summary distinguishes that from a search that found no perturbation
    worth making.

    The gate must fire BEFORE the search, not merely before the write, which is what the
    ``reached_the_search`` assertion pins.
    """
    n_features = 4
    mad_spec = mod._MadSpec(np.ones(n_features), np.ones(n_features, dtype=bool), _PFC, 9)
    args = _args(tmp_path, distance="mad_l1")
    # |r| = 0.5 and |g| MAD = 1e-6, so λ_activate = 1e6 against the default λ_max of 1e3.
    with pytest.raises(ValueError) as exc:
        _drive_run_batched(
            monkeypatch, args, g_rows=np.full((2, n_features), 1e-6),
            mad_spec=mad_spec, n_ct=2, n_gene=2,
        )
    message = str(exc.value)
    assert "1e+06" in message, "the measured minimum is not in the refusal"
    assert "1000" in message, "the --lambda-max it was measured against is not in it"
    assert "x_cf == x_init" in message
    assert "--lambda-max" in message


def test_the_refusal_names_the_CAUSE_and_does_not_advise_raising_lambda_max_past_inf(
    monkeypatch, tmp_path,
):
    """A vanished gradient and a ladder that stops too low are both refused, and they
    need OPPOSITE advice. Telling an operator to raise ``--lambda-max`` above an infinite
    minimum costs a second failed run of the same length as the first."""
    n_features = 4
    mad_spec = mod._MadSpec(np.ones(n_features), np.ones(n_features, dtype=bool), _PFC, 9)
    with pytest.raises(ValueError) as exc:
        _drive_run_batched(
            monkeypatch, _args(tmp_path, distance="mad_l1"),
            g_rows=np.zeros((2, n_features)), mad_spec=mad_spec, n_ct=2, n_gene=2,
        )
    message = str(exc.value)
    assert "No --lambda-max helps" in message
    assert "masked gradient" in message
    assert "Raise --lambda-max above inf" not in message


def test_the_gate_PASSES_and_only_WARNS_when_SOME_subjects_activate(
    monkeypatch, tmp_path, caplog,
):
    """A partially inert run is still interpretable, so it must not be refused. It does
    change what the per-subject aggregate is over, because an inert subject contributes an
    exact structural zero rather than a searched result, so it must not be silent either.
    """
    n_features = 4
    mad_spec = mod._MadSpec(np.ones(n_features), np.ones(n_features, dtype=bool), _PFC, 9)
    g_rows = np.array([
        [1.0, 0.0, 0.0, 0.0],      # λ_activate = 1/(2·0.5·1) = 1, well inside the ladder
        [1e-6, 0.0, 0.0, 0.0],     # λ_activate = 1e6, outside it
    ])
    with caplog.at_level(logging.WARNING):
        seen, out = _drive_run_batched(
            monkeypatch, _args(tmp_path, distance="mad_l1"),
            g_rows=g_rows, mad_spec=mad_spec, n_ct=2, n_gene=2,
        )
    assert seen["reached_the_search"] is True
    activation = out["__lambda_activation__"]
    assert activation.per_subject.tolist() == [1.0, 1e6]
    assert activation.n_inert == 1
    assert "1 of 2" in caplog.text
    assert "structural zero" in caplog.text


def test_the_gate_is_INERT_on_the_l2sq_path(monkeypatch, tmp_path):
    """The squared-L2 step has no threshold to clear, so a gradient this small still
    moves the iterate at every λ and refusing it would block the deployed arm. The
    gradient here is the SAME one the mad_l1 gate refuses above, so this pins the gate's
    scope rather than merely observing that l2sq happens to pass."""
    seen, out = _drive_run_batched(
        monkeypatch, _args(tmp_path, distance="l2sq"),
        g_rows=np.full((2, 4), 1e-6), mad_spec=None, n_ct=2, n_gene=2,
    )
    assert seen["reached_the_search"] is True
    assert seen["distance"] == "l2sq"
    assert out["__lambda_activation__"] is None


_ACTIVATION_KEYS = (
    "lambda_activate_per_subject", "lambda_activate_min", "lambda_activate_n_inert",
)


def test_the_three_activation_keys_are_PRESENT_and_null_on_the_l2sq_path(
    monkeypatch, tmp_path,
):
    """Same rule the four distance fields follow: a missing key says the artifact
    predates the field, a null key says the run recorded that it does not apply. This
    pins that ``main`` EMITS all three; that the l2sq path is what produces the null is
    pinned by the real-runner test above."""
    summary, _ = _run_main(monkeypatch, tmp_path, distance="l2sq")
    for key in _ACTIVATION_KEYS:
        assert key in summary, f"{key} absent from the l2sq summary"
        assert summary[key] is None


def _no_constants(token):
    raise AssertionError(f"the summary carries the non-JSON token {token!r}")


def test_the_summary_records_the_activation_and_an_INERT_subject_reads_as_null(
    monkeypatch, tmp_path,
):
    """A reader needs the per-subject λ even when the run proceeds: it is the only record
    of how much of the ladder the search could use, and the minimum is what a follow-up
    would have to raise ``--lambda-max`` past.

    ``inf`` is written as null rather than as a number: ``json.dumps`` would emit the bare
    token ``Infinity``, which is outside the JSON grammar, and any finite stand-in would
    claim a rung that does not exist.
    """
    activation = mod._LambdaActivation(np.array([2.0, np.inf]), 1)
    summary, _ = _run_main(
        monkeypatch, tmp_path, distance="mad_l1", activation=activation,
    )
    assert summary["lambda_activate_per_subject"] == [2.0, None]
    assert summary["lambda_activate_min"] == 2.0
    assert summary["lambda_activate_n_inert"] == 1
    # Written to disk and read back through a STRICT parser, so the null is a real null
    # rather than a token that only Python's permissive reader accepts.
    reread = json.loads(
        (tmp_path / "counterfactuals_fold0.json").read_text(),
        parse_constant=_no_constants,
    )
    assert reread["lambda_activate_per_subject"] == [2.0, None]
