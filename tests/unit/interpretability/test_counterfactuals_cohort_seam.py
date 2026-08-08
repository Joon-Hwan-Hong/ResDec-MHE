"""Tests for the --cohort/--region seam on run_counterfactuals.py.

The seam lets the deployed counterfactual search run on either ROSMAP (default,
byte unchanged) or a SEA-AD region (``--cohort seaad --region <R>``, per-donor
batches from ``build_seaad_region_batch``). These tests prove:

  * ``--cohort`` defaults to ``rosmap`` (the deployed path is the default).
  * ``--cohort seaad`` with no ``--region`` raises a clear error (before any load).
  * ``_seaad_val_batches`` sources ONE batch PER donor from
    ``build_seaad_region_batch`` (``donors=[donor]``) for the requested region,
    keeping each batch single-subject (the ``dm.batch_size=1`` contract).
  * the seaad branch in ``main()`` uses those per-donor batches and does NOT touch
    ``dm.val_dataloader()``. Its subject SELECTION, from the SEA-AD residual CSV, has
    its own file (``test_cf_seaad_selection.py``); here the CSV is only present so the
    branch reaches the batch provider.
  * the rosmap (default) branch reads the residual CSV, uses ``dm.val_dataloader()``,
    and never calls ``build_seaad_region_batch`` (the deployed path is untouched).

They are deliberately GPU-free and run NO real model / counterfactual search: the
checkpoint load, the model, the batched search, the residual CSV, the cohort build,
the splits / age-stats, and the batch provider are all monkeypatched to lightweight
fakes.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT  # noqa: F401
from tests.support.driver_args import args_for

from scripts.resdec_mhe.interpretability import run_counterfactuals as mod


# --------------------------------------------------------------------------- #
# Lightweight fakes (no GPU, no real model / search)
# --------------------------------------------------------------------------- #
class _FakeHead:
    """Stands in for DeterministicPredictionHead so the head-type assert passes."""


class _FakeModel:
    """Minimal model whose ``.encoder.prediction_head`` satisfies the assert."""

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
    """dm stub whose ``val_dataloader`` is a spy so we can assert whether it is
    used (rosmap) or NOT used (seaad). ``batch_size`` is settable (main sets 1)."""

    def __init__(self, batches):
        self._batches = batches
        self.batch_size = None
        self.val_dataloader_calls = 0

    def val_dataloader(self):
        self.val_dataloader_calls += 1
        return list(self._batches)


class _FakeCohort:
    """SeaadCohort stub — ``from_config`` records the region, ``outcome`` returns
    the donor roster (a pandas Series whose index is the sorted donors)."""

    last_region = None
    _roster = ["dMTG1", "dMTG2", "dMTG3"]

    def __init__(self, region):
        self.region = region

    @classmethod
    def from_config(cls, config_path, *, region):
        cls.last_region = region
        return cls(region)

    def outcome(self, name):
        return pd.Series([0.0] * len(self._roster), index=list(self._roster))


@pytest.fixture(autouse=True)
def _no_cf_env(monkeypatch):
    """Every parser default here reads a ``CF_*`` environment variable, so an operator
    shell carrying one silently changes what these tests exercise. Verified: with
    ``CF_INPUT_SHUFFLE=gene_axis`` exported, the observed-arm tests run a FLOOR arm and
    the default-value assertions fail for a reason that has nothing to do with the code.
    """
    for name in [k for k in os.environ if k.startswith("CF_")]:
        monkeypatch.delenv(name, raising=False)


def _fake_batch(subject_ids=("donor_0",), n_ct=31, n_genes=8):
    """A minimal single-subject batch dict the CF main() consumes.

    Carries ``region_pseudobulk`` because ``_shape_summary`` (called after the
    search) reads its shape."""
    n = len(subject_ids)
    return {
        "subject_ids": list(subject_ids),
        "pseudobulk": torch.zeros(n, n_ct, n_genes),
        "region_pseudobulk": torch.zeros(n, 6, n_ct, n_genes),
        "region_mask": torch.zeros(n, 6, dtype=torch.bool),
    }


def _args(tmp_out: Path, **overrides) -> argparse.Namespace:
    """A Namespace with every field main() reads; defaults drive the rosmap path.

    Seeded from the REAL parser rather than listed by hand, so a field added to the
    producer arrives here with its production default instead of turning every test in
    this file into an ``AttributeError`` the moment the flag lands.

    The derivation runs through the shared ``args_for`` rather than being spelled out
    here, so an override naming a dest the parser does not declare raises instead of
    setting an attribute nothing reads.
    """
    base = dict(
        config="configs/resdec_mhe/canonical.yaml",
        fold=0,
        canonical_dir="outputs/canonical/p5_canonical_seed42",
        splits_path="outputs/splits.json",
        residual_csv="outputs/canonical/interpretability/residual_per_subject.csv",
        seaad_residual_csv=None,
        device="cpu",
        out_dir=str(tmp_out),
        metadata_path="/fake",
        precomputed_dir=None,
        n_resilient=10,
        n_vulnerable=10,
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
        no_compile=True,  # skip torch.compile in tests
        per_subject=False,  # batched path (mocked)
        on_gpu=False,
        record_trajectory=False,
        cohort="rosmap",
        region=None,
    )
    base.update(overrides)
    return args_for(mod, **base)


def test_the_fixture_supplies_every_attribute_main_actually_reads(tmp_path):
    """THE DEFECT THIS NAMES: ``main`` reading an ``args`` attribute that neither the
    parser nor this fixture supplies, which surfaces as an AttributeError in every test
    here rather than as a clear failure.

    Asserting the fixture is a superset of the PARSER would be vacuous, since ``_args``
    is now built from the parser and only updated; that assertion is true by
    construction for any future parser. So the demand side is read instead: every
    ``args.<attr>`` in ``main``'s source must exist on the fixture.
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
    assert read, "main() reads no args attributes; the scan is looking at the wrong node"
    missing = read - set(vars(_args(tmp_path)))
    assert not missing, f"main() reads args.{sorted(missing)} which the fixture lacks"


def _install_main_fakes(monkeypatch, *, dm):
    """Fake the heavy machinery main() drives (ckpt / model-load / head assert /
    batched search / provenance) so no GPU or real model is needed."""
    monkeypatch.setattr(mod, "pick_max_r2_ckpt", lambda p: Path("/fake/best.ckpt"))
    monkeypatch.setattr(
        mod, "load_fold_model_and_val_batches",
        lambda *a, **k: (_FakeModel(), dm, None),
    )
    monkeypatch.setattr(mod, "DeterministicPredictionHead", _FakeHead)
    monkeypatch.setattr(
        mod, "_run_batched",
        lambda *a, **k: {"results": [], "__elapsed_min__": 0.0},
    )
    monkeypatch.setattr(mod, "git_sha", lambda p: "fakesha")


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_cohort_defaults_to_rosmap():
    """The parser default for --cohort is 'rosmap'; no cohort arg -> 'rosmap'."""
    parser = mod.build_parser()
    args = parser.parse_args([])
    assert args.cohort == "rosmap"
    assert args.region is None


def test_seaad_requires_region(tmp_path):
    """cohort=seaad with region=None raises a clear ValueError (before any load)."""
    args = _args(tmp_path, cohort="seaad", region=None)
    with pytest.raises(ValueError, match="region"):
        mod.main(args)


def test_seaad_val_batches_one_per_requested_donor(monkeypatch, tmp_path):
    """_seaad_val_batches builds ONE batch per REQUESTED donor (donors=[donor]) for the
    requested region, passing the ROSMAP fold-train age stats through each call.

    ``cohort`` and ``donors`` are required: the caller has already built the cohort for
    the selection and only the selected donors are worth loading."""
    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )

    provider_calls: list[dict] = []

    def _fake_provider(region, cohort, **kwargs):
        provider_calls.append({"region": region, "cohort": cohort, "kwargs": kwargs})
        return _fake_batch(subject_ids=kwargs["donors"])

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    args = _args(tmp_path, cohort="seaad", region="MTG")
    cfg = SimpleNamespace(data=SimpleNamespace(metadata_path="/fake"))
    cohort = _FakeCohort("MTG")
    selected = ["dMTG3", "dMTG1"]
    batches = mod._seaad_val_batches(
        args, cfg, fold=0, cohort=cohort, donors=selected,
    )

    # One provider call per REQUESTED donor, in the order asked for, each donors=[donor].
    assert len(batches) == len(selected)
    assert [c["region"] for c in provider_calls] == ["MTG"] * len(selected)
    assert [c["kwargs"]["donors"] for c in provider_calls] == [["dMTG3"], ["dMTG1"]]
    assert all(c["cohort"] is cohort for c in provider_calls)
    # Faithful FiLM metadata age stats were sourced and passed through every call.
    assert all(c["kwargs"]["age_mean"] == 70.0 for c in provider_calls)
    assert all(c["kwargs"]["age_std"] == 5.0 for c in provider_calls)


def test_seaad_main_uses_per_donor_batches_not_val_dataloader(monkeypatch, tmp_path):
    """cohort=seaad main() sources one batch PER SELECTED donor from
    build_seaad_region_batch and never calls dm.val_dataloader()."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _FakeDataModule([_fake_batch()])
    _install_main_fakes(monkeypatch, dm=dm)

    monkeypatch.setattr(
        mod, "load_splits",
        lambda p: {"folds": [{"train": ["s1", "s2"]}] * 5, "holdout_test": []},
    )
    monkeypatch.setattr(
        mod, "compute_age_stats_from_training", lambda csv, ids: (70.0, 5.0)
    )
    monkeypatch.setattr(mod, "SeaadCohort", _FakeCohort)

    # Residuals ranking dMTG3 highest and dMTG1 lowest, so with one donor per end the
    # selection is unambiguous. The ranking itself is tested in test_cf_seaad_selection.
    residual_csv = tmp_path / "residual_per_subject.csv"
    pd.DataFrame(
        {
            "subject_id": list(_FakeCohort._roster),
            "target": [0.0, 0.0, 0.0],
            "prediction": [1.0, 0.0, -1.0],
            "residual": [-1.0, 0.0, 1.0],
        }
    ).to_csv(residual_csv, index=False)

    provider_calls: list[list[str]] = []

    def _fake_provider(region, cohort, **kwargs):
        provider_calls.append(kwargs["donors"])
        return _fake_batch(subject_ids=kwargs["donors"])

    monkeypatch.setattr(mod, "build_seaad_region_batch", _fake_provider)

    rc = mod.main(
        _args(
            tmp_path, cohort="seaad", region="MTG",
            seaad_residual_csv=str(residual_csv), n_resilient=1, n_vulnerable=1,
        )
    )

    assert rc == 0
    # One provider call per selected donor; the ROSMAP val dataloader was never touched.
    assert provider_calls == [["dMTG3"], ["dMTG1"]]
    assert dm.val_dataloader_calls == 0
    # The per-fold JSON was still written.
    assert (tmp_path / "counterfactuals_fold0.json").is_file()


def _real_batch(sid: str, slots: tuple[int, ...], seed: int, n_ct=4, n_genes=7) -> dict:
    """A single-donor batch with NONZERO data in ``slots``, so a shuffle is detectable.

    ``_fake_batch``'s zeros cannot express any of this: permuting zeros gives zeros and a
    marginal-matched draw of a constant is that constant, so every assertion below would
    hold whether the shuffle ran or not.
    """
    rng = np.random.default_rng(seed)
    pb = torch.as_tensor(rng.normal(size=(1, n_ct, n_genes)), dtype=torch.float32)
    rpb = torch.zeros(1, 6, n_ct, n_genes)
    mask = torch.zeros(1, 6, dtype=torch.bool)
    for s in slots:
        rpb[0, s] = torch.as_tensor(
            rng.normal(size=(n_ct, n_genes)), dtype=torch.float32,
        )
        mask[0, s] = True
    return {
        "subject_ids": [sid],
        "pseudobulk": pb,
        "region_pseudobulk": rpb,
        "region_mask": mask,
    }


def test_main_really_runs_the_floor_arm_end_to_end(monkeypatch, tmp_path):
    """THE DEFECTS THIS NAMES, all three verified to survive the AST-only guards in
    test_cf_structural_floor_seam.py: hardcoding ``shuffle_stamps("none")`` so a floor
    summary claims to be observed; stamping an EMPTY ``region_slot_support``; and
    deriving the arm directory into a dead variable while the write still uses the
    observed one. Each keeps the syntactic node the AST tests match, so each stays green
    there while producing a floor run that reads as a result.

    Only driving ``main`` can see any of them, which is why this lives beside the fakes
    rather than in the seam file.
    """
    monkeypatch.chdir(_WORKTREE_ROOT)
    observed = [
        _real_batch("donor_0", (0, 2), seed=1),
        _real_batch("donor_1", (0, 2), seed=2),
        _real_batch("donor_2", (0, 2), seed=3),
    ]
    dm = _FakeDataModule([{k: v for k, v in b.items()} for b in observed])
    _install_main_fakes(monkeypatch, dm=dm)

    seen: dict[str, list] = {}

    def _capture(model, subject_batches, regime_map, device, args, mad_spec=None):
        seen["batches"] = subject_batches
        seen["mad_spec"] = mad_spec
        return {"results": [], "__elapsed_min__": 0.0}

    monkeypatch.setattr(mod, "_run_batched", _capture)
    monkeypatch.setattr(
        mod.pd, "read_csv",
        lambda path: pd.DataFrame(
            {"subject_id": ["donor_0", "donor_1", "donor_2"],
             "residual": [1.0, 0.0, -1.0]},
        ),
    )

    rc = mod.main(
        _args(
            tmp_path / "cf", cohort="rosmap", input_shuffle="gene_axis",
            n_resilient=2, n_vulnerable=1,
        )
    )
    assert rc == 0

    # (a) the arm landed in the SIBLING directory, and the observed one was never made.
    arm = tmp_path / "cf_shuffle_gene_axis"
    assert (arm / "counterfactuals_fold0.json").is_file()
    assert not (tmp_path / "cf" / "counterfactuals_fold0.json").exists()

    # (b) the summary identifies itself as the floor arm it is.
    summary = json.loads((arm / "counterfactuals_fold0.json").read_text())
    assert summary["input_shuffle"] == "gene_axis"
    assert summary["shuffle_seed_rule"]
    assert summary["region_shuffle_scheme"] == mod.CF_REGION_SHUFFLE_SCHEME
    assert summary["shuffled_inputs"] == list(mod.CF_SHUFFLED_INPUTS)
    assert summary["region_slot_perturbed"] == 0

    # (c) the support counts are the real ones, not an empty stamp.
    assert summary["region_slot_support"] == [
        {"region_slot": 0, "n_donors": 3}, {"region_slot": 2, "n_donors": 3},
    ]

    # (d) the batches the SEARCH received are shuffled, in every active slot.
    by_sid = {sid: b for sid, b in seen["batches"]}
    assert set(by_sid) == {"donor_0", "donor_1", "donor_2"}
    for src in observed:
        got = by_sid[src["subject_ids"][0]]
        for slot in (0, 2):
            assert not torch.equal(
                got["region_pseudobulk"][0, slot], src["region_pseudobulk"][0, slot],
            ), f"slot {slot} reached the search unshuffled"
        assert not torch.equal(got["pseudobulk"], src["pseudobulk"])


def test_main_observed_arm_writes_where_it_always_did(monkeypatch, tmp_path):
    """The floor seam must be inert on the default arm, or every deployed
    counterfactual output path moves."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _FakeDataModule([_real_batch("donor_0", (0,), seed=9)])
    _install_main_fakes(monkeypatch, dm=dm)
    monkeypatch.setattr(
        mod.pd, "read_csv",
        lambda path: pd.DataFrame({"subject_id": ["donor_0"], "residual": [1.0]}),
    )
    assert mod.main(_args(tmp_path / "cf", cohort="rosmap")) == 0
    summary = json.loads(
        (tmp_path / "cf" / "counterfactuals_fold0.json").read_text()
    )
    assert summary["input_shuffle"] == mod.INPUT_SHUFFLE_NONE
    assert summary["shuffle_seed_rule"] is None
    assert summary["region_shuffle_scheme"] is None
    assert summary["shuffled_inputs"] == []


def test_rosmap_main_uses_residual_and_val_dataloader(monkeypatch, tmp_path):
    """cohort=rosmap (default) reads the residual CSV, uses dm.val_dataloader(), and
    never calls the SEA-AD batch provider (the deployed path is untouched)."""
    monkeypatch.chdir(_WORKTREE_ROOT)
    dm = _FakeDataModule([_fake_batch(subject_ids=("donor_0",))])
    _install_main_fakes(monkeypatch, dm=dm)

    read_csv_calls = {"n": 0}

    def _fake_read_csv(path):
        read_csv_calls["n"] += 1
        return pd.DataFrame({"subject_id": ["donor_0"], "residual": [1.0]})

    monkeypatch.setattr(mod.pd, "read_csv", _fake_read_csv)

    def _boom(*a, **k):
        raise AssertionError("build_seaad_region_batch must NOT be called for rosmap")

    monkeypatch.setattr(mod, "build_seaad_region_batch", _boom)

    rc = mod.main(_args(tmp_path, cohort="rosmap"))

    assert rc == 0
    # The residual CSV was read and the deployed val dataloader was used (twice:
    # once to collect val subject ids, once to collect the per-subject batches).
    assert read_csv_calls["n"] == 1
    assert dm.val_dataloader_calls == 2
    assert (tmp_path / "counterfactuals_fold0.json").is_file()
