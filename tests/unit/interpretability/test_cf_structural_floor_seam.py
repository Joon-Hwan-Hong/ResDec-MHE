"""The counterfactual orchestrator's structural-floor arm.

This seam differs from the one every other floored producer shares, and the difference
is the whole point of the file. The gradient trio, the attention family and CCC route
through ``captum_composite_attribution.apply_input_shuffle``, which uses the SINGLE-slot
shuffle and returns batches whose ``region_pseudobulk`` is deliberately not a valid
multi-slot image. Those producers are licensed to ignore that because each reads
``pseudobulk`` alone and rebuilds the region tensor from it.

This producer CONSUMES ``region_pseudobulk``: ``_build_pfc_only_closures`` holds a clone
of it as the constant background of every gradient step, and the optimized variable is
initialized as one of its slots. So the single-slot seam would leave a deployed
multi-slot ROSMAP donor's other active slots carrying real, unshuffled biology inside a
directory named for a floor, and the slot it does shuffle
(``argmax(region_mask)``) is not even guaranteed to be the slot the search perturbs
(``PFC_REGION_IDX``). The tests below are written so that swapping the multi-slot helper
back for the shared single-slot one FAILS rather than passes quietly.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.resdec_mhe.interpretability import run_counterfactuals as cf
from src.analysis.whole_model.structural_floor import (
    SHUFFLE_KINDS,
    shuffle_chunk_batches,
)

_C, _G, _R = 3, 6, 4


@pytest.fixture(autouse=True)
def _no_cf_env(monkeypatch):
    """The parser's defaults read ``CF_*`` environment variables, so an operator shell
    carrying ``CF_INPUT_SHUFFLE`` makes the default-arm assertions below fail for a
    reason unrelated to the code under test."""
    for name in [k for k in os.environ if k.startswith("CF_")]:
        monkeypatch.delenv(name, raising=False)


def _parsed(argv: list[str]) -> argparse.Namespace:
    return cf.build_parser().parse_args(argv)


def _batch(sid: str, active_slots: list[int], *, seed: int) -> dict:
    """One donor's batch with real data in ``active_slots`` and zeros elsewhere."""
    rng = np.random.default_rng(seed)
    pb = torch.as_tensor(rng.normal(size=(1, _C, _G)), dtype=torch.float32)
    rpb = torch.zeros((1, _R, _C, _G), dtype=torch.float32)
    mask = torch.zeros((1, _R), dtype=torch.bool)
    for slot in active_slots:
        rpb[0, slot] = torch.as_tensor(
            rng.normal(size=(_C, _G)), dtype=torch.float32,
        )
        mask[0, slot] = True
    return {
        "subject_ids": [sid],
        "pseudobulk": pb,
        "region_pseudobulk": rpb,
        "region_mask": mask,
    }


def _multi_slot_selection() -> list[tuple[str, dict]]:
    """Two donors, each with TWO active slots -- the deployed ROSMAP regime.

    Slot 0 is ``PFC_REGION_IDX`` and is active for both donors, so it is also
    ``argmax(region_mask)``. That is deliberate: it makes the single-slot seam look
    correct on the slot the search perturbs, and leaves the second active slot as the
    thing that distinguishes a real floor from a contaminated one.

    EVERY donor shares BOTH slots, and there are FOUR of them. Support matters twice
    over. A slot supported by one donor has zero per-feature variance and is returned
    unchanged by ``marginal_matched`` whatever seam is used, and at two donors the
    exactly-standardized draw can only take the values -1 and +1 per feature, so it
    degenerates into a per-feature swap that leaves about half the entries at their
    observed values. Either regime would leave the contamination test below passing for
    reasons unrelated to its own defect. Both degeneracies are pinned separately.
    """
    return [
        (f"S{i}", _batch(f"S{i}", [0, 2], seed=i))
        for i in range(1, 5)
    ]


def test_the_producer_exposes_every_pinned_shuffle_kind_and_defaults_to_observed():
    args = _parsed([])
    assert args.input_shuffle == cf.INPUT_SHUFFLE_NONE
    action = next(a for a in cf.build_parser()._actions if a.dest == "input_shuffle")
    assert set(action.choices) == {cf.INPUT_SHUFFLE_NONE, *SHUFFLE_KINDS}


def test_the_observed_arm_passes_the_batches_through_untouched():
    """The observed arm must hand the search the very tensors the cohort branch built,
    or every deployed counterfactual number moves."""
    selection = _multi_slot_selection()
    out = cf.apply_cf_input_shuffle(selection, cf.INPUT_SHUFFLE_NONE, fold=0)
    assert out is selection


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_EVERY_active_region_slot_is_shuffled_not_only_the_first(kind: str):
    """THE DEFECT THIS NAMES: the shared single-slot seam writes into
    ``argmax(region_mask)`` alone, so a deployed ROSMAP donor's other active slots keep
    real biology and form the constant background the counterfactual search runs
    against. Slot 0 is ``argmax(region_mask)`` for every donor, so the single-slot helper
    would shuffle it and leave SLOT 2 byte-identical to the observed input, failing here.
    """
    selection = _multi_slot_selection()
    out = cf.apply_cf_input_shuffle(selection, kind, fold=0)

    for (sid, before), (sid_out, after) in zip(selection, out):
        assert sid_out == sid, "the shuffle must not reorder or relabel the selection"
        active = before["region_mask"][0].nonzero().flatten().tolist()
        assert len(active) == 2, "the fixture must carry a SECOND active slot"
        for slot in active:
            assert not torch.equal(
                after["region_pseudobulk"][0, slot], before["region_pseudobulk"][0, slot],
            ), (
                f"{sid} slot {slot} survived the {kind!r} shuffle unchanged; the "
                "counterfactual search would evaluate against real input structure"
            )
        assert not torch.equal(after["pseudobulk"], before["pseudobulk"])


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_inactive_slots_stay_exactly_zero(kind: str):
    """An inactive slot that acquired values would be structure the encoder never saw
    in the observed arm, which biases the floor in the opposite direction."""
    selection = _multi_slot_selection()
    out = cf.apply_cf_input_shuffle(selection, kind, fold=0)
    for (_, before), (_, after) in zip(selection, out):
        inactive = (~before["region_mask"][0]).nonzero().flatten().tolist()
        for slot in inactive:
            assert torch.all(after["region_pseudobulk"][0, slot] == 0)


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_slot_marked_inactive_while_carrying_data_is_a_HARD_STOP(kind: str):
    """That slot would survive any shuffle un-shuffled AND is invisible to the mask, so
    it cannot be detected downstream. Refusing to run beats recording a flag."""
    selection = _multi_slot_selection()
    contaminated = dict(selection[0][1])
    rpb = contaminated["region_pseudobulk"].clone()
    rpb[0, 1] = 1.0  # slot 1 is marked INACTIVE for donor S1
    contaminated["region_pseudobulk"] = rpb
    with pytest.raises(ValueError, match="INACTIVE"):
        cf.apply_cf_input_shuffle(
            [("S1", contaminated), selection[1]], kind, fold=0,
        )


def test_gene_axis_preserves_each_rows_value_multiset():
    """The pinned invariant of this kind: only gene IDENTITY is scrambled, so every
    (donor, CT) row keeps its total expression and its distribution."""
    selection = _multi_slot_selection()
    out = cf.apply_cf_input_shuffle(selection, "gene_axis", fold=0)
    for (_, before), (_, after) in zip(selection, out):
        for slot in before["region_mask"][0].nonzero().flatten().tolist():
            b = before["region_pseudobulk"][0, slot].numpy()
            a = after["region_pseudobulk"][0, slot].numpy()
            assert np.allclose(np.sort(b, axis=1), np.sort(a, axis=1))


def test_marginal_matched_moments_are_scoped_to_the_SELECTED_donors():
    """THE DEFECT THIS NAMES: scoping the moments to the full roster instead of the
    selection. The selected donors are the extremes of the residual distribution, so
    their per-feature mean and variance are not the roster's, and roster moments would
    leave the floor differing from the observed arm in its marginal as well as in its
    joint structure.

    Six donors all sharing one active slot, so the slot's moments are taken over
    whatever donor set is handed in. Passing three of them must reproduce THOSE three
    donors' mean and standard deviation exactly.
    """
    roster = [(f"S{i}", _batch(f"S{i}", [0], seed=10 + i)) for i in range(6)]
    selected = roster[:3]
    out = cf.apply_cf_input_shuffle(selected, "marginal_matched", fold=0)

    obs = np.stack([b["region_pseudobulk"][0, 0].numpy() for _, b in selected])
    floor = np.stack([b["region_pseudobulk"][0, 0].numpy() for _, b in out])
    assert np.allclose(floor.mean(axis=0), obs.mean(axis=0), atol=1e-5)
    assert np.allclose(floor.std(axis=0), obs.std(axis=0), atol=1e-5)

    full = np.stack([b["region_pseudobulk"][0, 0].numpy() for _, b in roster])
    assert not np.allclose(full.mean(axis=0), obs.mean(axis=0), atol=1e-3), (
        "the fixture cannot express the defect: the roster and the selection have the "
        "same per-feature mean, so a roster-scoped floor would pass the check above"
    )


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_on_a_SINGLE_slot_cohort_the_multi_slot_seam_reduces_to_the_shared_one(kind: str):
    """The SEA-AD path routes every donor of one region into that region's own single
    anatomical slot. The multi-slot helper SHOULD collapse to the single-slot one there
    (one active slot, restandardization over an all-active subset is the identity, and a
    shared gene-axis order sliced by an all-true mask is the same order). That is an
    argument, so it is EXECUTED rather than asserted: the two seams are run on the same
    single-slot batches and compared.
    """
    single = []
    for i in range(4):
        b = _batch(f"S{i}", [2], seed=20 + i)
        # The real SEA-AD regime, which the reduction is conditional on and which
        # ``region_path_matches_pseudobulk`` enforces: the one active slot IS the
        # donor's pseudobulk. Without this the two seams are not comparable at all,
        # because the single-slot one writes the shuffled PSEUDOBULK into the slot
        # while the multi-slot one shuffles the slot's own data.
        b["region_pseudobulk"][0, 2] = b["pseudobulk"][0]
        single.append((f"S{i}", b))
    single_slot = shuffle_chunk_batches(
        [b for _, b in single], kind, seed=0,
    )
    multi = cf.apply_cf_input_shuffle(single, kind, fold=0)
    for shared, mine in zip(single_slot, multi):
        assert torch.allclose(shared["pseudobulk"], mine[1]["pseudobulk"], atol=1e-6)
        assert torch.allclose(
            shared["region_pseudobulk"][0, 2], mine[1]["region_pseudobulk"][0, 2],
            atol=1e-6,
        )


def test_a_slot_supported_by_ONE_donor_survives_marginal_matched_unchanged():
    """Not a defect: a one-donor feature has zero variance, so the matched draw IS that
    donor's values. It is recorded here because for THIS producer the consequence is
    real biology sitting in the constant background the search runs against, and a
    property that surprising must be a tested expectation rather than a discovery.

    ``gene_axis`` is unaffected: it permutes within a row and needs no cross-donor
    support.
    """
    selection = [
        ("S1", _batch("S1", [0, 2], seed=1)),
        ("S2", _batch("S2", [0], seed=2)),  # slot 2 supported by S1 alone
    ]
    assert cf.region_slot_support(selection) == {0: 2, 2: 1}

    mm = cf.apply_cf_input_shuffle(selection, "marginal_matched", fold=0)
    assert torch.equal(
        mm[0][1]["region_pseudobulk"][0, 2], selection[0][1]["region_pseudobulk"][0, 2],
    )
    ga = cf.apply_cf_input_shuffle(selection, "gene_axis", fold=0)
    assert not torch.equal(
        ga[0][1]["region_pseudobulk"][0, 2], selection[0][1]["region_pseudobulk"][0, 2],
    )


def test_a_slot_supported_by_TWO_donors_degenerates_into_a_per_feature_swap():
    """The n=1 case above is the obvious degeneracy; this is the one that hides. An
    EXACTLY standardized draw over two rows can only take the values -1 and +1 per
    feature, so ``mu + sd*z`` reproduces the two observed donors' values, either in place
    or swapped. That is the per-feature donor-axis permutation the floor's construction
    explicitly rules out, and roughly half the entries are unchanged.

    Pinned because it decides the warning threshold: at n=2 the slot reaches the search's
    constant background largely observed, so the gate is n < 3, not n < 2.
    """
    pair = [
        ("S1", _batch("S1", [0], seed=41)),
        ("S2", _batch("S2", [0], seed=42)),
    ]
    assert cf.region_slot_support(pair) == {0: 2}
    out = cf.apply_cf_input_shuffle(pair, "marginal_matched", fold=0)

    obs = np.stack([b["region_pseudobulk"][0, 0].numpy() for _, b in pair])
    got = np.stack([b["region_pseudobulk"][0, 0].numpy() for _, b in out])
    # Every entry is one of the two observed values at that feature, never a new one.
    for r in range(got.shape[0]):
        same = np.isclose(got[r], obs[r], atol=1e-5)
        other = np.isclose(got[r], obs[1 - r], atol=1e-5)
        assert np.all(same | other), (
            "a marginal-matched draw at n=2 produced a value neither donor had, so the "
            "degeneracy this threshold is set for no longer holds and _MIN_INFORMATIVE_"
            "SLOT_SUPPORT should be revisited"
        )
    assert cf._MIN_INFORMATIVE_SLOT_SUPPORT == 3


def test_the_thin_support_warning_fires_at_two_donors_not_only_at_one(caplog):
    """THE DEFECT THIS NAMES: a threshold of ``< 2``, which is the intuitive reading and
    leaves the n=2 degeneracy above completely unreported."""
    pair = [("S1", _batch("S1", [0], seed=41)), ("S2", _batch("S2", [0], seed=42))]
    with caplog.at_level("WARNING"):
        cf.apply_cf_input_shuffle(pair, "marginal_matched", fold=0)
    assert any("supported by fewer than" in r.getMessage() for r in caplog.records)


def test_the_support_counts_are_stamped_so_the_arm_is_read_with_them():
    """The support decides whether the floor could reach a slot at all, so a summary
    without it cannot be interpreted."""
    body = _main_body()
    stamped = [
        key.value for node in ast.walk(body) if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and key.value == "region_slot_support"
    ]
    assert stamped, (
        "no emitted summary carries 'region_slot_support', so a reader cannot tell a "
        "floor that reached the whole region path from one that could not"
    )


def test_the_arm_is_part_of_the_runs_identity():
    """A floor summary and an observed summary are structurally identical, so without
    this the collision gate would let one be written over the other."""
    args = _parsed([])
    args.input_shuffle = "gene_axis"
    assert cf._run_identity(args, None)["input_shuffle"] == "gene_axis"


def _main_body() -> ast.FunctionDef:
    tree = ast.parse(Path(cf.__file__).read_text())
    return next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )


def test_main_derives_the_arm_directory_BEFORE_the_collision_gate():
    """Pinning ``shuffle_arm_out_dir`` in isolation is not the property that matters: a
    helper is only load-bearing where it is CALLED. If the gate ran on the un-derived
    ``--out-dir`` it would compare a floor run against the observed directory's
    summaries and could clear the wrong directory.

    WHAT THIS CANNOT DO, stated so nobody mistakes it for coverage. It reads structure,
    so it sees the presence and relative line number of two nodes and nothing else: not
    arguments, not values, not whether either node is on a live path. Deriving the arm
    into a DEAD variable and writing to the un-derived path passes here. The real-driver
    test ``test_main_really_runs_the_floor_arm_end_to_end`` in the cohort-seam file is
    what actually pins the behaviour; this only orders the two. It will also report "no
    longer calls the gate" if a refactor moves that call into a helper, which is a false
    alarm rather than a defect.
    """
    body = _main_body()
    derive_line = None
    gate_lines: list[int] = []
    for node in ast.walk(body):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Name) and fn.id == "shuffle_arm_out_dir":
                derive_line = node.lineno
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_assert_out_dir_matches_run":
                gate_lines.append(node.lineno)
    assert derive_line is not None, (
        "main() no longer derives the arm directory; a floor run would write straight "
        "into the observed directory"
    )
    assert gate_lines, "main() no longer calls the output-collision gate"
    assert derive_line < min(gate_lines), (
        f"the arm is derived at line {derive_line}, AFTER the collision gate at "
        f"{min(gate_lines)}"
    )


def test_main_shuffles_the_batches_the_search_actually_consumes():
    """THE DEFECT THIS NAMES: calling the seam and discarding its result, or calling it
    on something other than ``subject_batches``. Either leaves a fully observed run
    writing into a directory named for a floor, which is the failure mode that produces
    a wrong conclusion rather than a missing one.
    """
    body = _main_body()
    rebinds = [
        node for node in ast.walk(body)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "apply_cf_input_shuffle"
        and any(
            isinstance(t, ast.Name) and t.id == "subject_batches" for t in node.targets
        )
        and any(
            isinstance(a, ast.Name) and a.id == "subject_batches" for a in node.value.args
        )
    ]
    assert rebinds, (
        "main() does not rebind subject_batches from apply_cf_input_shuffle(subject_"
        "batches, ...), so the search would run on the observed input regardless of "
        "--input-shuffle"
    )
    run_lines = [
        node.lineno for node in ast.walk(body)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id in ("_run_per_subject", "_run_batched")
    ]
    assert run_lines and rebinds[0].lineno < min(run_lines), (
        "the shuffle is applied AFTER the search consumes the batches"
    )


def test_main_stamps_the_arm_into_the_emitted_summary():
    """``shuffle_stamps`` returning the right mapping is useless if ``main`` never
    unpacks it. A floor summary is structurally identical to an observed one, so an
    unstamped arm on disk is indistinguishable from a result."""
    body = _main_body()
    unpacked = [
        value for node in ast.walk(body) if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if key is None  # ``**mapping`` inside a dict literal
    ]
    assert any(
        isinstance(v, ast.Call) and isinstance(v.func, ast.Name)
        and v.func.id == "shuffle_stamps"
        for v in unpacked
    )


def test_the_seam_does_NOT_use_the_shared_single_slot_helper():
    """A structural companion to the behavioural test above. The shared helper's own
    docstring states its returned ``region_pseudobulk`` must not be consumed, and this
    producer consumes it, so importing it here is the defect rather than a style
    choice."""
    tree = ast.parse(Path(cf.__file__).read_text())
    imported = {
        alias.name for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) for alias in node.names
    }
    called = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    } | {
        # Module-attribute calls too (``import ... as cca; cca.apply_input_shuffle(...)``
        # is an ast.Attribute, which a Name-only scan cannot see).
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    # Read from the syntax tree, not from the file's text: the module docstring and
    # this file both NAME the rejected helper in prose, so a substring scan matches
    # itself and can never fail.
    assert "apply_input_shuffle" not in imported | called, (
        "run_counterfactuals imports or calls the shared single-slot apply_input_"
        "shuffle; it consumes region_pseudobulk and needs the multi-slot seam"
    )
    assert "shuffle_chunk_batches_multi_slot" in imported | called


# ─────────────────────────────────────────────────────────────────────────────
# The non-negativity projection arm (#416). The projected search is a DIAGNOSTIC
# against the deployed unconstrained arm, so the two must never share a directory
# and the flag must never be a silent no-op on the path the deployed run used.
# ─────────────────────────────────────────────────────────────────────────────

def test_the_projection_is_part_of_the_runs_identity():
    """THE DEFECT THIS NAMES: a projected run overwriting the deployed unconstrained
    ROSMAP arm. The two summaries are structurally identical and the filename carries
    only the fold, so nothing else in the path would stop it."""
    args = _parsed([])
    assert cf._run_identity(args, None)["nonnegative"] is False
    args.nonnegative = True
    assert cf._run_identity(args, None)["nonnegative"] is True


def test_a_projected_run_is_REFUSED_by_the_gate_in_an_unconstrained_directory(tmp_path):
    """Drives the real gate, not the identity dict: the dict being right is worth
    nothing if the gate never reads that key."""
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"nonnegative": False, "cohort": "rosmap"})
    )
    args = _parsed([])
    args.nonnegative = True
    with pytest.raises(ValueError, match="nonnegative"):
        cf._assert_out_dir_matches_run(tmp_path, cf._run_identity(args, None))


def test_an_unconstrained_rerun_into_its_OWN_directory_is_still_allowed(tmp_path):
    """The gate must separate the arms without blocking a legitimate re-run, or the
    deployed arm becomes unreproducible."""
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"nonnegative": False, "cohort": "rosmap"})
    )
    args = _parsed([])
    cf._assert_out_dir_matches_run(tmp_path, cf._run_identity(args, None))


def test_the_flag_reaches_EVERY_search_call_site_not_only_the_default_one():
    """THE DEFECT THIS NAMES: wiring the flag into one of the three search entry
    points. The deployed ROSMAP arms took the numpy BATCH path (no --on-gpu), so a
    flag wired only into the per-subject reference would run a 4.5 h arm that is
    silently identical to the one it is supposed to contrast with."""
    tree = ast.parse(Path(cf.__file__).read_text())
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id.startswith("find_counterfactual_mode_a_adaptive")
    ]
    assert len(calls) == 3, f"expected 3 search call sites, found {len(calls)}"
    for call in calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert "nonnegative" in kw, (
            f"{call.func.id} at line {call.lineno} does not receive 'nonnegative'; "
            "the flag would be a silent no-op on that path"
        )
        # The keyword NAME is not the property. Checking only that would pass a
        # hardcoded ``nonnegative=False``, which is precisely the silent no-op this
        # test exists to prevent.
        value = kw["nonnegative"]
        assert (
            isinstance(value, ast.Attribute) and value.attr == "nonnegative"
            and isinstance(value.value, ast.Name) and value.value.id == "args"
        ), (
            f"{call.func.id} at line {call.lineno} passes nonnegative="
            f"{ast.dump(value)}, not args.nonnegative"
        )


def test_the_projection_is_stamped_into_the_emitted_summary():
    """A reader must be able to tell which search produced an artifact without
    reconstructing the command line."""
    body = _main_body()
    stamped = [
        key.value for node in ast.walk(body) if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and key.value == "nonnegative"
    ]
    assert stamped, "no emitted summary carries 'nonnegative'"


def test_a_projected_run_is_REFUSED_by_a_summary_that_PREDATES_the_flag(tmp_path):
    """THE DEFECT THIS NAMES, and it was live: every deployed counterfactual summary was
    written before ``nonnegative`` existed, so none carries the key. The gate's
    absent-key rule ("no opinion") therefore skipped it and a ``--nonnegative`` run
    could overwrite the deployed UNCONSTRAINED arm, which is the exact tree the
    projected arm exists to be compared against.

    The prior test for this used a fixture carrying ``{"nonnegative": false}``, a shape
    no artifact on disk has, so it passed throughout. Absence is the real shape.
    """
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"cohort": "rosmap", "target_mode": "relative"})
    )
    args = _parsed([])
    args.nonnegative = True
    with pytest.raises(ValueError, match="nonnegative"):
        cf._assert_out_dir_matches_run(tmp_path, cf._run_identity(args, None))


def test_an_UNCONSTRAINED_rerun_into_a_pre_flag_directory_is_still_allowed(tmp_path):
    """The absent-key default must not block reproducing the deployed arm itself."""
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"cohort": "rosmap", "target_mode": "relative"})
    )
    args = _parsed([])
    cf._assert_out_dir_matches_run(tmp_path, cf._run_identity(args, None))


def test_absence_still_means_NO_OPINION_for_keys_without_a_declared_default(tmp_path):
    """The fix is per-key and deliberate, not a blanket change to the gate. A key that
    genuinely postdates an artifact with no knowable prior value must stay skippable,
    or every pre-existing output becomes unwritable the moment a field is added."""
    (tmp_path / "counterfactuals_fold0.json").write_text(
        json.dumps({"cohort": "rosmap"})
    )
    args = _parsed([])
    args.input_shuffle = "gene_axis"
    cf._assert_out_dir_matches_run(tmp_path, cf._run_identity(args, None))
