"""Tests for the structural-floor / label-perm-null primitives (Task 2.5, P-floor + P12).

The floor recomputes the per-CT prediction-change occlusion on a SHUFFLED input; these
tests pin the two pinned shuffles' invariants and the add-one label-permutation null.

  * (a) gene-axis permutation within each (donor, CT) -- preserves the ROW value
    multiset exactly, scrambles gene identity.
  * (b) marginal-matched random input -- preserves each (CT, gene) feature's mean and
    variance exactly, destroys the joint structure.
  * DONOR-permutation is NOT used by either shuffle (P-floor).
  * label_permutation_null -- add-one upper-tail p, >= 1/(n_perm+1), monotone in the
    observed statistic, deterministic given the seed.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.analysis.whole_model import structural_floor as sf
from src.data.constants import PFC_REGION_IDX

from scripts.resdec_mhe.interpretability.run_loco_zero_out import (
    _delta_r2_fields,
    _masked_r2,
)


def _pb(n=6, c=3, g=8, seed=0) -> np.ndarray:
    """A non-degenerate pseudobulk-shaped array with distinct values everywhere."""
    rng = np.random.default_rng(seed)
    return (rng.random((n, c, g)) * 10.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# (a) gene-axis permutation within (donor, CT)
# --------------------------------------------------------------------------- #
def test_gene_axis_preserves_row_multiset_exactly():
    pb = _pb()
    out = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(0))
    assert out.shape == pb.shape
    np.testing.assert_array_equal(np.sort(out, axis=2), np.sort(pb, axis=2))


def test_gene_axis_actually_scrambles_gene_identity():
    pb = _pb(n=8, c=3, g=64)
    out = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(0))
    # Not a no-op on any non-degenerate row (all values distinct -> a fixed row is
    # astronomically unlikely; assert on the whole array).
    assert not np.array_equal(out, pb)
    # Every (donor, CT) row changed.
    changed = [(i, c) for i in range(pb.shape[0]) for c in range(pb.shape[1])
               if not np.array_equal(out[i, c], pb[i, c])]
    assert len(changed) == pb.shape[0] * pb.shape[1]


def test_gene_axis_permutes_independently_per_donor_ct_row():
    """Each (donor, CT) row gets its OWN permutation (not one shared gene order)."""
    pb = np.tile(np.arange(16, dtype=np.float32), (5, 3, 1))  # every row identical
    out = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(1))
    rows = {tuple(out[i, c]) for i in range(5) for c in range(3)}
    assert len(rows) > 1  # a single shared permutation would give exactly one row


def test_gene_axis_is_deterministic_given_seed_and_varies_with_fold_seed():
    pb = _pb()
    a = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(0))
    b = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(0))
    c = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_gene_axis_accepts_and_returns_torch_tensor():
    pb = torch.as_tensor(_pb())
    out = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(0))
    assert torch.is_tensor(out) and out.dtype == pb.dtype and out.shape == pb.shape
    torch.testing.assert_close(out.sort(dim=2).values, pb.sort(dim=2).values)


# --------------------------------------------------------------------------- #
# (b) marginal-matched random input
# --------------------------------------------------------------------------- #
def test_marginal_matched_preserves_per_feature_mean_and_variance():
    pb = _pb(n=200, c=3, g=6, seed=2).astype(np.float64)
    out = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    assert out.shape == pb.shape
    np.testing.assert_allclose(out.mean(axis=0), pb.mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(out.var(axis=0), pb.var(axis=0), rtol=1e-10)


def test_marginal_matched_destroys_joint_structure():
    """Two perfectly correlated features decorrelate under the marginal-matched draw."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=400)
    pb = np.empty((400, 1, 2))
    pb[:, 0, 0] = x
    pb[:, 0, 1] = x  # correlation 1.0
    assert np.corrcoef(pb[:, 0, 0], pb[:, 0, 1])[0, 1] > 0.99
    out = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    assert abs(np.corrcoef(out[:, 0, 0], out[:, 0, 1])[0, 1]) < 0.15


def test_marginal_matched_is_random_not_a_value_permutation():
    """The draw is Gaussian, so the column's VALUE SET is not preserved (unlike a
    per-feature donor permutation, which P-floor rules out)."""
    pb = _pb(n=50, c=1, g=1, seed=4).astype(np.float64)
    out = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    assert not np.allclose(np.sort(out[:, 0, 0]), np.sort(pb[:, 0, 0]))


def test_marginal_matched_is_deterministic_given_seed_and_varies_with_fold_seed():
    pb = _pb(n=40, seed=5).astype(np.float64)
    a = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    b = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    c = sf.shuffle_marginal_matched(pb, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_marginal_matched_single_donor_is_the_degenerate_mean():
    pb = _pb(n=1, c=2, g=3, seed=6).astype(np.float64)
    out = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    np.testing.assert_allclose(out, pb)  # sd 0 -> the constant column


def test_marginal_matched_accepts_and_returns_torch_tensor():
    pb = torch.as_tensor(_pb(n=64))
    out = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    assert torch.is_tensor(out) and out.dtype == pb.dtype and out.shape == pb.shape
    np.testing.assert_allclose(
        out.numpy().mean(axis=0), pb.numpy().mean(axis=0), atol=1e-4
    )


# --------------------------------------------------------------------------- #
# DONOR-permutation is NOT used (P-floor)
# --------------------------------------------------------------------------- #
def test_gene_axis_does_not_permute_the_donor_axis():
    """Donor identity is fixed: a donor-permutation would move whole ROWS between
    donors, so every donor's row-sum would be a reordering of the originals. Here the
    per-(donor,CT) row-sums are UNCHANGED IN PLACE (a within-row gene permutation)."""
    pb = _pb(n=6, c=3, g=32, seed=7).astype(np.float64)
    out = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(0))
    np.testing.assert_allclose(out.sum(axis=2), pb.sum(axis=2), rtol=1e-12)
    # ... and gene identity DID change, so this is not a plain copy.
    assert not np.array_equal(out, pb)


def test_marginal_matched_does_not_permute_the_donor_axis():
    """A per-feature donor permutation would leave each donor's row a reordering of
    some ORIGINAL donor's row (same value multiset somewhere in the matrix). The
    Gaussian draw does not: no output column is a permutation of its input column."""
    pb = _pb(n=64, c=2, g=4, seed=8).astype(np.float64)
    out = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    for c in range(pb.shape[1]):
        for g in range(pb.shape[2]):
            assert not np.allclose(np.sort(out[:, c, g]), np.sort(pb[:, c, g]))


def test_no_shuffle_reorders_whole_donor_rows():
    """Neither shuffle maps the donor set onto a reordering of itself: with distinct
    donor row-sum totals, a donor permutation preserves the MULTISET of donor totals
    while relabelling donors. Gene-axis keeps each donor's total in place (no
    relabelling); marginal-matched changes the totals outright."""
    pb = _pb(n=6, c=3, g=32, seed=9).astype(np.float64)
    totals = pb.sum(axis=(1, 2))
    gene_axis = sf.shuffle_gene_axis_within_donor_ct(pb, np.random.default_rng(0))
    # in place, donor by donor (not merely as a multiset)
    np.testing.assert_allclose(gene_axis.sum(axis=(1, 2)), totals, rtol=1e-12)
    marginal = sf.shuffle_marginal_matched(pb, np.random.default_rng(0))
    assert not np.allclose(np.sort(marginal.sum(axis=(1, 2))), np.sort(totals))


# --------------------------------------------------------------------------- #
# Batch application (pseudobulk + region_pseudobulk active slot: any slot, not just
# PFC -- each SEA-AD region routes into its own native anatomical slot)
# --------------------------------------------------------------------------- #
def _batch(n=4, c=3, g=8, seed=0, active_slot=PFC_REGION_IDX):
    pb = torch.as_tensor(_pb(n, c, g, seed))
    rpb = torch.zeros(n, 6, c, g)
    rpb[:, active_slot] = pb
    mask = torch.zeros(n, 6, dtype=torch.bool)
    mask[:, active_slot] = True
    return {"subject_ids": [f"d{i}" for i in range(n)], "pseudobulk": pb,
            "region_pseudobulk": rpb, "region_mask": mask, "cognition": torch.zeros(n, 1)}


def test_shuffle_writes_pseudobulk_and_pfc_slot_consistently():
    batch = _batch()
    out = sf.shuffle_chunk_batches([batch], "gene_axis", seed=0)[0]
    torch.testing.assert_close(out["region_pseudobulk"][:, PFC_REGION_IDX],
                               out["pseudobulk"])
    assert not torch.equal(out["pseudobulk"], batch["pseudobulk"])
    # the input batch is not mutated
    torch.testing.assert_close(batch["region_pseudobulk"][:, PFC_REGION_IDX],
                               batch["pseudobulk"])
    # non-pseudobulk keys pass through by reference
    assert out["subject_ids"] is batch["subject_ids"]


def test_shuffle_writes_a_non_pfc_native_slot_consistently():
    """A SEA-AD region routed to a non-PFC slot (e.g. EC) shuffles correctly too."""
    ec_slot = 3  # REGION_ORDER.index("EC"); != PFC_REGION_IDX
    batch = _batch(active_slot=ec_slot)
    out = sf.shuffle_chunk_batches([batch], "gene_axis", seed=0)[0]
    torch.testing.assert_close(out["region_pseudobulk"][:, ec_slot], out["pseudobulk"])
    assert torch.count_nonzero(out["region_pseudobulk"][:, PFC_REGION_IDX]) == 0


def test_shuffle_without_region_pseudobulk():
    batch = _batch()
    batch.pop("region_pseudobulk")
    out = sf.shuffle_chunk_batches([batch], "marginal_matched", seed=0)[0]
    assert "region_pseudobulk" not in out
    assert out["pseudobulk"].shape == batch["pseudobulk"].shape


def test_shuffle_rejects_unknown_kind():
    with pytest.raises(ValueError, match="unknown shuffle kind"):
        sf.shuffle_chunk_batches([_batch()], "donor_permute", seed=0)


def test_shuffle_chunk_batches_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        sf.shuffle_chunk_batches([], "gene_axis", seed=0)


def test_there_is_no_per_batch_shuffle_entry_point():
    """A per-batch shuffle would mis-scope marginal_matched's moments AND hand every
    batch of a fold the same fold-seeded draw; the API deliberately offers only the
    roster-level call."""
    assert not hasattr(sf, "shuffle_batch")


def test_region_path_matches_pseudobulk():
    batch = _batch()
    assert sf.region_path_matches_pseudobulk(batch) is True
    batch["region_pseudobulk"][:, PFC_REGION_IDX] += 1.0
    assert sf.region_path_matches_pseudobulk(batch) is False


def test_region_path_matches_pseudobulk_at_a_non_pfc_native_slot():
    """The active-slot check generalizes to any single slot, not just PFC."""
    ec_slot = 3
    batch = _batch(active_slot=ec_slot)
    assert sf.region_path_matches_pseudobulk(batch) is True
    batch["region_pseudobulk"][:, ec_slot] += 1.0
    assert sf.region_path_matches_pseudobulk(batch) is False


def test_region_path_rejects_a_nonzero_non_pfc_slot():
    """A nonzero non-PFC slot would survive the PFC-only shuffle un-shuffled."""
    batch = _batch()
    other = next(r for r in range(batch["region_pseudobulk"].shape[1])
                 if r != PFC_REGION_IDX)
    batch["region_pseudobulk"][:, other] = 1.0
    assert sf.region_path_matches_pseudobulk(batch) is False


def test_region_path_rejects_multiple_active_slots():
    """The deployed ROSMAP regime (>1 populated region slot) is a hard stop, not a
    silent single-slot shuffle. The single-slot validator is SEA-AD's; ROSMAP goes
    through the multi-slot one instead."""
    batch = _batch(active_slot=PFC_REGION_IDX)
    other = next(r for r in range(batch["region_pseudobulk"].shape[1])
                 if r != PFC_REGION_IDX)
    batch["region_pseudobulk"][:, other] = batch["pseudobulk"]
    batch["region_mask"][:, other] = True
    assert sf.region_path_matches_pseudobulk(batch) is False


def test_region_path_rejects_missing_region_mask():
    """region_pseudobulk without region_mask cannot identify the active slot."""
    batch = _batch()
    batch.pop("region_mask")
    assert sf.region_path_matches_pseudobulk(batch) is False


# --------------------------------------------------------------------------- #
# ROSMAP multi-slot region shuffle
# --------------------------------------------------------------------------- #
def _multi_batch(n=6, c=3, g=8, r=6, seed=0, active_slots=None, drop_pfc_for=()):
    """A batch whose donors carry SEVERAL real, DISTINCT active region_pseudobulk slots
    (the deployed ROSMAP regime), unlike ``_batch``'s single-slot fixture.

    Every active slot -- INCLUDING PFC -- gets its OWN independently-drawn real data,
    matching what real multi-region ROSMAP donors actually look like: ``pseudobulk`` is
    the whole-donor pooled aggregate (``datasets._compute_pseudobulk``) while
    ``region_0_pseudobulk`` is PFC-only pooled (``datasets._compute_pseudobulk_by_region``)
    -- verified against real data to differ by design for a multi-region donor, not to
    coincide. ``active_slots``: per-donor list of active region indices; defaults to
    ``[PFC, 1, 2]`` cycled across donors (so every donor has >= 2 active slots, most
    including PFC). ``drop_pfc_for``: donor indices whose active-slot list has PFC
    removed (the no-PFC edge case, which real ROSMAP donors do exhibit).
    """
    rng = np.random.default_rng(seed)
    pb = torch.as_tensor((rng.random((n, c, g)) * 10.0).astype(np.float32))
    rpb = torch.zeros(n, r, c, g)
    mask = torch.zeros(n, r, dtype=torch.bool)
    default_pattern = [PFC_REGION_IDX, 1, 2]
    for i in range(n):
        slots = list(active_slots[i]) if active_slots is not None else list(default_pattern)
        if i in drop_pfc_for and PFC_REGION_IDX in slots:
            slots = [s for s in slots if s != PFC_REGION_IDX]
        for s in slots:
            rpb[i, s] = torch.as_tensor((rng.random((c, g)) * 10.0).astype(np.float32))
            mask[i, s] = True
    return {
        "subject_ids": [f"s{i}" for i in range(n)],
        "pseudobulk": pb,
        "region_pseudobulk": rpb,
        "region_mask": mask,
        "cell_data": torch.ones(5, g),
        "cell_offsets": torch.tensor([[0, 5]]),
    }


def test_region_multi_slot_consistent_true_for_well_formed_batch():
    assert sf.region_multi_slot_consistent(_multi_batch()) is True


def test_region_multi_slot_consistent_true_without_pfc_active():
    """Edge case seen in real ROSMAP data: a donor's available_regions can omit PFC
    entirely, and the multi-slot validator does not require it."""
    batch = _multi_batch(active_slots=[[1, 2]] * 6)
    assert sf.region_multi_slot_consistent(batch) is True


def test_region_multi_slot_consistent_rejects_contaminated_inactive_slot():
    batch = _multi_batch()
    inactive = next(r for r in range(6) if not bool(batch["region_mask"][0, r]))
    batch["region_pseudobulk"][0, inactive] = 1.0  # nonzero but NOT marked active
    assert sf.region_multi_slot_consistent(batch) is False


def test_region_multi_slot_consistent_accepts_pfc_slot_differing_from_pseudobulk():
    """Real-data fix: `pseudobulk` (whole-donor pooled) and PFC's region_pseudobulk slot
    (PFC-only pooled) are DIFFERENT quantities by construction for a multi-region donor
    (verified: 32/34 sampled multi-region ROSMAP donors with an explicit PFC region key
    differ from pseudobulk by up to ~6 units, not float noise) -- an EARLIER version of
    this validator wrongly rejected that as contamination; it must now be accepted."""
    batch = _multi_batch()
    assert not torch.equal(
        batch["region_pseudobulk"][:, PFC_REGION_IDX], batch["pseudobulk"]
    )  # the fixture already reflects real-data divergence; sanity-check that first
    assert sf.region_multi_slot_consistent(batch) is True


def test_region_multi_slot_consistent_missing_mask_rejected():
    batch = _multi_batch()
    batch.pop("region_mask")
    assert sf.region_multi_slot_consistent(batch) is False


def test_multi_slot_gene_axis_shared_uses_the_same_order_across_slots_and_pseudobulk():
    """PRIMARY scheme: a shuffled gene keeps the SAME new identity in every one of a
    donor's active slots -- verified by reconstructing the shared order from
    pseudobulk's shuffle and checking it reproduces each active slot's shuffle exactly
    (not merely a same-multiset coincidence)."""
    batch = _multi_batch(n=4, c=2, g=6, active_slots=[[PFC_REGION_IDX, 1, 2]] * 4)
    pb_new, rpb_new = sf.shuffle_multi_slot(
        batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
        "gene_axis", np.random.default_rng(0), scheme="shared",
    )
    pb_orig = batch["pseudobulk"].numpy()
    for i in range(4):
        for ct in range(2):
            # The order that maps pb_orig[i, ct] -> pb_new[i, ct]:
            src = pb_orig[i, ct]
            dst = pb_new[i, ct]
            perm = np.array([np.where(src == v)[0][0] for v in dst])
            for slot in (1, 2):
                slot_orig = batch["region_pseudobulk"][i, slot].numpy()[ct]
                slot_new = rpb_new[i, slot, ct]
                np.testing.assert_allclose(slot_new, slot_orig[perm])


def test_multi_slot_gene_axis_independent_uses_different_orders_across_slots():
    """SENSITIVITY scheme: each active slot gets its OWN permutation -- the PFC and the
    other active slots' shuffles are (with overwhelming probability, g=64 distinct
    values) NOT related by the same reordering."""
    batch = _multi_batch(
        n=1, c=1, g=64, active_slots=[[PFC_REGION_IDX, 1, 2]],
    )
    _pb_new, rpb_new = sf.shuffle_multi_slot(
        batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
        "gene_axis", np.random.default_rng(0), scheme="independent",
    )
    slot1_new = rpb_new[0, 1, 0]
    slot2_new = rpb_new[0, 2, 0]
    assert not np.array_equal(slot1_new, slot2_new)


def test_multi_slot_gene_axis_preserves_row_multiset_per_active_slot():
    batch = _multi_batch()
    for scheme in sf.REGION_SHUFFLE_SCHEMES:
        _pb_new, rpb_new = sf.shuffle_multi_slot(
            batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
            "gene_axis", np.random.default_rng(1), scheme=scheme,
        )
        mask = batch["region_mask"].numpy()
        rpb_orig = batch["region_pseudobulk"].numpy()
        for r in range(6):
            active = mask[:, r]
            if not active.any():
                continue
            np.testing.assert_allclose(
                np.sort(rpb_new[active, r], axis=-1),
                np.sort(rpb_orig[active, r], axis=-1),
            )


def test_multi_slot_gene_axis_leaves_inactive_slots_zero():
    batch = _multi_batch()
    for scheme in sf.REGION_SHUFFLE_SCHEMES:
        _pb_new, rpb_new = sf.shuffle_multi_slot(
            batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
            "marginal_matched", np.random.default_rng(2), scheme=scheme,
        )
        mask = batch["region_mask"].numpy()
        for r in range(6):
            inactive = ~mask[:, r]
            if inactive.any():
                np.testing.assert_array_equal(rpb_new[inactive, r], 0.0)


def test_multi_slot_marginal_matched_shared_preserves_exact_moments_per_slot():
    """The trickiest invariant: even though "shared" reuses one z-draw PATTERN across a
    donor's slots, each active slot's own per-(CT,gene) mean/variance must still be
    preserved EXACTLY (P-floor), via the per-slot restandardization
    (:func:`structural_floor._standardize`)."""
    batch = _multi_batch(n=10, c=2, g=4, active_slots=[[PFC_REGION_IDX, 1, 3]] * 10)
    _pb_new, rpb_new = sf.shuffle_multi_slot(
        batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
        "marginal_matched", np.random.default_rng(3), scheme="shared",
    )
    mask = batch["region_mask"].numpy()
    rpb_orig = batch["region_pseudobulk"].numpy()
    for r in (PFC_REGION_IDX, 1, 3):
        active = mask[:, r]
        orig_active = rpb_orig[active, r]
        new_active = rpb_new[active, r]
        np.testing.assert_allclose(new_active.mean(axis=0), orig_active.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(new_active.std(axis=0), orig_active.std(axis=0), atol=1e-6)


def test_multi_slot_marginal_matched_independent_preserves_exact_moments_per_slot():
    batch = _multi_batch(n=10, c=2, g=4, active_slots=[[PFC_REGION_IDX, 1, 3]] * 10)
    _pb_new, rpb_new = sf.shuffle_multi_slot(
        batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
        "marginal_matched", np.random.default_rng(4), scheme="independent",
    )
    mask = batch["region_mask"].numpy()
    rpb_orig = batch["region_pseudobulk"].numpy()
    for r in (PFC_REGION_IDX, 1, 3):
        active = mask[:, r]
        orig_active = rpb_orig[active, r]
        new_active = rpb_new[active, r]
        np.testing.assert_allclose(new_active.mean(axis=0), orig_active.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(new_active.std(axis=0), orig_active.std(axis=0), atol=1e-6)


def test_multi_slot_marginal_matched_shared_vs_independent_differ():
    """The two schemes must actually produce DIFFERENT floors (not silently identical
    code paths)."""
    batch = _multi_batch(n=6, c=2, g=8, active_slots=[[PFC_REGION_IDX, 1, 2]] * 6)
    _pb_a, rpb_shared = sf.shuffle_multi_slot(
        batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
        "marginal_matched", np.random.default_rng(5), scheme="shared",
    )
    _pb_b, rpb_indep = sf.shuffle_multi_slot(
        batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
        "marginal_matched", np.random.default_rng(5), scheme="independent",
    )
    assert not np.allclose(rpb_shared[:, 1], rpb_indep[:, 1])


def test_multi_slot_pseudobulk_shuffled_independently_when_pfc_inactive():
    """Edge case: a donor with no active PFC slot still gets ``pseudobulk`` shuffled
    (it drives the BASE target on its own), with no region slot to reconcile against."""
    batch = _multi_batch(n=3, active_slots=[[1, 2]] * 3)
    pb_new, rpb_new = sf.shuffle_multi_slot(
        batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
        "gene_axis", np.random.default_rng(6), scheme="shared",
    )
    assert not np.array_equal(pb_new, batch["pseudobulk"].numpy())
    # PFC stays zero (never active) for every donor.
    np.testing.assert_array_equal(rpb_new[:, PFC_REGION_IDX], 0.0)


def test_shuffle_multi_slot_rejects_unknown_kind():
    batch = _multi_batch()
    with pytest.raises(ValueError, match="shuffle kind"):
        sf.shuffle_multi_slot(
            batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
            "bogus", np.random.default_rng(0), scheme="shared",
        )


def test_shuffle_multi_slot_rejects_unknown_scheme():
    batch = _multi_batch()
    with pytest.raises(ValueError, match="region_shuffle_scheme"):
        sf.shuffle_multi_slot(
            batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
            "gene_axis", np.random.default_rng(0), scheme="bogus",
        )


def test_shuffle_multi_slot_without_region_pseudobulk():
    batch = _batch()
    batch.pop("region_pseudobulk")
    batch.pop("region_mask")
    pb_new, rpb_new = sf.shuffle_multi_slot(
        batch["pseudobulk"], None, None, "gene_axis", np.random.default_rng(0),
        scheme="shared",
    )
    assert rpb_new is None
    assert pb_new.shape == batch["pseudobulk"].shape


def test_apply_multi_slot_does_not_mutate_input_and_passes_other_keys_through():
    batch = _multi_batch(n=3)
    pb_orig = batch["pseudobulk"].clone()
    rpb_orig = batch["region_pseudobulk"].clone()
    pb_new, rpb_new = sf.shuffle_multi_slot(
        batch["pseudobulk"], batch["region_pseudobulk"], batch["region_mask"],
        "gene_axis", np.random.default_rng(7), scheme="shared",
    )
    out = sf._apply_multi_slot(batch, pb_new, rpb_new)
    assert torch.equal(batch["pseudobulk"], pb_orig)
    assert torch.equal(batch["region_pseudobulk"], rpb_orig)
    assert out["cell_data"] is batch["cell_data"]
    assert out["cell_offsets"] is batch["cell_offsets"]
    assert out["subject_ids"] == batch["subject_ids"]
    assert not torch.equal(out["pseudobulk"], pb_orig)


def test_shuffle_chunk_batches_multi_slot_seeded_reproducibility():
    chunks = [_multi_batch(n=3, seed=20), _multi_batch(n=4, seed=21)]
    out_a = sf.shuffle_chunk_batches_multi_slot(chunks, "marginal_matched", scheme="shared", seed=42)
    out_b = sf.shuffle_chunk_batches_multi_slot(chunks, "marginal_matched", scheme="shared", seed=42)
    for a, b in zip(out_a, out_b):
        np.testing.assert_array_equal(a["pseudobulk"].numpy(), b["pseudobulk"].numpy())
        np.testing.assert_array_equal(
            a["region_pseudobulk"].numpy(), b["region_pseudobulk"].numpy()
        )


def test_shuffle_chunk_batches_multi_slot_marginal_matches_over_the_full_roster():
    chunks = [_multi_batch(n=5, seed=30), _multi_batch(n=5, seed=31)]
    full_pb = np.concatenate([c["pseudobulk"].numpy() for c in chunks], axis=0)
    out = sf.shuffle_chunk_batches_multi_slot(
        chunks, "marginal_matched", scheme="shared", seed=0
    )
    got_pb = np.concatenate([c["pseudobulk"].numpy() for c in out], axis=0)
    np.testing.assert_allclose(got_pb.mean(axis=0), full_pb.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(got_pb.var(axis=0), full_pb.var(axis=0), rtol=1e-3)
    assert [len(c["subject_ids"]) for c in out] == [5, 5]


def test_shuffle_chunk_batches_multi_slot_actually_shuffles_the_region_tensor():
    """THE DEFECT THIS NAMES: the chunked wrapper concatenates the roster with
    ``np.concatenate`` and hands ``shuffle_multi_slot`` numpy arrays, so a
    ``torch.is_tensor`` precondition inside that function reads them as "no region
    path" and returns ``region_pseudobulk`` UNSHUFFLED. The floor arm then carries the
    observed arm's entire region input while ``pseudobulk`` alone is shuffled.

    None of this file's other multi-slot tests could see it. The reproducibility test
    compares two runs of the same function to each other, so an unshuffled tensor is
    equal to an unshuffled tensor; the marginal test reads ``pseudobulk`` only; and the
    tests that DO check the region tensor call ``shuffle_multi_slot`` directly with
    tensors, which is the branch that works. The property is defeated at the wrapper,
    so the wrapper is where it has to be pinned.
    """
    for kind in sf.SHUFFLE_KINDS:
        chunks = [_multi_batch(n=5, seed=40), _multi_batch(n=5, seed=41)]
        out = sf.shuffle_chunk_batches_multi_slot(chunks, kind, scheme="shared", seed=3)
        for before, after in zip(chunks, out):
            mask = before["region_mask"]
            active = mask.nonzero().tolist()
            assert active, "the fixture must carry active region slots"
            for row, slot in active:
                assert not torch.equal(
                    after["region_pseudobulk"][row, slot],
                    before["region_pseudobulk"][row, slot],
                ), (
                    f"{kind}: donor {row} slot {slot} survived the shuffle unchanged; "
                    "the floor carries real region input"
                )


def test_shuffle_chunk_batches_multi_slot_slices_rows_back_to_their_own_donors():
    """THE DEFECT THIS NAMES: the wrapper shuffles the concatenated roster once and then
    slices it back by chunk size, so an off-by-one or a repeated slice would hand one
    donor another donor's shuffled row. Every other test here is blind to it. The
    reproducibility test compares two runs of the same function; the moments test is
    row-order invariant by construction; and the region test above only asks that a row
    DIFFER from its own observed values, which a swapped row also does.

    Pinned by splitting the SAME roster two ways: the chunking is an execution artifact,
    so per-donor output must not depend on it.
    """
    for kind in sf.SHUFFLE_KINDS:
        whole = _multi_batch(n=6, seed=50)
        halves = [
            {k: (v[:3] if torch.is_tensor(v) else v) for k, v in whole.items()},
            {k: (v[3:] if torch.is_tensor(v) else v) for k, v in whole.items()},
        ]
        one = sf.shuffle_chunk_batches_multi_slot(
            [whole], kind, scheme="shared", seed=7,
        )[0]
        two = sf.shuffle_chunk_batches_multi_slot(
            halves, kind, scheme="shared", seed=7,
        )
        got = torch.cat([two[0]["region_pseudobulk"], two[1]["region_pseudobulk"]], dim=0)
        assert torch.allclose(one["region_pseudobulk"], got, atol=1e-6), (
            f"{kind}: a donor's shuffled region rows depend on how the roster was "
            "split into batches, so the slice-back is misaligned"
        )
        got_pb = torch.cat([two[0]["pseudobulk"], two[1]["pseudobulk"]], dim=0)
        assert torch.allclose(one["pseudobulk"], got_pb, atol=1e-6)


def test_shuffle_chunk_batches_multi_slot_refuses_a_roster_that_disagrees_on_the_region_path():
    """A roster where some batches carry region_pseudobulk and others do not would have
    the region path shuffled for some donors and left real for others, which is a floor
    covering less than it claims. Decided over every batch, not from the first."""
    with_rpb = _multi_batch(n=3, seed=60)
    without = {k: v for k, v in _multi_batch(n=3, seed=61).items() if k != "region_pseudobulk"}
    with pytest.raises(ValueError, match="disagree"):
        sf.shuffle_chunk_batches_multi_slot(
            [with_rpb, without], "gene_axis", scheme="shared", seed=0,
        )


def test_shuffle_chunk_batches_multi_slot_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        sf.shuffle_chunk_batches_multi_slot([], "gene_axis", scheme="shared", seed=0)


def test_shuffle_chunk_batches_marginal_matches_over_the_full_roster():
    """Marginal-matching must use the FULL-roster statistics, not per-chunk ones."""
    chunks = [_batch(n=8, seed=10), _batch(n=8, seed=11)]
    full = np.concatenate([c["pseudobulk"].numpy() for c in chunks], axis=0)
    out = sf.shuffle_chunk_batches(chunks, "marginal_matched", seed=0)
    got = np.concatenate([c["pseudobulk"].numpy() for c in out], axis=0)
    np.testing.assert_allclose(got.mean(axis=0), full.mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(got.var(axis=0), full.var(axis=0), rtol=1e-3)
    assert [len(c["subject_ids"]) for c in out] == [8, 8]


def test_shuffle_chunk_batches_gene_axis_preserves_row_multiset():
    chunks = [_batch(n=3, seed=12), _batch(n=5, seed=13)]
    out = sf.shuffle_chunk_batches(chunks, "gene_axis", seed=0)
    for orig, new in zip(chunks, out):
        np.testing.assert_allclose(
            np.sort(new["pseudobulk"].numpy(), axis=2),
            np.sort(orig["pseudobulk"].numpy(), axis=2),
        )


# --------------------------------------------------------------------------- #
# Label-permutation null (P12)
# --------------------------------------------------------------------------- #
def _mean_stat(scores, labels):
    return float(np.mean(np.asarray(scores) * np.asarray(labels)))


def test_label_permutation_null_add_one_upper_p_bounds():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=40)
    labels = rng.normal(size=40)
    out = sf.label_permutation_null(scores, labels, n_perm=1000, seed=0,
                                    stat_fn=_mean_stat)
    p = out["p"]
    assert 1.0 / 1001 <= p <= 1.0
    assert out["null"].shape == (1000,)
    assert out["n_perm"] == 1000


def test_label_permutation_null_is_monotone_in_the_observed_statistic():
    labels = np.arange(30, dtype=float)
    aligned = np.arange(30, dtype=float)          # maximal statistic
    misaligned = np.arange(30, dtype=float)[::-1]  # minimal statistic
    p_hi = sf.label_permutation_null(aligned, labels, n_perm=1000, seed=1,
                                     stat_fn=_mean_stat)["p"]
    p_lo = sf.label_permutation_null(misaligned, labels, n_perm=1000, seed=1,
                                     stat_fn=_mean_stat)["p"]
    assert p_hi < p_lo
    assert p_hi == pytest.approx(1.0 / 1001)


def test_label_permutation_null_is_deterministic_given_seed():
    rng = np.random.default_rng(2)
    scores, labels = rng.normal(size=25), rng.normal(size=25)
    a = sf.label_permutation_null(scores, labels, n_perm=1000, seed=7, stat_fn=_mean_stat)
    b = sf.label_permutation_null(scores, labels, n_perm=1000, seed=7, stat_fn=_mean_stat)
    np.testing.assert_array_equal(a["null"], b["null"])
    assert a["p"] == b["p"]


def test_label_permutation_null_requires_at_least_1000_draws():
    with pytest.raises(ValueError, match="1000"):
        sf.label_permutation_null(np.zeros(5), np.zeros(5), n_perm=100, seed=0,
                                  stat_fn=_mean_stat)


def test_label_permutation_null_vector_statistic_gives_per_element_p():
    rng = np.random.default_rng(3)
    labels = rng.normal(size=30)
    scores = np.stack([labels, -labels, rng.normal(size=30)], axis=1)  # [N, 3]

    def _vec_stat(s, y):
        return np.asarray(s).T @ np.asarray(y) / len(y)

    out = sf.label_permutation_null(scores, labels, n_perm=1000, seed=0,
                                    stat_fn=_vec_stat)
    assert out["obs"].shape == (3,)
    assert out["null"].shape == (1000, 3)
    assert out["p"].shape == (3,)
    assert out["p"][0] == pytest.approx(1.0 / 1001)  # perfectly aligned
    assert out["p"][1] > 0.9                          # anti-aligned
    assert np.all(out["p"] >= 1.0 / 1001)


def test_label_permutation_null_permutes_each_fold_independently():
    """A LIST of label arrays is permuted WITHIN each element (per-fold labels)."""
    seen: list = []

    def _spy(scores, labels):
        seen.append([np.asarray(a).copy() for a in labels])
        return 0.0

    folds = [np.arange(5.0), np.arange(100.0, 107.0)]
    sf.label_permutation_null(None, folds, n_perm=1000, seed=0, stat_fn=_spy)
    for perm in seen[1:]:  # seen[0] is the OBSERVED (unpermuted) call
        assert len(perm) == 2
        np.testing.assert_array_equal(np.sort(perm[0]), folds[0])
        np.testing.assert_array_equal(np.sort(perm[1]), folds[1])
    # at least one draw actually reordered a fold
    assert any(not np.array_equal(p[0], folds[0]) for p in seen[1:])


# --------------------------------------------------------------------------- #
# Shared-vs-independent fold permutation (SEA-AD roster is shared)
# --------------------------------------------------------------------------- #
def test_shared_labels_applies_one_permutation_to_every_fold():
    seen: list = []

    def _spy(scores, labels):
        seen.append([np.asarray(a).copy() for a in labels])
        return 0.0

    y = np.arange(8.0)
    sf.label_permutation_null([y, y, y], [y.copy(), y.copy(), y.copy()],
                              n_perm=1000, seed=0, stat_fn=_spy, shared_labels=True)
    for perm in seen[1:]:
        assert all(np.array_equal(perm[0], p) for p in perm[1:])
    assert any(not np.array_equal(p[0], y) for p in seen[1:])


def test_shared_labels_keeps_the_null_wider_than_independent_permutation():
    """Independent per-fold permutation of a SHARED roster decorrelates the folds and
    shrinks the null s.d. of their mean by ~sqrt(n_folds) => anti-conservative p."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    preds = [y + rng.normal(size=40) * 0.1 for _ in range(5)]
    labels = [y.copy() for _ in range(5)]

    def _stat(s, yy):
        return float(np.mean([np.corrcoef(p, a)[0, 1] for p, a in zip(s, yy)]))

    shared = sf.label_permutation_null(preds, labels, n_perm=1000, seed=1,
                                       stat_fn=_stat, shared_labels=True)
    indep = sf.label_permutation_null(preds, labels, n_perm=1000, seed=1,
                                      stat_fn=_stat, shared_labels=False)
    assert np.std(shared["null"]) > 1.5 * np.std(indep["null"])
    assert shared["p"] >= indep["p"]


def test_shared_labels_requires_a_sequence_of_equal_length_folds():
    with pytest.raises(ValueError, match="sequence"):
        sf.label_permutation_null(None, np.arange(5.0), n_perm=1000, seed=0,
                                  stat_fn=lambda s, y: 0.0, shared_labels=True)
    with pytest.raises(ValueError, match="same"):
        sf.label_permutation_null(None, [np.arange(5.0), np.arange(6.0)],
                                  n_perm=1000, seed=0, stat_fn=lambda s, y: 0.0,
                                  shared_labels=True)


# --------------------------------------------------------------------------- #
# LOCO delta-R2 statistic (the label-perm null's estimand)
# --------------------------------------------------------------------------- #
def test_loco_delta_r2_per_ct_reproduces_run_loco_delta_r2_fields():
    """Pinned against LOCO's OWN field builder, not a restatement of the formula."""
    y = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 4.0, 6.0, 8.0])]
    canon = [np.array([1.1, 2.1, 2.9, 4.2]), np.array([2.1, 3.9, 6.1, 7.8])]
    loco = [np.stack([canon[0], canon[0] + 1.0], axis=1),
            np.stack([canon[1], canon[1] + 2.0], axis=1)]
    got = sf.loco_delta_r2_per_ct(y, canon, loco, _masked_r2)

    canon_r2 = [_masked_r2(y[f], canon[f]) for f in range(2)]
    for c in range(2):
        loco_r2_ct = [_masked_r2(y[f], loco[f][:, c]) for f in range(2)]
        expected = _delta_r2_fields("x", loco_r2_ct, canon_r2)["x"]
        assert got[c] == pytest.approx(expected)
    assert got[1] < got[0]  # a bigger degradation is a more negative delta_r2


def test_loco_delta_r2_per_ct_propagates_a_nan_fold_plain_mean_not_nanmean():
    """run_loco_zero_out._delta_r2_fields uses plain np.mean DELIBERATELY: a NaN fold
    signals a real degeneracy and must propagate, not be silently skipped."""
    y = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([np.nan, np.nan, np.nan, 5.0])]
    canon = [np.array([1.1, 2.1, 2.9, 4.2]), np.array([2.1, 3.9, 6.1, 7.8])]
    loco = [np.stack([canon[0]], axis=1), np.stack([canon[1]], axis=1)]
    assert np.isnan(_masked_r2(y[1], canon[1]))  # < 2 finite labels
    got = sf.loco_delta_r2_per_ct(y, canon, loco, _masked_r2)
    assert np.isnan(got).all()


def test_loco_delta_r2_per_ct_precomputed_canonical_term_is_identical():
    y = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 4.0, 6.0, 8.0])]
    canon = [np.array([1.1, 2.1, 2.9, 4.2]), np.array([2.1, 3.9, 6.1, 7.8])]
    loco = [np.stack([canon[0], canon[0] + 1.0], axis=1),
            np.stack([canon[1], canon[1] + 2.0], axis=1)]
    plain = sf.loco_delta_r2_per_ct(y, canon, loco, _masked_r2)
    hoisted = sf.loco_delta_r2_per_ct(
        y, canon, loco, _masked_r2,
        canonical_mean_r2=float(np.mean([_masked_r2(y[f], canon[f]) for f in range(2)])),
    )
    np.testing.assert_allclose(plain, hoisted)


# ─────────────────────────────────────────────────────────────────────────────
# The single-slot seam's own D169-class preconditions (fixed 2026-08-05). The
# multi-slot sibling was repaired at D169; this one carried the same shape until
# an adversarial review found it still latent.
# ─────────────────────────────────────────────────────────────────────────────

def test_single_slot_seam_shuffles_the_region_path_when_the_roster_is_NUMPY():
    """THE DEFECT THIS NAMES: `torch.is_tensor(rpb)` reading a numpy roster as ABSENCE
    and returning the region tensor untouched. That is verbatim how D169 left a deployed
    floor with a fully real region path for months, in the multi-slot sibling."""
    n, C, G, R = 3, 2, 4, 3
    rng = np.random.default_rng(0)
    pb = rng.normal(size=(n, C, G))
    rpb = np.zeros((n, R, C, G))
    mask = np.zeros((n, R), dtype=bool)
    mask[:, 1] = True
    rpb[:, 1] = rng.normal(size=(n, C, G))
    batch = {"pseudobulk": pb, "region_pseudobulk": rpb, "region_mask": mask}

    pb_new = rng.normal(size=(n, C, G))
    out = sf._apply_pseudobulk(batch, pb_new)

    assert not np.allclose(np.asarray(out["region_pseudobulk"])[:, 1], rpb[:, 1]), (
        "the active region slot was left unshuffled on a NUMPY roster"
    )
    np.testing.assert_allclose(np.asarray(out["region_pseudobulk"])[:, 1], pb_new)


def test_single_slot_seam_REFUSES_a_region_tensor_with_no_mask():
    """THE DEFECT THIS NAMES: the old unconditional `rpb_mod[:, PFC_REGION_IDX] = pb_new`
    fallback. Writing into slot 0 when the donor's active slot is elsewhere puts the
    shuffled values in a slot the model does not read, leaving real biology in the slot
    it does, inside a directory named for a floor."""
    n, C, G, R = 2, 2, 3, 3
    batch = {
        "pseudobulk": np.zeros((n, C, G)),
        "region_pseudobulk": np.zeros((n, R, C, G)),
    }
    with pytest.raises(ValueError, match="region_mask"):
        sf._apply_pseudobulk(batch, np.ones((n, C, G)))


def test_single_slot_seam_leaves_a_batch_with_NO_region_path_untouched():
    """Absence is the licence, and it must still work: a cohort with no region tensor
    must pass through rather than raise."""
    n, C, G = 2, 2, 3
    batch = {"pseudobulk": np.zeros((n, C, G))}
    out = sf._apply_pseudobulk(batch, np.ones((n, C, G)))
    assert "region_pseudobulk" not in out
    np.testing.assert_allclose(out["pseudobulk"], np.ones((n, C, G)))
