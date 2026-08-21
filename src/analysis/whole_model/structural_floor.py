"""Structural (input-shuffle) floors + label-permutation null (whole-model Task 2.5).

An attribution vector can look structured for two very different reasons: the INPUT
carries the structure, or the frozen model imposes it regardless of the input. The
structural floor separates them by recomputing the SAME attribution on an input whose
biological structure has been destroyed but whose stated marginal is preserved; the
input-driven signal is then ``observed - floor``.

Two input shuffles are pinned (P-floor), for the prediction-attributing frozen-model
methods (here: the per-CT prediction-change occlusion of base / composite / residual):

  (a) :func:`shuffle_gene_axis_within_donor_ct` -- permute the GENE axis independently
      within each (donor, CT) row. The row's value MULTISET is preserved exactly, so
      every CT keeps its total expression and its expression distribution; only gene
      IDENTITY is scrambled. The resulting floor is the CT-slot structural bias (what
      the model attributes to a CT purely from that CT's magnitude/shape, with no gene
      identity).
  (b) :func:`shuffle_marginal_matched` -- replace the input with an independent random
      draw matched to each (CT, gene) feature's MEAN and VARIANCE. All joint structure
      is destroyed (across genes, across cell types, and across donors), so the floor is
      full input-independence for the ENCODER path (the base target's TabPFN CONTEXT stays real and unshuffled on every pass, so for the base this is QUERY-independence, not full input-independence).

Both are seeded with the FOLD INDEX (P-floor) and neither permutes the DONOR axis:
donor-permutation is ruled out because relabelling donors is a no-op on a
subject-averaged per-CT importance vector. Shuffle (a) leaves every donor's row in
place and reorders only within it; shuffle (b) draws fresh values and so
never relabels one donor's data as another's.

Construction of (b) (stated explicitly, since "marginal-matched random" admits more
than one reading):

  For each feature (CT c, gene g), draw ``n`` i.i.d. standard normals, standardise the
  draw to exactly zero mean / unit variance (population, ddof=0), then rescale to the
  feature's empirical mean and standard deviation. This is the reading that literally
  satisfies BOTH pinned properties: per-feature mean and variance are preserved EXACTLY
  (not merely in expectation), and the entries are drawn independently so every joint
  relationship is destroyed. The alternative reading -- an independent permutation of
  each feature ACROSS DONORS -- also preserves per-feature moments, but it is a
  donor-axis permutation, which P-floor rules out; it is therefore NOT used. Note the
  draw is Gaussian, so the floor input leaves the non-negative log1p(CP10k) manifold;
  that is intended (full input-independence for the ENCODER path (the base target's TabPFN CONTEXT stays real and unshuffled on every pass, so for the base this is QUERY-independence, not full input-independence)) and is the off-manifold hazard this floor
  carries as a caveat.

Label-based methods (CMI, Wasserstein, LOCO) get the P12 LABEL-permutation null instead
of an input shuffle: permute the outcome across donors, recompute the statistic, and
read the observed value against that null with the add-one upper-tail p reused from
``src/analysis/replication/transport_permutation_null`` (the same estimand-reuse the
EXP-074 transport null uses: predictions are FIXED, only the labels move, so no
re-inference is needed).
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch

from src.analysis.replication.transport_permutation_null import (
    _MIN_PERM,
    _add_one_upper_p,
)
from src.data.constants import PFC_REGION_IDX

SHUFFLE_KINDS = ("gene_axis", "marginal_matched")

# ROSMAP's REAL region_pseudobulk carries several populated slots per donor (not the
# SEA-AD single-slot regime region_path_matches_pseudobulk accepts). The gene-axis and
# marginal-matched shuffle kinds are pinned (P-floor); HOW their
# randomness is shared across a donor's several active region slots is not, so both
# readings are computed and reported rather than picking one silently:
#   "shared"      -- PRIMARY. One shared random key (permutation order / z-draw) per
#                    (donor, CT), reused identically across every active region slot
#                    (and pseudobulk). Preserves cross-region gene-identity coherence
#                    after the shuffle -- a shuffled gene keeps the SAME new identity in
#                    every region slot the donor has. Stays in-distribution for
#                    RegionHandler's cross-region attention (full_model.py's
#                    ``region_handler`` mixes across a donor's region embeddings), so it
#                    is the more conservative, more defensible null.
#   "independent" -- SENSITIVITY arm. A separate random key per (donor, region, CT) (and
#                    for pseudobulk). Destroys cross-region coherence entirely, which is
#                    an input shape the encoder was never trained on (an aggressive,
#                    possibly-out-of-distribution null). Reported alongside, not as a
#                    silent substitute.
REGION_SHUFFLE_SCHEMES = ("shared", "independent")

__all__ = [
    "REGION_SHUFFLE_SCHEMES",
    "SHUFFLE_KINDS",
    "gene_axis_order_for_roster",
    "label_permutation_null",
    "loco_delta_r2_per_ct",
    "region_multi_slot_consistent",
    "region_path_matches_pseudobulk",
    "shuffle_chunk_batches",
    "shuffle_chunk_batches_multi_slot",
    "shuffle_gene_axis_within_donor_ct",
    "shuffle_marginal_matched",
]


# --------------------------------------------------------------------------- #
# array plumbing (torch batches in, torch batches out)
# --------------------------------------------------------------------------- #
def _as_f64(x) -> np.ndarray:
    arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    if arr.ndim != 3:
        raise ValueError(f"pseudobulk must be 3-D [n, n_cell_types, n_genes]; got {arr.shape}")
    return arr.astype(np.float64, copy=False)


def _as_f64_region(x) -> np.ndarray:
    """Like :func:`_as_f64` but for ``region_pseudobulk``'s 4-D ``[n, R, C, G]`` shape."""
    arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    if arr.ndim != 4:
        raise ValueError(
            f"region_pseudobulk must be 4-D [n, n_regions, n_cell_types, n_genes]; "
            f"got {arr.shape}"
        )
    return arr.astype(np.float64, copy=False)


def _mask_array(mask) -> np.ndarray:
    """``region_mask`` as a numpy array, accepting a tensor or an array.

    Container type must never decide whether the region path is shuffled: a check that
    conflates "this is numpy" with "there is no region mask" returns the roster
    unshuffled and produces a floor carrying the observed arm's region input.
    """
    return mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)


def _like(arr: np.ndarray, ref):
    """Return ``arr`` in ``ref``'s container/dtype/device (torch tensor or ndarray)."""
    if torch.is_tensor(ref):
        return torch.as_tensor(arr, dtype=ref.dtype).to(ref.device)
    return arr.astype(np.asarray(ref).dtype, copy=False)


# --------------------------------------------------------------------------- #
# (a) gene-axis permutation within (donor, CT)
# --------------------------------------------------------------------------- #
def shuffle_gene_axis_within_donor_ct(pseudobulk, rng: np.random.Generator):
    """Permute the GENE axis independently within each (donor, CT) row.

    Parameters
    ----------
    pseudobulk
        ``[n, n_cell_types, n_genes]`` tensor or array (the deployed shape is
        ``[n, 31, 4785]``).
    rng
        Seeded generator; the driver seeds it with the FOLD INDEX (P-floor).

    Returns
    -------
    Same container/dtype as the input, with each row ``[i, c, :]`` replaced by a
    permutation of itself. Each row's value MULTISET is preserved EXACTLY and each
    row stays with its own donor (no donor-axis permutation).
    """
    arr = _as_f64(pseudobulk)
    order = _gene_axis_order(arr.shape, rng)
    return _like(np.take_along_axis(arr, order, axis=2), pseudobulk)


def _gene_axis_order(shape, rng: np.random.Generator) -> np.ndarray:
    """The permutation matrix behind :func:`shuffle_gene_axis_within_donor_ct`.

    An independent random key per entry; argsort along the gene axis gives one
    independent permutation per (donor, CT) row. ``order[i, c, j]`` is the index of
    the gene that ends up in slot ``j``.

    Factored out so the shuffle and :func:`gene_axis_order_for_roster` cannot drift
    apart: they draw from the SAME generator call on the SAME shape and sort the same
    way, so a matched reference is guaranteed to line up with the shuffled data rather
    than merely be same-seeded. Pure code motion out of the shuffle, no arithmetic
    reordered, so the single-slot floor arm stays behaviourally identical.
    """
    return np.argsort(rng.random(shape), axis=2)


def gene_axis_order_for_roster(shape, *, seed: int) -> np.ndarray:
    """The exact permutation ``shuffle_chunk_batches(kind="gene_axis", seed=seed)`` applies.

    WHY THIS IS PUBLIC. Under a ZERO IG baseline the ``gene_axis`` floor needs nothing
    but the shuffled input: ``x_shuffled - 0`` IS the permuted ``x_real - 0``, so the
    attribution's input term is the real one with its gene labels moved. **Once the
    baseline moves off zero that identity breaks.** A shared unshuffled donor-mean
    reference turns the floor's input term into ``x_shuffled - mean_unshuffled``, a
    mismatched difference through which gene identity re-enters via the reference. That
    was MEASURED, not feared: the shuffled donor-mean arm stays abundance-coupled at
    +0.5398 against the zero-baseline shuffled arm's +0.3117, although its input carries
    no gene identity at all (EXP-249).

    Handing the caller the order lets a reference be permuted the same way, so the
    floor's input term becomes ``pi(x - mean)`` and the control means again what it meant.

    ``shape`` must be the CONCATENATED roster shape ``[n_roster, n_cell_types, n_genes]``
    that :func:`shuffle_chunk_batches` builds, not one batch's: the draw is made once over
    the whole roster so the chunking cannot reach it, and a per-batch shape would consume
    a different number of random values and yield a different permutation.

    ``seed`` is the FOLD INDEX (P-floor), matching the shuffle.
    """
    shape = tuple(int(s) for s in shape)
    if len(shape) != 3:
        raise ValueError(
            f"roster shape must be 3-D [n, n_cell_types, n_genes]; got {shape}"
        )
    return _gene_axis_order(shape, np.random.default_rng(seed))


# --------------------------------------------------------------------------- #
# (b) marginal-matched random input
# --------------------------------------------------------------------------- #
def shuffle_marginal_matched(pseudobulk, rng: np.random.Generator):
    """Independent random input matched to each (CT, gene) feature's mean and variance.

    See the module docstring for the exact construction and for why the per-feature
    donor-permutation reading is NOT used. With a single donor the feature standard
    deviation is 0 and the output is the (constant) feature mean, which preserves that
    degenerate marginal exactly.

    Parameters
    ----------
    pseudobulk
        ``[n, n_cell_types, n_genes]`` tensor or array. The moments are taken over the
        DONOR axis of whatever is passed, so a chunked roster must be matched as one
        array (see :func:`shuffle_chunk_batches`).
    rng
        Seeded generator; the driver seeds it with the FOLD INDEX (P-floor).
    """
    arr = _as_f64(pseudobulk)
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0)  # population sd (ddof=0), matched exactly below

    z = rng.standard_normal(arr.shape)
    z -= z.mean(axis=0)
    z_sd = z.std(axis=0)
    z = np.divide(z, z_sd, out=np.zeros_like(z), where=z_sd > 0)
    return _like(mu + sd * z, pseudobulk)


_SHUFFLE_FNS = {
    "gene_axis": shuffle_gene_axis_within_donor_ct,
    "marginal_matched": shuffle_marginal_matched,
}


# --------------------------------------------------------------------------- #
# batch application
# --------------------------------------------------------------------------- #
def region_path_matches_pseudobulk(batch: dict) -> bool:
    """True when ``region_pseudobulk`` is exactly the single-slot image of ``pseudobulk``.

    Generalizes over WHICH slot is populated (each SEA-AD region routes into its own
    native anatomical slot, e.g. LEC/MEC->EC, HIP->HC, not always PFC), reading the
    active slot per donor row from ``region_mask`` rather than assuming
    ``PFC_REGION_IDX``. Requires, per donor row, EXACTLY ONE active region slot, that
    slot's ``region_pseudobulk`` image equals that row's ``pseudobulk``, AND every other
    slot is all-zero (or that ``region_pseudobulk`` is absent). Only under that
    condition does writing the shuffled pseudobulk into that one active slot
    (:func:`_apply_pseudobulk`) shuffle the encoder's ENTIRE region path: a nonzero
    slot outside the active one -- or more than one active slot (the deployed ROSMAP
    regime) -- would survive the shuffle un-shuffled and contaminate the floor with
    real input structure. ``occlusion.occlude_ct_in_batch`` zeroes CT c across ALL
    region slots, so it is insensitive to this; the floor is not, which is why the
    caller must treat a False here as a hard stop rather than a recorded flag.
    """
    rpb = batch.get("region_pseudobulk")
    if not torch.is_tensor(rpb):
        return True
    mask = batch.get("region_mask")
    if not torch.is_tensor(mask) or not torch.all(mask.sum(dim=1) == 1):
        return False  # zero or multiple active slots per row (e.g. deployed ROSMAP)
    active_slot = mask.long().argmax(dim=1)  # [B], the one True slot per row
    rows = torch.arange(rpb.shape[0])
    if not torch.equal(rpb[rows, active_slot], batch["pseudobulk"]):
        return False
    rpb_other = rpb.clone()
    rpb_other[rows, active_slot] = 0.0
    return bool(torch.all(rpb_other == 0).item())


def _apply_pseudobulk(batch: dict, pb_new) -> dict:
    """Shallow-copy ``batch`` with ``pseudobulk`` (and its active region slot) replaced.

    Mirrors ``occlusion.occlude_ct_in_batch``: every other key (``cell_data`` /
    ``cell_offsets`` / ``ccc_edge_*`` / ``cell_type_mask`` / ``cognition`` /
    ``metadata`` / ``subject_ids``) passes through by reference, UNCHANGED, and the
    input batch is never mutated. ``region_pseudobulk``'s active slot (per donor row,
    from ``region_mask``, the region's own native anatomical slot, not always PFC)
    carries the donor's pseudobulk, so it is updated with the same shuffled values to
    keep the encoder's region path consistent with its pseudobulk path.

    TWO CLASSES OF CALLER, with different licences, and only the first gets a valid
    ``region_pseudobulk`` back. The occlusion floor driver calls
    :func:`region_path_matches_pseudobulk` first and hard-stops on False, so by the time
    it reaches here exactly one slot per row is active and ``region_mask`` is trusted
    without re-validating. Every attribution producer reaching this through
    ``captum_composite_attribution.apply_input_shuffle`` (the gradient trio and the
    attention family alike, which import that one helper rather than restating it) calls
    :func:`shuffle_chunk_batches` on DEPLOYED multi-slot ROSMAP batches with no such
    precondition: each returned batch's ``region_pseudobulk`` then has only its FIRST
    active slot overwritten (``argmax`` picks one) while its other active slots keep real
    UNSHUFFLED data.

    That is licensed by a PROPERTY of those callers rather than by their names: each one
    reads ``pseudobulk`` alone and REBUILDS the region tensor from it, so the invalid
    image is never consumed. Both rebuilds are pinned by tests, because a comment cannot
    notice when someone starts consuming the returned tensor. Any future caller that
    CONSUMES the returned ``region_pseudobulk`` must establish the single-slot
    precondition first.
    """
    out = dict(batch)
    out["pseudobulk"] = pb_new
    rpb = batch.get("region_pseudobulk")
    # ABSENCE, not container type, licenses leaving the region tensor alone. A
    # `torch.is_tensor` test here silently becomes a feature flag the moment any caller
    # hands this a numpy roster, which is exactly how D169 left a DEPLOYED floor with a
    # fully unshuffled region path for months. The sibling multi-slot helper was fixed;
    # this one carried the same shape until 2026-08-05.
    if rpb is None:
        return out
    mask = batch.get("region_mask")
    if mask is None:
        # Writing into PFC_REGION_IDX regardless would put the shuffled values in a slot
        # that may not be the donor's active one, so a floor built this way would carry
        # real unshuffled biology in the slot the model reads. Refuse instead of guessing.
        raise ValueError(
            "batch carries 'region_pseudobulk' but no 'region_mask', so the active slot "
            "is unknown; writing into PFC_REGION_IDX would place the shuffled values in "
            "a slot that may not be active. Supply 'region_mask'."
        )
    rpb_t = rpb if torch.is_tensor(rpb) else torch.as_tensor(np.asarray(rpb))
    mask_t = mask if torch.is_tensor(mask) else torch.as_tensor(np.asarray(mask))
    rpb_mod = rpb_t.clone()
    active_slot = mask_t.long().argmax(dim=1)
    rpb_mod[torch.arange(rpb_t.shape[0]), active_slot] = _like(pb_new, rpb_mod)
    out["region_pseudobulk"] = rpb_mod
    return out


def _resolve_kind(kind: str):
    if kind not in _SHUFFLE_FNS:
        raise ValueError(
            f"unknown shuffle kind {kind!r}; expected one of {SHUFFLE_KINDS} "
            "(donor-permutation is ruled out by P-floor)"
        )
    return _SHUFFLE_FNS[kind]


def shuffle_chunk_batches(chunk_batches: Sequence[dict], kind: str, *, seed: int) -> list[dict]:
    """Shuffle a batched/chunked roster as ONE array, then split back into batches.

    Batching is an execution artifact on BOTH cohorts: ROSMAP arrives as the canonical
    24-donor NPT inference batches and SEA-AD as the encoder-memory donor-chunks. The
    shuffle must not inherit either split, for two reasons that both corrupt the floor:

      * ``marginal_matched`` takes its moments over whatever donor axis it is handed, so
        a per-batch call would preserve a 24-donor slice's per-(CT,gene) mean/variance
        (and a ragged tail batch's, where a 31x4785 variance estimate is meaningless)
        instead of the fold roster's.
      * the shuffles are seeded with the fold index, so a per-batch call would hand every
        batch of a fold the SAME rng stream and hence the SAME permutation matrix /
        standardised draw, replicating one shuffle across the roster and understating the
        floor's sampling spread.

    Concatenating in batch order, shuffling ONCE with ``default_rng(seed)``, then slicing
    back by the original sizes avoids both. There is deliberately no per-batch entry
    point.

    ``seed`` is the FOLD INDEX (P-floor).
    """
    if not chunk_batches:
        raise ValueError("chunk_batches is empty; nothing to shuffle")
    fn = _resolve_kind(kind)
    sizes = [int(cb["pseudobulk"].shape[0]) for cb in chunk_batches]
    ref = chunk_batches[0]["pseudobulk"]
    full = np.concatenate([_as_f64(cb["pseudobulk"]) for cb in chunk_batches], axis=0)
    shuffled = _as_f64(fn(full, np.random.default_rng(seed)))
    out: list[dict] = []
    start = 0
    for cb, n in zip(chunk_batches, sizes):
        out.append(_apply_pseudobulk(cb, _like(shuffled[start : start + n], ref)))
        start += n
    return out


# --------------------------------------------------------------------------- #
# ROSMAP multi-slot region shuffle
#
# ROSMAP's REAL region_pseudobulk carries several populated slots per donor (the
# deployed regime region_path_matches_pseudobulk/_apply_pseudobulk deliberately reject).
# These functions are INTENTIONALLY separate from (do not modify or refactor) the
# single-slot functions above: the single-slot path is G1-anchored and already used for
# every published SEA-AD result, so it must stay byte-identical. A little duplicated
# math here is the safer trade.
# --------------------------------------------------------------------------- #
def region_multi_slot_consistent(batch: dict) -> bool:
    """True when ``region_pseudobulk`` is a well-formed MULTI-slot image.

    Unlike :func:`region_path_matches_pseudobulk` (which requires EXACTLY one active
    slot), this accepts however many slots ``region_mask`` marks active -- the deployed
    ROSMAP regime. One invariant is checked: every INACTIVE slot is exactly zero (the
    contamination guard -- an inactive slot secretly carrying nonzero data would survive
    any shuffle un-shuffled).

    ``pseudobulk`` is NOT required to equal ``region_pseudobulk``'s PFC slot, even when
    PFC is active. For a genuinely multi-region donor the two are DIFFERENT quantities by
    construction, not a data-pipeline inconsistency: ``pseudobulk``
    (``datasets._compute_pseudobulk``) pools over ALL of the donor's cells across every
    region, while ``region_0_pseudobulk`` (``datasets._compute_pseudobulk_by_region``)
    pools over PFC's cells only. Over 300 sampled ROSMAP donor ``.pt`` files, 32/34
    multi-region donors with an explicit PFC region key differ from ``pseudobulk`` by up
    to ~6 units on the log1p(CP10k) scale, which is not float noise, so asserting the
    equality would hard-stop on essentially every real ROSMAP batch. The single-region
    fallback in ``collate.py``'s ``_assemble_region_tensors`` does NOT license the
    equality either: it applies only when a donor HAS no explicit PFC region key, i.e. is
    effectively single-region. The shuffle itself (:func:`shuffle_multi_slot`) does not
    assume the equality -- it always draws each active region slot's moments from that
    slot's OWN data. ``pseudobulk`` is shuffled independently (it drives the BASE
    target's TabPFN query on its own, whether or not PFC happens to be active for that
    donor).
    """
    rpb = batch.get("region_pseudobulk")
    if rpb is None:
        return True
    mask = batch.get("region_mask")
    if mask is None:
        return False
    # One masked comparison over the whole tensor rather than a per-region loop, which
    # cost one device sync per (donor, region).
    inactive = ~torch.as_tensor(mask, dtype=torch.bool, device=rpb.device)
    return bool(torch.all(rpb[inactive] == 0).item())


def _gene_axis_order(shape, rng: np.random.Generator) -> np.ndarray:
    """The independent per-(donor,CT) gene-position permutation order (argsort key)."""
    return np.argsort(rng.random(shape), axis=2)


def _apply_gene_axis_order(arr: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Reorder ``arr``'s gene axis by a precomputed ``order`` (own draw or a shared one)."""
    return np.take_along_axis(arr, order, axis=2)


def _standardize(z: np.ndarray) -> np.ndarray:
    """Re-center/re-scale ``z`` to EXACT zero mean / unit variance over its axis-0."""
    mu = z.mean(axis=0)
    sd = z.std(axis=0)
    out = z - mu
    return np.divide(out, sd, out=np.zeros_like(out), where=sd > 0)


def _marginal_matched_from_z(sub_arr: np.ndarray, z_subset: np.ndarray) -> np.ndarray:
    """Rescale an EXACTLY-standardized ``z_subset`` to ``sub_arr``'s own mean/std
    (axis-0). ``z_subset`` must already satisfy zero-mean/unit-variance over that SAME
    axis (:func:`_standardize` applied to the matching rows), so the result preserves
    ``sub_arr``'s per-feature mean and variance EXACTLY -- the P-floor invariant --
    whether ``z_subset`` was freshly drawn for this subset (independent scheme) or is a
    restandardized SLICE of a larger shared draw (shared scheme, see
    :func:`shuffle_multi_slot`).
    """
    mu = sub_arr.mean(axis=0)
    sd = sub_arr.std(axis=0)
    return mu + sd * z_subset


def shuffle_multi_slot(
    pseudobulk,
    region_pseudobulk,
    region_mask,
    kind: str,
    rng: np.random.Generator,
    *,
    scheme: str,
):
    """Shuffle ``pseudobulk`` + EVERY active ``region_pseudobulk`` slot (ROSMAP).

    ``region_mask`` is READ-ONLY (never shuffled: which slots are active is a donor-level
    fact, not shuffled structure). See :data:`REGION_SHUFFLE_SCHEMES` for what "shared"
    (one random key per (donor,CT), reused across every active slot + pseudobulk) vs
    "independent" (a separate key per (donor,region,CT) and for pseudobulk) means, and
    the module-level comment for why "shared" is PRIMARY.

    For ``marginal_matched``, a slot's per-(CT,gene) mean/std are computed over ONLY the
    donor rows where that slot is active (mirroring the single-slot function computing
    moments "over the donor axis of whatever is passed" -- here, that axis is the slot's
    own active subset). Under "shared", the one drawn z is RESTANDARDIZED to exact
    zero-mean/unit-variance within each slot's active subset before rescaling
    (:func:`_standardize`), so moment-preservation is exact for every slot despite the
    z PATTERN being shared -- the same discrete-relabelling idea ``gene_axis``'s shared
    ORDER already embodies, adapted to a continuous draw.

    Returns ``(pb_new, rpb_new)`` as numpy float64 arrays (the driver re-wraps into the
    batch's tensor container via :func:`_apply_multi_slot`).
    """
    if kind not in SHUFFLE_KINDS:
        raise ValueError(f"unknown shuffle kind {kind!r}; expected one of {SHUFFLE_KINDS}")
    if scheme not in REGION_SHUFFLE_SCHEMES:
        raise ValueError(
            f"unknown region_shuffle_scheme {scheme!r}; expected one of "
            f"{REGION_SHUFFLE_SCHEMES}"
        )
    pb = _as_f64(pseudobulk)
    shape = pb.shape  # [n, C, G]

    if kind == "gene_axis":
        shared_order = _gene_axis_order(shape, rng) if scheme == "shared" else None
        pb_order = shared_order if scheme == "shared" else _gene_axis_order(shape, rng)
        pb_new = _apply_gene_axis_order(pb, pb_order)
    else:
        shared_z = _standardize(rng.standard_normal(shape)) if scheme == "shared" else None
        pb_z = shared_z if scheme == "shared" else _standardize(rng.standard_normal(shape))
        pb_new = _marginal_matched_from_z(pb, pb_z)

    # ABSENCE, not container type, licenses returning the region tensor untouched. Both
    # arguments are accepted as tensors or as arrays.
    if region_pseudobulk is None or region_mask is None:
        return pb_new, (
            None if region_pseudobulk is None else _as_f64_region(region_pseudobulk).copy()
        )

    rpb = _as_f64_region(region_pseudobulk)
    mask = _mask_array(region_mask)
    rpb_new = rpb.copy()
    n_regions = rpb.shape[1]
    for r in range(n_regions):
        active = mask[:, r].astype(bool)
        if not active.any():
            continue
        slot_active = rpb[active, r]  # [n_active, C, G] -- this slot's REAL data only
        if kind == "gene_axis":
            order = (
                shared_order[active] if scheme == "shared"
                else _gene_axis_order(slot_active.shape, rng)
            )
            rpb_new[active, r] = _apply_gene_axis_order(slot_active, order)
        else:
            z_local = (
                _standardize(shared_z[active]) if scheme == "shared"
                else _standardize(rng.standard_normal(slot_active.shape))
            )
            rpb_new[active, r] = _marginal_matched_from_z(slot_active, z_local)
    return pb_new, rpb_new


def _apply_multi_slot(batch: dict, pb_new: np.ndarray, rpb_new) -> dict:
    """Shallow-copy ``batch`` with ``pseudobulk`` + the full ``region_pseudobulk``
    replaced (the multi-slot counterpart of :func:`_apply_pseudobulk`). Every other key
    passes through by reference, UNCHANGED; the input batch is never mutated.
    """
    out = dict(batch)
    out["pseudobulk"] = _like(pb_new, batch["pseudobulk"])
    # Absence, not container type: see :func:`_mask_array`.
    if rpb_new is not None and batch.get("region_pseudobulk") is not None:
        out["region_pseudobulk"] = _like(rpb_new, batch["region_pseudobulk"])
    return out


def shuffle_chunk_batches_multi_slot(
    chunk_batches: Sequence[dict], kind: str, *, scheme: str, seed: int
) -> list[dict]:
    """Multi-slot counterpart of :func:`shuffle_chunk_batches` (ROSMAP only).

    Concatenates the roster, shuffles ONCE with ``default_rng(seed)`` (the FOLD INDEX,
    P-floor), then slices back -- identical rationale to the single-slot function (a
    per-batch shuffle would mis-scope ``marginal_matched``'s moments and replicate one
    draw across the roster).
    """
    if not chunk_batches:
        raise ValueError("chunk_batches is empty; nothing to shuffle")
    sizes = [int(cb["pseudobulk"].shape[0]) for cb in chunk_batches]
    ref_pb = chunk_batches[0]["pseudobulk"]
    ref_rpb = chunk_batches[0].get("region_pseudobulk")
    full_pb = np.concatenate([_as_f64(cb["pseudobulk"]) for cb in chunk_batches], axis=0)
    # Decided over EVERY batch, not from the first. A roster whose batches disagree about
    # whether they carry a region path would otherwise either drop the region shuffle for
    # all of them (first batch lacks it) or raise a bare KeyError further down (first
    # batch has it), and both outcomes are a floor that silently covers less than it
    # claims. Absence, not container type, is the question here as it is in
    # :func:`shuffle_multi_slot`.
    present = {cb.get("region_pseudobulk") is not None for cb in chunk_batches}
    if len(present) != 1:
        raise ValueError(
            "chunk_batches disagree about whether they carry 'region_pseudobulk'; the "
            "region path would be shuffled for some donors and left real for others, "
            "which is a partially-observed floor"
        )
    has_rpb = present.pop()
    full_rpb = (
        np.concatenate([_as_f64_region(cb["region_pseudobulk"]) for cb in chunk_batches], axis=0)
        if has_rpb else None
    )
    full_mask = (
        np.concatenate([_mask_array(cb["region_mask"]) for cb in chunk_batches], axis=0)
        if has_rpb else None
    )
    pb_shuf, rpb_shuf = shuffle_multi_slot(
        full_pb, full_rpb, full_mask, kind, np.random.default_rng(seed), scheme=scheme
    )
    out: list[dict] = []
    start = 0
    for cb, n in zip(chunk_batches, sizes):
        pb_slice = _like(pb_shuf[start : start + n], ref_pb)
        rpb_slice = (
            _like(rpb_shuf[start : start + n], ref_rpb) if has_rpb else None
        )
        out.append(_apply_multi_slot(cb, pb_slice, rpb_slice))
        start += n
    return out


# --------------------------------------------------------------------------- #
# Label-permutation null (P12)
# --------------------------------------------------------------------------- #
def label_permutation_null(
    scores,
    labels,
    *,
    n_perm: int = 1000,
    seed: int = 0,
    stat_fn: Callable,
    shared_labels: bool = False,
) -> dict:
    """Add-one upper-tail permutation null over the OUTCOME labels (P12).

    The attributed quantity is held FIXED and only the labels move, exactly as in
    ``transport_permutation_null.permutation_null`` (a zero-shot predictor does not
    depend on the labels, and neither do the cached LOCO/CMI/Wasserstein predictions),
    so no re-inference is needed. The p-value is the add-one upper-tail form reused
    verbatim from that module (``_add_one_upper_p``): larger statistic = more
    important, and non-finite null draws count as exceedances.

    Parameters
    ----------
    scores
        Whatever fixed quantity ``stat_fn`` needs (an array, or a container of
        per-fold prediction arrays). Passed through untouched.
    labels
        Either a 1-D label array (permuted as a whole) or a SEQUENCE of label arrays
        (the per-fold case), permuted per ``shared_labels``.
    n_perm
        Number of draws; ``>= 1000`` is required (P12), reusing the transport null's
        minimum.
    seed
        Permutation RNG seed (deterministic).
    stat_fn
        ``stat_fn(scores, labels) -> float or 1-D array``. Called ONCE on the observed
        labels and once per draw on the permuted labels.
    shared_labels
        How a SEQUENCE of per-fold label arrays is permuted, which must match how the
        folds relate to the cohort:

          * ``False`` (default, the ROSMAP case) -- each fold's labels are permuted
            INDEPENDENTLY. The folds PARTITION the cohort, so each carries its own
            donors and an independent within-fold permutation is the correct stratified
            permutation.
          * ``True`` (the SEA-AD case) -- ONE donor permutation is drawn and applied to
            EVERY fold. All folds carry the IDENTICAL roster (only the scoring
            checkpoint differs), so the observed per-fold statistics are strongly
            correlated. Permuting each fold independently would decorrelate them and
            shrink the null s.d. of their mean by roughly sqrt(n_folds), making the p
            anti-conservative; a SHARED permutation preserves the cross-fold correlation
            (the EXP-073 shared-permutation lesson) and keeps the null honestly wide.
            All label arrays must therefore have the same length.

    Returns
    -------
    dict
        ``{"obs", "null", "p", "n_perm"}``. For a scalar statistic ``obs``/``p`` are
        floats and ``null`` is ``[n_perm]``; for a length-K vector statistic ``obs``
        and ``p`` are ``[K]`` and ``null`` is ``[n_perm, K]`` (the add-one p is applied
        per element).
    """
    if n_perm < _MIN_PERM:
        raise ValueError(
            f"label_permutation_null requires n_perm >= {_MIN_PERM} draws for a stable "
            f"add-one empirical p (P12); got n_perm={n_perm}."
        )
    is_sequence = isinstance(labels, (list, tuple))
    if shared_labels:
        if not is_sequence:
            raise ValueError(
                "shared_labels=True requires a sequence of per-fold label arrays "
                "(one shared permutation applied to every fold)"
            )
        sizes = {int(np.asarray(a).shape[0]) for a in labels}
        if len(sizes) != 1:
            raise ValueError(
                f"shared_labels=True requires every fold's labels to have the same "
                f"length (the shared roster); got lengths {sorted(sizes)}"
            )

    obs = np.asarray(stat_fn(scores, labels), dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_perm,) + obs.shape, dtype=np.float64)
    for i in range(n_perm):
        if shared_labels:
            order = rng.permutation(int(np.asarray(labels[0]).shape[0]))
            permuted = [np.asarray(a)[order] for a in labels]
        elif is_sequence:
            permuted = [rng.permutation(np.asarray(a)) for a in labels]
        else:
            permuted = rng.permutation(np.asarray(labels))
        draws[i] = np.asarray(stat_fn(scores, permuted), dtype=np.float64)

    if obs.ndim == 0:
        return {
            "obs": float(obs),
            "null": draws,
            "p": _add_one_upper_p(draws, float(obs), n_perm),
            "n_perm": n_perm,
        }
    p = np.array(
        [_add_one_upper_p(draws[:, k], float(obs[k]), n_perm) for k in range(obs.shape[0])],
        dtype=np.float64,
    )
    return {"obs": obs, "null": draws, "p": p, "n_perm": n_perm}


# --------------------------------------------------------------------------- #
# LOCO statistic (the label-perm null's estimand)
# --------------------------------------------------------------------------- #
def loco_delta_r2_per_ct(
    true_y_folds: Sequence[np.ndarray],
    canonical_folds: Sequence[np.ndarray],
    loco_folds: Sequence[np.ndarray],
    r2_fn: Callable,
    canonical_mean_r2: float | None = None,
) -> np.ndarray:
    """Per-CT ``delta_r2_vs_canonical`` = mean-over-folds LOCO R2 minus mean-over-folds canonical R2.

    Reproduces ``run_loco_zero_out._delta_r2_fields`` exactly (``float(np.mean(loco_r2_ct))
    - float(np.mean(canon_r2_t))``, plain mean not nanmean), so the permutation null is
    computed on the SAME estimand the LOCO run reports. ``r2_fn`` is REQUIRED and takes
    ``(true_y, pred) -> float``; the driver passes LOCO's own masked R2 so the
    finite-cognition masking recipe is never re-derived here.

    Parameters
    ----------
    true_y_folds, canonical_folds
        Per-fold ``[N_f]`` outcome and canonical-composite prediction arrays.
    loco_folds
        Per-fold ``[N_f, C]`` per-CT composite predictions.
    canonical_mean_r2
        Pre-computed ``mean over folds`` canonical R2 for THESE labels. LOCO targets
        share a canonical composite (base and true_composite always; all three on the
        SEA-AD path), so a caller scoring several targets against the same labels can
        compute the canonical term once and pass it in instead of recomputing it per
        target per permutation draw. When None it is computed here from
        ``canonical_folds``.
    """
    canon = (
        float(np.mean([r2_fn(y, p) for y, p in zip(true_y_folds, canonical_folds)]))
        if canonical_mean_r2 is None
        else float(canonical_mean_r2)
    )
    n_ct = int(np.asarray(loco_folds[0]).shape[1])
    return np.array(
        [
            float(np.mean([r2_fn(y, np.asarray(l)[:, c])
                           for y, l in zip(true_y_folds, loco_folds)]))
            - canon
            for c in range(n_ct)
        ],
        dtype=np.float64,
    )
