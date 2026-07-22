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
      full input-independence.

Both are seeded with the FOLD INDEX (P-floor) and neither permutes the DONOR axis:
donor-permutation is ruled out because relabelling donors is a no-op on a
subject-averaged per-CT importance vector (design section 6). Shuffle (a) leaves every
donor's row in place and reorders only within it; shuffle (b) draws fresh values and so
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
  that is intended (full input-independence) and is the off-manifold hazard the design
  already carries as a caveat.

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

__all__ = [
    "SHUFFLE_KINDS",
    "label_permutation_null",
    "loco_delta_r2_per_ct",
    "region_path_matches_pseudobulk",
    "shuffle_chunk_batches",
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
    # An independent random key per entry; argsort along the gene axis gives one
    # independent permutation per (donor, CT) row.
    order = np.argsort(rng.random(arr.shape), axis=2)
    return _like(np.take_along_axis(arr, order, axis=2), pseudobulk)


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

    Generalizes over WHICH slot is populated (D28: SEA-AD now routes each region into
    its native anatomical slot, e.g. LEC/MEC->EC, HIP->HC, not always PFC), reading the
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
    from ``region_mask`` -- D28: the region's native anatomical slot, not always PFC)
    carries the donor's pseudobulk, so it is updated with the same shuffled values to
    keep the encoder's region path consistent with its pseudobulk path. Only called
    after :func:`region_path_matches_pseudobulk` has confirmed exactly one active slot
    per row, so ``region_mask`` is trusted here without re-validating.
    """
    out = dict(batch)
    out["pseudobulk"] = pb_new
    rpb = batch.get("region_pseudobulk")
    if torch.is_tensor(rpb):
        mask = batch.get("region_mask")
        rpb_mod = rpb.clone()
        if torch.is_tensor(mask):
            active_slot = mask.long().argmax(dim=1)
            rpb_mod[torch.arange(rpb.shape[0]), active_slot] = pb_new
        else:
            rpb_mod[:, PFC_REGION_IDX] = pb_new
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
    ``(true_y, pred) -> float``; the driver passes LOCO's own masked R2 so the D19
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
