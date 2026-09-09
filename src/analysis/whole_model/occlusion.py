"""Prediction-change occlusion (Delta y-hat), 3 targets, per-CT (whole-model Phase 2, Task 2.1).

Prediction-change occlusion measures how the DEPLOYED model's own prediction moves
when a cell type's pseudobulk is zeroed, scored against the UNOCCLUDED prediction
(NOT the label):

    Delta(subject, c) = pred(CT-c-zeroed)(subject) - pred(unoccluded)(subject)

for three targets, each a SEPARATE characterization (design section 3a, not an
additive decomposition):

  * base ``y_base``     -- TabPFN V2_6, in-context (P4). Fit the fold regressor ONCE
                           on the ROSMAP fold-train context (top-2000 feature-set-"A"
                           columns, ``cogn_global`` labels, raw bracket, V2_6,
                           ``ignore_pretraining_limits=False``), then predict the
                           unoccluded query + one CT-occluded query per cell type with
                           the ALREADY-FIT regressor (context unchanged): zero the
                           pseudobulk row -> ``flatten_to_feature_set_A`` ->
                           ``select_top_k`` -> predict. Delta = occ - unocc.
  * residual ``f_hat_1`` -- the deployed encoder+head forward. Clone the batch, zero
                           ``pseudobulk[:, c, :]`` AND ``region_pseudobulk[:, :, c, :]``,
                           forward, read ``out["prediction"]`` (= f_hat_1, the residual
                           sum, NOT yet composite with y_base). Delta = occ - unocc.
  * composite ``y_hat``  -- ``y_hat = y_base + f_hat_1`` so
                           ``Delta_composite = Delta_base + Delta_residual`` per subject,
                           aligned by subject id.

Per-CT importance = mean over subjects of ``|Delta|`` (:func:`per_ct_importance_from_deltas`).

Cohort ensemble (handled by the driver, not here):
  * ROSMAP -- the 5 folds PARTITION the cohort; each subject's base + residual come
    from the ONE fold where it is validation (out-of-fold). Concatenate per-subject
    deltas across folds; no fold-averaging.
  * SEA-AD -- every ROSMAP-trained fold scores the FULL region roster; the ensemble is
    the per-donor MEAN over the 5 folds (:func:`ensemble_mean_over_folds`), matching
    EXP-074 + the D12 fold-multiplicity carry-forward.

FAITHFULNESS CAVEAT (pinned decision D14 -- carry to the Phase-5 interpretation):
the perturbation is PSEUDOBULK-ONLY. "Occlude CT c" zeros ONLY the pseudobulk row c
(and, for the encoder, the ``region_pseudobulk`` row c so the encoder's region path is
consistent). It does NOT remove CT c from ``cell_data`` / ``cell_offsets`` /
``ccc_edge_*`` / ``cell_type_mask``. This keeps the occlusion COMPARABLE to the
gradient / IG methods, which attribute f_hat_1 with respect to the pseudobulk ONLY
(``captum_composite_attribution`` holds those same inputs fixed via
``set_fixed_inputs``). The residual occlusion therefore measures the encoder's HGT-
pathway sensitivity to zeroing CT c's pseudobulk, NOT a complete CT removal: CT c's
cells persist in ``cell_data`` (the cell-transformer branch) and its CCC edges persist
in the graph. Do NOT over-claim Delta_residual as full CT ablation (LOCO, Task 2.2, is
the necessity-side complement).

Metadata: the residual forward uses the DEPLOYED forward (``model(batch)``), which
reads the batch's real FiLM metadata via ``_get_metadata`` -- identical to the LOCO
re-inference path (Task 2.2). Because Delta = occ - unocc and metadata is CONSTANT
across the occlusion (only the pseudobulk changes), the FiLM conditioning contributes
the same modulation to both terms and is near-identity anyway (canonical FiLM weights
~0.02), so the choice of real-vs-zero metadata is immaterial to Delta up to that near-
identity.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch

from sklearn.ensemble import RandomForestRegressor

from scripts.resdec_mhe.interpretability._fold_loader import move_batch_to_device
from scripts.resdec_mhe.tabpfn._helpers import build_regressor, predict_with_sigma
from src.baselines.rf_defaults import RF_KWARGS
from src.analysis.replication.base_transport import (
    flatten_to_feature_set_A,
    select_top_k,
)

# Task 2.1 uses the raw bracket only (P4); the raw + scale-align brackets are Task 2.6.
DEFAULT_BASE_BRACKET = "raw"


# --------------------------------------------------------------------------- #
# Perturbation primitives (pseudobulk-only; D14)
# --------------------------------------------------------------------------- #
def zero_ct_pseudobulk(pseudobulk: np.ndarray, ct: int) -> np.ndarray:
    """Return a COPY of ``pseudobulk`` with cell-type row ``ct`` zeroed.

    ``pseudobulk`` is ``[n, n_cell_types, n_genes]``; only ``[:, ct, :]`` is set to 0.
    The input array is not mutated.
    """
    occ = np.array(pseudobulk, copy=True)
    occ[:, ct, :] = 0.0
    return occ


def occlude_ct_in_batch(batch: dict, ct: int) -> dict:
    """Return a batch with cell-type ``ct`` zeroed in the pseudobulk paths ONLY.

    Shallow-copies ``batch`` (so callers' references to the other keys are shared, not
    duplicated), then CLONES and zeroes ``pseudobulk[:, ct, :]`` and, when present,
    ``region_pseudobulk[:, :, ct, :]``. Every other key (``cell_data`` /
    ``cell_offsets`` / ``ccc_edge_*`` / ``cell_type_mask`` / ``cognition`` /
    ``metadata`` / ``subject_ids`` / ...) is passed through by reference, UNCHANGED
    (D14: CT c's cells + CCC edges persist). The input ``batch`` is not mutated.
    """
    occ = dict(batch)
    pb = batch["pseudobulk"]
    pb_mod = pb.clone()
    pb_mod[:, ct, :] = 0.0
    occ["pseudobulk"] = pb_mod

    rpb = batch.get("region_pseudobulk")
    if torch.is_tensor(rpb):
        rpb_mod = rpb.clone()
        rpb_mod[:, :, ct, :] = 0.0  # [B, n_regions, n_cell_types, n_genes]
        occ["region_pseudobulk"] = rpb_mod
    return occ


def occlude_region_in_batch(batch: dict, region: int, *, drop_from_mask: bool = True) -> dict:
    """Return a batch with brain region ``region`` removed from the pseudobulk paths.

    THE REGION ANALOGUE OF :func:`occlude_ct_in_batch`, and the two differ in one way that
    matters. A cell type is zeroed while its mask entry STAYS, because the cells are still in
    the donor's tissue and only their pseudobulk contribution is removed. A region is a separate
    piece of tissue: the counterfactual a reader means by "without this region" is the one where
    the region was never dissected, which is exactly how the 452 single-region donors are already
    represented. So ``drop_from_mask`` defaults True and clears ``region_mask[:, region]``, which
    makes ``RegionHandler`` exclude it from the weighted mean rather than average a block of
    zeros in.

    Pass ``drop_from_mask=False`` for the other question, "this region was sampled and carries
    nothing", which is the convention the cell-type instrument uses. Both are reported, because
    they are different interventions and the difference between them is itself informative.

    Shallow-copies ``batch``; clones only the tensors it changes. The input is not mutated.
    """
    occ = dict(batch)
    rpb = batch.get("region_pseudobulk")
    if not torch.is_tensor(rpb):
        raise ValueError("batch carries no region_pseudobulk, so a region cannot be occluded; "
                         "single-region batches are auto-expanded upstream and reach here as "
                         "[B, n_regions, n_cell_types, n_genes]")
    if not 0 <= region < rpb.shape[1]:
        raise ValueError(f"region {region} outside 0..{rpb.shape[1] - 1}")
    rpb_mod = rpb.clone()
    rpb_mod[:, region, :, :] = 0.0
    occ["region_pseudobulk"] = rpb_mod

    if drop_from_mask:
        rm = batch.get("region_mask")
        if torch.is_tensor(rm):
            rm_mod = rm.clone()
            rm_mod[:, region] = False if rm_mod.dtype == torch.bool else 0
            occ["region_mask"] = rm_mod
    return occ


def shuffle_region_across_donors(batch: dict, region: int, rows, perm) -> dict:
    """Give each donor another donor's block for the SAME region.

    THE NULL that makes a region-occlusion shift readable. Zeroing a region removes both the
    donor-specific content and one region's worth of input magnitude at once, so a shift alone
    does not say the model read anything about THIS donor. Permuting the region-``region`` block
    among the donors who carry it holds the region, the amount of input and its marginal
    distribution exactly fixed, and destroys only the donor-specific content a real signal needs.
    The mask is untouched: every participating donor still carries the region.

    ``rows`` are the participating row indices and ``perm`` is their reordering, so row
    ``rows[i]`` receives the block of row ``perm[i]``. Rows outside ``rows`` pass through.
    Shallow-copies ``batch`` and clones only ``region_pseudobulk``; the input is not mutated.
    """
    occ = dict(batch)
    rpb = batch.get("region_pseudobulk")
    if not torch.is_tensor(rpb):
        raise ValueError("batch carries no region_pseudobulk, so a region cannot be shuffled")
    if not 0 <= region < rpb.shape[1]:
        raise ValueError(f"region {region} outside 0..{rpb.shape[1] - 1}")
    r_idx = torch.as_tensor(rows, dtype=torch.long, device=rpb.device).reshape(-1)
    p_idx = torch.as_tensor(perm, dtype=torch.long, device=rpb.device).reshape(-1)
    if r_idx.numel() != p_idx.numel():
        raise ValueError(f"{r_idx.numel()} rows against {p_idx.numel()} permuted positions")
    if r_idx.numel() and sorted(r_idx.tolist()) != sorted(p_idx.tolist()):
        raise ValueError("perm must be a reordering of rows, not a different donor set")

    rpb_mod = rpb.clone()
    rpb_mod[r_idx, region] = rpb[p_idx, region]
    occ["region_pseudobulk"] = rpb_mod
    return occ


# --------------------------------------------------------------------------- #
# BASE occlusion (P4): fit-once, predict-many
# --------------------------------------------------------------------------- #
class StackedTabPFNRandomForest:
    """The ``(y_tabpfn + y_rf) / 2`` base the cogn_residual panel arms deploy.

    Those arms point ``data.tabpfn_outer_dir`` at a stacked cache, so occluding their base
    has to move both halves. A TabPFN-only recompute reproduces such a cache at Spearman
    0.834 against the 0.999 base self-check, which is the shared TabPFN half and not drift.
    Both halves are fitted on the same context and the same top-k columns the cache was
    built from, so the composition here is the one that produced it.

    Sigma is not carried: occlusion deltas are prediction differences, and the cache's own
    sigma rule (element-wise max over two non-homogeneous spreads) has no delta analogue.
    """

    def __init__(self, *, device, seed, ignore_pretraining_limits, model_version):
        self._tabpfn = build_regressor(
            device=device, seed=seed,
            ignore_pretraining_limits=ignore_pretraining_limits,
            model_version=model_version,
        )
        # The deployed RF_KWARGS carry n_jobs=-1, which asks joblib for a thread per core on every
        # fit and predict. An occlusion driver makes thousands of those calls, and on a loaded host
        # the pool creation fails and joblib's own cleanup masks it as an AttributeError rather than
        # a thread error. n_jobs is a REASSOCIATION here, not a method change: the trees are seeded
        # by random_state and only the averaging order moves, measured at max|diff| 2.776e-17
        # against n_jobs=-1 on a 412 x 2000 fit. Every other RF_KWARGS entry is used as deployed.
        self._rf = RandomForestRegressor(**{**RF_KWARGS, "n_jobs": RF_N_JOBS})

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self._tabpfn.fit(X, y)
        self._rf.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X)
        mean, _sigma = predict_with_sigma(self._tabpfn, X)
        return (np.asarray(mean) + np.asarray(self._rf.predict(X))) / 2.0


def stacked_base_predict(reg, X_topk: np.ndarray) -> np.ndarray:
    """Base prediction for :class:`StackedTabPFNRandomForest`, which averages internally."""
    return np.asarray(reg.predict(X_topk))


BASE_ESTIMATORS = ("tabpfn", "stacked")
# Threads for the stacked base's RandomForest half; see StackedTabPFNRandomForest.
RF_N_JOBS = 1


def base_estimator_kwargs(name: str) -> dict:
    """``regressor_factory`` / ``base_predict`` for :func:`base_ct_deltas`, chosen by name.

    ``tabpfn`` is the deployed arm's base and returns an empty dict, so its call is
    unchanged. ``stacked`` is for an arm whose cached base is the TabPFN+RF average.
    """
    if name not in BASE_ESTIMATORS:
        raise ValueError(f"base estimator {name!r} is not one of {BASE_ESTIMATORS}")
    if name == "stacked":
        return {"regressor_factory": StackedTabPFNRandomForest,
                "base_predict": stacked_base_predict}
    return {}


def _default_base_predict(reg, X_topk: np.ndarray) -> np.ndarray:
    """Default base prediction: TabPFN median via ``predict_with_sigma`` (drops sigma)."""
    mean, _sigma = predict_with_sigma(reg, X_topk)
    return np.asarray(mean)


def base_ct_deltas(
    query_pseudobulk: np.ndarray,
    X_ctx_topk: np.ndarray,
    y_ctx: np.ndarray,
    top_k_indices,
    *,
    seed: int = 42,
    device: str = "cpu",
    regressor_factory=build_regressor,
    base_predict=None,
    return_unoccluded: bool = False,
    predict_chunk_size: int = 1,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Per-(subject, CT) base occlusion deltas for one fold (P4).

    Fits the fold TabPFN ONCE on the (already top-k-selected) ROSMAP context
    ``X_ctx_topk`` / ``y_ctx`` (raw bracket: no standardization, V2_6,
    ``ignore_pretraining_limits=False``), then, with the context UNCHANGED, predicts:

      * the unoccluded query = ``select_top_k(flatten_to_feature_set_A(query), idx)``,
      * one CT-occluded query per cell type = the same after zeroing that CT's
        pseudobulk row.

    ``Delta[:, c] = pred(CT-c-zeroed) - pred(unoccluded)``.

    Parameters
    ----------
    query_pseudobulk
        ``[n_query, 31, 4785]`` RAW pseudobulk (unflattened, so a CT row can be
        zeroed BEFORE the feature-set-"A" flatten). Its shape is validated by
        ``flatten_to_feature_set_A``.
    X_ctx_topk
        ``[n_ctx, top_k]`` ROSMAP fold-train context, already reduced to the fold's
        top-2000 columns (``select_top_k(X_ctx_full, idx)``). The context is NOT
        occluded.
    y_ctx
        ``[n_ctx]`` ``cogn_global`` labels for the context (used ONLY to fit the
        regressor; the deltas are prediction differences, never label comparisons).
    top_k_indices
        The fold's top-2000 flat feature indices
        (``data/canonical/top_2000_features_fold{f}.json["indices"]``); selects the
        SAME columns on every occluded query.
    regressor_factory
        Called ``regressor_factory(device=..., seed=..., ignore_pretraining_limits=False,
        model_version="V2_6")``; defaults to ``build_regressor``. Injectable so tests
        supply a stub with no GPU / real TabPFN.
    base_predict
        Called ``base_predict(reg, X_topk) -> [n]``; defaults to the TabPFN median via
        ``predict_with_sigma``. Injectable for tests.
    return_unoccluded
        When True, also return the unoccluded base prediction ``[n_query]``, so a caller
        can self-check it against the deployed OOF base cache (``tabpfn_outer_fold{f}.npz``
        ``y_tabpfn``) without a second predict pass. Default False.
    predict_chunk_size
        How many occluded queries to send per ``predict`` call. **Defaults to 1, which is
        the deployed behaviour and reproduces every recorded number exactly.** Raising it
        is a speedup that also MOVES THE NUMBERS, because TabPFN normalises across the
        query set and the batch composition is part of that set. See the Notes for the
        measured tradeoff and for why 8 is the operating point if it is ever raised. The
        value is returned to callers through ``occlusion_batching_provenance`` so a run's
        vintage is recorded rather than inferred.

    Returns
    -------
    numpy.ndarray or tuple
        ``[n_query, 31]`` deltas (float64); or ``(deltas, unoccluded[n_query])`` when
        ``return_unoccluded=True``.

    Notes
    -----
    THE 32 SEPARATE ``predict`` CALLS BELOW ARE DELIBERATE. All 32 share an identical
    fitted context, so batching the occluded queries into ONE call is an obvious
    optimisation and it is a real one: measured at **4.93x** on REAL ROSMAP fold-0 data
    (44.2 s looped against 9.0 s batched, 412 x 2000 context, 104 query).

    It is not applied because it CHANGES THE NUMBERS. Batch composition changes the
    normalisation TabPFN applies across the query set. On real data the predictions move
    0.11% of mean, the DELTAS (the estimand here) move **0.74%**, and the per-cell-type
    ranking is **NOT exactly preserved**: Spearman +0.999590, argmax unchanged. So rank
    consumers are nearly but not perfectly safe, and magnitude claims (the
    base-vs-Splatter 22x, the 1.963x protocol attenuation, LOCO delta-R2) would shift.

    THE TRADEOFF IS TUNABLE BY CHUNK SIZE, and full batching is the wrong end of it.
    Sweeping this function on real ROSMAP fold-0 data (412 x 2000 context, 104 query):

        chunk    time   speedup   delta drift   rank rho   argmax
            1   46.8 s    1.00x        0.000%   1.000000        -
            2   30.3 s    1.55x        0.000%   1.000000     SAME
            4   21.1 s    2.22x        0.005%   1.000000     SAME
            8   17.1 s    2.74x        0.005%   1.000000     SAME
           16   12.3 s    3.80x        6.940%   1.000000     SAME
           31   12.7 s    3.69x        6.940%   1.000000     SAME

    The drift moves in STEPS (4 and 8 identical, 16 and 31 identical), which is TabPFN
    binning the query set, so the question is which bin and the last cheap one is 8: it
    takes 2.74x of the available 3.80x at a thousandfold smaller magnitude shift.

    THESE NUMBERS SUPERSEDE AN EARLIER SWEEP that measured a REIMPLEMENTATION of this
    loop rather than the loop itself, and the two differ structurally. That version
    batched the UNOCCLUDED query together with the occluded ones; this function always
    predicts the unoccluded reference in its own call and batches only the occlusions.
    Batch composition is exactly what moves TabPFN's normalisation, so the schemes have
    different drift profiles: it reported 0.033% at chunk 8 and 1.011% at 31 against the
    0.005% and 6.940% measured here. Ranks came back EXACT at every chunk size on this
    fold, where the reimplementation saw +0.999590 above 8; ``exact_ranks`` is still
    capped at 8 because one fold does not license the wider claim and the magnitude
    shift above 8 is three orders of magnitude larger.

    Measure on REAL pseudobulk if you revisit this. A Gaussian-array benchmark gave
    4.56x, 2.36% and an exact Spearman at full batching, so it overstated the magnitude
    shift threefold AND wrongly implied full batching preserved ranks. Real pseudobulk is
    about 62% exact zeros and log1p-shaped.

    Still a change to recorded magnitudes, so the DEFAULT stays 1 and raising
    ``predict_chunk_size`` is an explicit caller decision, never a silent one. What the
    parameter removes is the reason the choice was hard: with the chunk size stamped into
    every artifact (``occlusion_batching_provenance``), old and new magnitudes are
    distinguishable on sight instead of differing invisibly in the fourth decimal.
    Benchmarks in ``.scratchpad/tabpfn_batch/`` (synthetic and real), full
    tradeoff in task #443 and D354 to D356. ``base_per_gene_deltas`` has the same shape at
    52x the call count and is where the hours actually are (213 to 316 min per SEA-AD
    region against occlusion's 20), **but its numbers are NOT these numbers.** Measured on
    that function directly, its magnitudes do not survive chunking at any size (drift
    against ``mean|delta|`` of 1135 to 2858 percent) while its ranking nearly does
    (rho 0.99989), because a per-gene delta perturbs one gene of 4785 and is tiny against
    the same absolute normalisation shift. An earlier version of this note asserted the
    two paths shared bins; they do not. See that function's own docstring.
    """
    predict = _default_base_predict if base_predict is None else base_predict
    if int(predict_chunk_size) < 1:
        raise ValueError(
            f"predict_chunk_size must be at least 1, got {predict_chunk_size}"
        )
    predict_chunk_size = int(predict_chunk_size)
    query_pseudobulk = np.asarray(query_pseudobulk)
    n_query, n_cell_types, _n_genes = query_pseudobulk.shape

    reg = regressor_factory(
        device=device,
        seed=seed,
        ignore_pretraining_limits=False,
        model_version="V2_6",
    )
    reg.fit(np.asarray(X_ctx_topk), np.asarray(y_ctx))  # raw bracket: passthrough

    unocc = np.asarray(
        predict(reg, select_top_k(flatten_to_feature_set_A(query_pseudobulk), top_k_indices)),
        dtype=np.float64,
    )

    deltas = np.empty((n_query, n_cell_types), dtype=np.float64)
    for lo in range(0, n_cell_types, predict_chunk_size):
        block = range(lo, min(lo + predict_chunk_size, n_cell_types))
        rows = [
            select_top_k(
                flatten_to_feature_set_A(zero_ct_pseudobulk(query_pseudobulk, c)),
                top_k_indices,
            )
            for c in block
        ]
        # At the default of 1 this is a single-element stack, so the array handed to
        # `predict` is the same object shape and content as the unbatched call built.
        # The equality is exercised by a test rather than asserted here.
        stacked = rows[0] if len(rows) == 1 else np.concatenate(rows, axis=0)
        preds = np.asarray(predict(reg, stacked), dtype=np.float64)
        for i, c in enumerate(block):
            deltas[:, c] = preds[i * n_query : (i + 1) * n_query] - unocc
    if return_unoccluded:
        return deltas, unocc
    return deltas


# --------------------------------------------------------------------------- #
# RESIDUAL occlusion: deployed encoder forward
# --------------------------------------------------------------------------- #
def deployed_residual_forward(model, batch: dict) -> np.ndarray:
    """Run the DEPLOYED forward and return f_hat_1 ``[n]`` (the residual sum).

    Calls ``model(batch)`` (``ResDecLightningModule.forward``: encoder -> ``attended``
    -> head with the batch's real FiLM metadata) under ``torch.no_grad()`` and reads
    ``out["prediction"]`` -- byte-identical to the LOCO re-inference forward.
    """
    with torch.no_grad():
        out = model(batch)
    return out["prediction"].detach().cpu().numpy().reshape(-1)


def deployed_residual_forward_cached(
    model, batch: dict, cell_emb: torch.Tensor, metadata: torch.Tensor
) -> np.ndarray:
    """Run the DEPLOYED forward reusing a cached cell-branch embedding; return f_hat_1 ``[n]``.

    The cached counterpart of :func:`deployed_residual_forward`. The cell branch
    (``model.encoder.compute_cell_emb_only``) and the FiLM ``metadata`` (``model._get_metadata``)
    are computed ONCE by the caller from the un-perturbed batch and passed in; here only the
    rest of the encoder + head run, reusing ``cell_emb``. Structurally faithful to
    ``ResDecLightningModule.forward`` (encoder -> ``attended`` -> head with the FiLM metadata):
    ``model.encoder.forward_with_cached_cell_emb(batch, cell_emb)["attended"]`` reproduces
    ``model.encoder(**_batch_to_encoder_kwargs(batch))["attended"]`` and
    ``model.head(attended, metadata)["prediction"]`` reproduces ``model(batch)["prediction"]``.

    This is EXACT (to float32 noise) for a pseudobulk-only perturbation because the cell
    branch consumes ONLY ``cell_data`` / ``cell_offsets`` (unchanged across the perturbation)
    and the FiLM metadata is constant, so caching them and reusing across many perturbations
    changes nothing but avoids recomputing the ~1.3M-cell CellTransformer every call (D20:
    measured cached-vs-naive max|diff| 1.2e-7, ~5x faster; the model's public
    ``compute_cell_emb_only`` / ``forward_with_cached_cell_emb`` boundary sanctions exactly
    this "reuse across many region_pseudobulk perturbations" use).
    """
    with torch.no_grad():
        out = model.encoder.forward_with_cached_cell_emb(batch, cell_emb)
        head_out = model.head(out["attended"], metadata)
    return head_out["prediction"].detach().cpu().numpy().reshape(-1)


def cache_cell_branch(
    model, chunk_batches: list[dict]
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Compute the per-chunk cached cell embeddings + concatenated FiLM metadata ONCE.

    Both the cell branch (``compute_cell_emb_only``) and the FiLM ``metadata``
    (``_get_metadata``) depend only on ``cell_data`` / ``cell_offsets`` and the batch's
    metadata/cognition, all UNCHANGED by a pseudobulk-only perturbation (CT occlusion,
    gene occlusion, or gene permutation), so they are computed once here (under
    ``no_grad``, mirroring the deployed forward) and reused for the unoccluded + every
    perturbed forward (D20: measured cached-vs-naive max|diff| 1.2e-7, ~5x faster).
    Returns ``(cell_embs, meta_full)``: one cached ``cell_emb`` per chunk (in chunk
    order) and the chunk-concatenated ``[N_total, d_metadata]`` FiLM metadata. A
    single-batch caller passes ``[batch]``.
    """
    with torch.no_grad():
        cell_embs = [model.encoder.compute_cell_emb_only(cb) for cb in chunk_batches]
        meta_full = torch.cat(
            [model._get_metadata(cb, int(cb["pseudobulk"].shape[0])) for cb in chunk_batches],
            dim=0,
        )
    return cell_embs, meta_full


def occlude_ct_for_one_subject(batch: dict, ct: int, row: int) -> dict:
    """Zero cell type ``ct`` for a SINGLE batch row, leaving co-batched subjects intact.

    WHY THIS EXISTS (EXP-098). :func:`occlude_ct_in_batch` zeroes ``ct`` for EVERY row.
    The residual head is an NPT whose attention runs across the batch axis, so a shift
    applied uniformly to the whole set is the shift that head is LEAST sensitive to:
    the relative comparisons among subjects survive it. The base arm meanwhile occludes
    only the QUERY, with the TabPFN context left intact (``base_ct_deltas``, "with the
    context UNCHANGED"). Comparing the two arms therefore compares two different
    perturbations, and the difference runs in the direction of the reported gap.

    This is the matched protocol: one subject perturbed against an intact reference
    population, the same shape the base arm uses. It costs ``n`` forwards per cell type
    instead of one, which is why it is a control rather than the default.

    Same D14 scope as the batch-wide helper: only ``pseudobulk`` and, when present,
    ``region_pseudobulk`` are touched; ``cell_data`` / ``cell_offsets`` / ``ccc_edge_*``
    / ``cell_type_mask`` pass through by reference. The input ``batch`` is not mutated.
    """
    occ = dict(batch)
    pb = batch["pseudobulk"]
    if not 0 <= row < pb.shape[0]:
        raise IndexError(f"row {row} out of range for a batch of {pb.shape[0]} subjects")
    pb_mod = pb.clone()
    pb_mod[row, ct, :] = 0.0
    occ["pseudobulk"] = pb_mod
    rpb = batch.get("region_pseudobulk")
    if torch.is_tensor(rpb):
        rpb_mod = rpb.clone()
        rpb_mod[row, :, ct, :] = 0.0
        occ["region_pseudobulk"] = rpb_mod
    return occ


def residual_ct_deltas_per_subject(model, batch: dict) -> np.ndarray:
    """Residual occlusion deltas under the PER-SUBJECT protocol (EXP-098 control, #423).

    For each (subject i, cell type c): zero c for row i ONLY, forward the whole batch,
    and read row i's change. The co-batched subjects keep their real pseudobulk, so the
    NPT head's reference population is intact exactly as the base arm's TabPFN context
    is. ``Delta[i, c] = f_hat_1(occ_i)[i] - f_hat_1(unocc)[i]``.

    COST is ``n_subjects * n_cell_types`` forwards against
    :func:`residual_ct_deltas`'s ``n_cell_types``, so about 24x on a canonical ROSMAP
    val batch. The cell branch is still cached once, since a pseudobulk-only occlusion
    does not touch ``cell_data`` / ``cell_offsets``.

    PRE-REGISTERED READING (#423): if the importances rise substantially against
    :func:`residual_ct_deltas`, the base-versus-residual gap was largely protocol. If
    they stay within noise, the gap survives and is strengthened by having this control.
    """
    n_cell_types = int(batch["pseudobulk"].shape[1])
    cell_embs, meta_full = cache_cell_branch(model, [batch])
    cell_emb = cell_embs[0]

    unocc = np.asarray(
        deployed_residual_forward_cached(model, batch, cell_emb, meta_full),
        dtype=np.float64,
    )
    n = unocc.shape[0]
    deltas = np.empty((n, n_cell_types), dtype=np.float64)
    for c in range(n_cell_types):
        for i in range(n):
            occ_pred = np.asarray(
                deployed_residual_forward_cached(
                    model, occlude_ct_for_one_subject(batch, c, i), cell_emb, meta_full
                ),
                dtype=np.float64,
            )
            deltas[i, c] = occ_pred[i] - unocc[i]
    return deltas


def residual_ct_deltas(model, batch: dict) -> np.ndarray:
    """Per-(subject, CT) residual occlusion deltas for one fold's batch (cell branch cached).

    Caches the cell branch + FiLM metadata ONCE from the un-occluded ``batch``
    (:func:`cache_cell_branch`), forwards the unoccluded batch once, then, for each cell
    type ``c``, forwards ``occlude_ct_in_batch(batch, c)`` (pseudobulk +
    region_pseudobulk row c zeroed; all other inputs held fixed) via
    :func:`deployed_residual_forward_cached` reusing the cached ``cell_emb``.
    ``Delta[:, c] = f_hat_1(occ) - f_hat_1(unocc)``. Identical (to float32 noise) to the
    naive per-CT forward (D20) because the cell branch consumes only
    ``cell_data``/``cell_offsets`` (unchanged across a pseudobulk-only occlusion).

    Parameters
    ----------
    model
        A loaded ``ResDecLightningModule`` exposing ``encoder.compute_cell_emb_only`` /
        ``encoder.forward_with_cached_cell_emb`` / ``_get_metadata`` / ``head``.
    batch
        A collated model batch (ROSMAP val batch or ``build_seaad_region_batch``
        output). ``batch["pseudobulk"]`` is ``[n, n_cell_types, n_genes]``.

    Returns
    -------
    numpy.ndarray
        ``[n, n_cell_types]`` deltas (float64).
    """
    n_cell_types = int(batch["pseudobulk"].shape[1])
    cell_embs, meta_full = cache_cell_branch(model, [batch])
    cell_emb = cell_embs[0]

    unocc = np.asarray(
        deployed_residual_forward_cached(model, batch, cell_emb, meta_full), dtype=np.float64
    )
    n = unocc.shape[0]
    deltas = np.empty((n, n_cell_types), dtype=np.float64)
    for c in range(n_cell_types):
        occ_pred = np.asarray(
            deployed_residual_forward_cached(
                model, occlude_ct_in_batch(batch, c), cell_emb, meta_full
            ),
            dtype=np.float64,
        )
        deltas[:, c] = occ_pred - unocc
    return deltas


# --------------------------------------------------------------------------- #
# RESIDUAL occlusion (chunked): encoder per donor-chunk, NPT head over the cohort
# --------------------------------------------------------------------------- #
def deployed_residual_forward_chunked(
    model, chunk_batches: list[dict], device=None,
) -> np.ndarray:
    """Run the DEPLOYED forward with the encoder computed PER CHUNK; return f_hat_1.

    Structurally faithful (identical encoder/head call sequence) to
    :func:`deployed_residual_forward` / ``ResDecLightningModule.forward`` but the ENCODER
    is run one donor-chunk at a time: for each chunk the encoder produces
    ``attended`` (``model.encoder(**model._batch_to_encoder_kwargs(cb))``) and its per-donor
    embedding + FiLM ``metadata`` are collected, then the head runs ONCE over the
    concatenated full-cohort embeddings (``model.head(z_full, meta_full)``). The result is
    identical (to float32 noise) to a single full-batch forward because the encoder is
    per-sample-INDEPENDENT (a donor's ``attended`` does not depend on the batch it rides in)
    and the head (an NPT that attends across subjects) still sees the FULL cohort. Chunking
    therefore bounds only the encoder's peak memory (e.g. the HGT edge step) without
    changing the head's full-cohort context.

    ``chunk_batches`` are processed in order; the returned ``[N_total]`` predictions are in
    chunk-concatenation order.

    ``device`` decides where the INPUTS live. ``None`` (the default) keeps the deployed contract:
    every chunk is already on device and stays there, which is right for a roster that fits. Passing
    a device instead moves each chunk in turn and frees it, so peak input residency is ONE chunk
    rather than the whole cohort. That distinction is the difference between chunking bounding the
    encoder's activations and chunking bounding memory: a 762-donor roster carries about 46 GB of
    ``cell_data``, which does not fit beside its own activations on a 48 GB card however small the
    chunks are.
    """
    z_list: list[torch.Tensor] = []
    meta_list: list[torch.Tensor] = []
    with torch.no_grad():
        for cb in chunk_batches:
            cbd = cb if device is None else move_batch_to_device(cb, device)
            enc = model.encoder(**model._batch_to_encoder_kwargs(cbd))
            z = enc["attended"]  # [chunk, d_subject]
            z_list.append(z)
            meta_list.append(model._get_metadata(cbd, z.shape[0]))
            if device is not None:
                del cbd, enc
        z_full = torch.cat(z_list, dim=0)  # [N_total, d_subject]
        meta_full = torch.cat(meta_list, dim=0)  # [N_total, d_metadata]
        head_out = model.head(z_full, meta_full)  # NPT head, ONCE, over the full cohort
    return head_out["prediction"].detach().cpu().numpy().reshape(-1)


def deployed_residual_forward_chunked_cached(
    model,
    chunk_batches: list[dict],
    cell_embs: list[torch.Tensor],
    meta_full: torch.Tensor,
) -> np.ndarray:
    """Chunked DEPLOYED forward reusing per-chunk cached cell embeddings; return f_hat_1.

    The cached counterpart of :func:`deployed_residual_forward_chunked`: for chunk ``i`` the
    encoder's non-cell path runs via ``forward_with_cached_cell_emb(chunk_i, cell_embs[i])``
    (the cell branch is NOT recomputed; ``cell_embs[i]`` was computed once from chunk ``i``'s
    un-perturbed ``cell_data`` / ``cell_offsets``), the per-chunk ``attended`` are
    concatenated, and the NPT head runs ONCE over the full-cohort embeddings with the
    precomputed ``meta_full`` (the chunk-concatenated FiLM metadata). Identical (to float32
    noise) to :func:`deployed_residual_forward_chunked` because the encoder is
    per-sample-INDEPENDENT and the head still attends over the whole cohort; caching only
    avoids recomputing the CellTransformer per perturbation (D20). ``chunk_batches`` and
    ``cell_embs`` must be in the same chunk order; the returned ``[N_total]`` predictions are
    in chunk-concatenation order. Each chunk batch + cell_emb is assumed to ALREADY be on
    device.
    """
    z_list: list[torch.Tensor] = []
    with torch.no_grad():
        for cb, cell_emb in zip(chunk_batches, cell_embs):
            out = model.encoder.forward_with_cached_cell_emb(cb, cell_emb)
            z_list.append(out["attended"])  # [chunk, d_subject]
        z_full = torch.cat(z_list, dim=0)  # [N_total, d_subject]
        head_out = model.head(z_full, meta_full)  # NPT head, ONCE, over the full cohort
    return head_out["prediction"].detach().cpu().numpy().reshape(-1)


def residual_ct_deltas_chunked(
    model, chunk_batches: list[dict]
) -> tuple[np.ndarray, list[str]]:
    """Per-(subject, CT) residual occlusion deltas over a chunked full-cohort roster
    (cell branch cached per chunk).

    The memory-safe counterpart to :func:`residual_ct_deltas`: instead of one full-roster
    batch, the roster is supplied as donor-chunks. The cell branch + FiLM metadata are
    cached ONCE per chunk (:func:`cache_cell_branch`), then every forward runs through
    :func:`deployed_residual_forward_chunked_cached` (the encoder's non-cell path per
    chunk reusing that chunk's cached ``cell_emb``, the NPT head ONCE over the full-cohort
    embeddings). Forwards the unoccluded roster once, then, for each cell type ``c``,
    forwards the roster with CT ``c`` occluded in EVERY chunk (``occlude_ct_in_batch`` on
    each chunk: pseudobulk + region_pseudobulk row c zeroed, all else fixed).
    ``Delta[:, c] = f_hat_1(occ) - f_hat_1(unocc)``.

    Because the head still attends over the full cohort and the cell branch is
    per-sample-independent, the deltas are identical (to float32 noise) to
    :func:`residual_ct_deltas` on the equivalent single full-roster batch (D20); the only
    difference is that the encoder never sees the whole roster at once.

    Parameters
    ----------
    model
        A loaded ``ResDecLightningModule`` (exposes ``encoder.compute_cell_emb_only`` /
        ``encoder.forward_with_cached_cell_emb`` / ``_get_metadata`` / ``head``).
    chunk_batches
        The full region roster split into donor-chunks, each a collated model batch
        (``build_seaad_region_batch`` output) ALREADY on device. The chunk order defines
        the row order of the returned deltas + subject ids. All chunks must carry the same
        ``pseudobulk`` cell-type count.

    Returns
    -------
    tuple
        ``(deltas [N_total, n_cell_types] float64, subject_ids)`` where ``subject_ids`` is
        the chunk-concatenated donor id list (matching the delta row order).
    """
    if not chunk_batches:
        raise ValueError("chunk_batches is empty; nothing to occlude")
    n_cell_types = int(chunk_batches[0]["pseudobulk"].shape[1])
    mismatched = [
        int(cb["pseudobulk"].shape[1])
        for cb in chunk_batches
        if int(cb["pseudobulk"].shape[1]) != n_cell_types
    ]
    if mismatched:
        raise ValueError(
            "all chunk_batches must share the pseudobulk cell-type count; "
            f"reference {n_cell_types}, mismatched {mismatched}"
        )

    cell_embs, meta_full = cache_cell_branch(model, chunk_batches)

    unocc = np.asarray(
        deployed_residual_forward_chunked_cached(model, chunk_batches, cell_embs, meta_full),
        dtype=np.float64,
    )
    n = unocc.shape[0]
    deltas = np.empty((n, n_cell_types), dtype=np.float64)
    for c in range(n_cell_types):
        occ_chunks = [occlude_ct_in_batch(cb, c) for cb in chunk_batches]
        occ = np.asarray(
            deployed_residual_forward_chunked_cached(
                model, occ_chunks, cell_embs, meta_full
            ),
            dtype=np.float64,
        )
        deltas[:, c] = occ - unocc

    subject_ids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
    return deltas, subject_ids


# --------------------------------------------------------------------------- #
# COMPOSITE (= base + residual, aligned by subject) + aggregation
# --------------------------------------------------------------------------- #
def composite_ct_deltas(base_deltas: np.ndarray, residual_deltas: np.ndarray) -> np.ndarray:
    """Composite occlusion delta = base delta + residual delta, element-wise.

    Because ``y_hat = y_base + f_hat_1``, the prediction-change occlusion of the
    composite is the sum of the base and residual prediction-changes. The two arrays
    MUST already be aligned by subject (see :func:`align_deltas_by_subject`).

    Raises
    ------
    ValueError
        If the two arrays do not share the same shape.
    """
    base_deltas = np.asarray(base_deltas)
    residual_deltas = np.asarray(residual_deltas)
    if base_deltas.shape != residual_deltas.shape:
        raise ValueError(
            f"base and residual deltas must share a shape; got {base_deltas.shape} "
            f"vs {residual_deltas.shape} (align by subject id first)"
        )
    return base_deltas + residual_deltas


def align_deltas_by_subject(
    base_deltas: np.ndarray,
    base_ids,
    residual_deltas: np.ndarray,
    residual_ids,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Align residual deltas to the base subject order (for the composite sum).

    The base out-of-fold predictions (keyed by ``val_subject_ids``) and the residual
    batch (keyed by ``subject_ids``) cover the SAME subjects but not necessarily the
    same row order (the dataloader order differs from the npz order). This reorders the
    residual rows to the base id order and returns the common order.

    Parameters
    ----------
    base_deltas, residual_deltas
        ``[n, C]`` per-subject delta arrays.
    base_ids, residual_ids
        The subject-id lists labelling the rows of each array.

    Returns
    -------
    tuple
        ``(base_aligned, residual_aligned, common_ids)`` where ``common_ids ==
        list(base_ids)`` and ``residual_aligned`` is ``residual_deltas`` reordered to
        that id order.

    Raises
    ------
    ValueError
        If the two id sets are not equal (silent subject loss would corrupt the
        composite; the ROSMAP fold sets are identical and the SEA-AD roster is shared).
    """
    base_ids = [str(s) for s in base_ids]
    residual_ids = [str(s) for s in residual_ids]
    if set(base_ids) != set(residual_ids):
        only_base = sorted(set(base_ids) - set(residual_ids))
        only_res = sorted(set(residual_ids) - set(base_ids))
        raise ValueError(
            "base and residual subject sets differ; cannot compose. "
            f"only in base: {only_base[:10]}; only in residual: {only_res[:10]}"
        )
    res_pos = {sid: i for i, sid in enumerate(residual_ids)}
    order = [res_pos[sid] for sid in base_ids]
    return np.asarray(base_deltas), np.asarray(residual_deltas)[order], base_ids


def per_ct_importance_from_deltas(deltas: np.ndarray) -> np.ndarray:
    """Per-CT importance = mean over subjects of ``|Delta|``.

    ``deltas`` is ``[N, C]`` (per-subject, per-CT prediction changes). Returns ``[C]``,
    ``abs(deltas).mean(axis=0)``. The absolute value is taken BEFORE the mean, so a
    signed delta that cancels across subjects still contributes its magnitude (matching
    the ``importance_vectors`` abs-before-mean convention).

    Raises
    ------
    ValueError
        If ``deltas`` is not 2-D ``[N, C]``.
    """
    arr = np.asarray(deltas)
    if arr.ndim != 2:
        raise ValueError(f"deltas must be 2-D [N, C]; got shape {arr.shape}")
    return np.abs(arr).mean(axis=0)


def per_ct_argmax_identifiability(
    deltas: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
    strata: np.ndarray | None = None,
    ci: float = 95.0,
) -> dict:
    """Bootstrap whether the per-CT ranking's TOP cell type is readable at all.

    ``per_ct_importance_from_deltas`` returns a point estimate with no statement of its
    sampling variability, so a top cell type chosen on a 1% margin is indistinguishable
    in the output from one chosen on a 50% margin. This resamples the SUBJECT axis of
    ``deltas`` ``[N, C]`` with replacement and reports, per bootstrap replicate, which
    cell type takes the maximum.

    The reported quantity is ``argmax_share``, the fraction of replicates in which each
    cell type is the argmax. **That is the quantity the question needs, and it is not
    implied by the intervals:** overlapping CIs do not bound rank stability, and a
    10.4% margin has been measured here at an argmax share of 0.73. Intervals are
    returned alongside because they are what a reader expects, not because they answer
    it.

    The subject is the resampling unit because it is the independent replicate under
    both cohorts' reductions: ROSMAP's folds partition the cohort, and SEA-AD's rows
    already carry the per-donor fold ensemble, so one row is one donor either way.

    Parameters
    ----------
    deltas
        ``[N, C]`` per-subject, per-CT deltas, exactly as passed to
        ``per_ct_importance_from_deltas``.
    n_boot, seed
        Replicate count and PRNG seed. The seed is recorded in the result so a reported
        share can be reproduced.
    strata
        Optional ``[N]`` labels (e.g. fold) to resample WITHIN, preserving the design's
        composition. ``None`` resamples subjects freely. Where both have been run they
        agreed to three decimals, so this is a control to exercise rather than a knob to
        tune.
    ci
        Central interval width in percent.

    Returns
    -------
    dict
        ``observed`` ``[C]``, ``ci_low``/``ci_high`` ``[C]``, ``argmax_share`` ``[C]``,
        plus ``top1``/``top2`` indices, the relative ``margin`` between them, and the
        settings used.

    Raises
    ------
    ValueError
        If ``deltas`` is not 2-D, if ``n_boot`` is not positive, or if ``strata`` is
        given with a length other than ``N``.
    """
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"deltas must be 2-D [N, C]; got shape {arr.shape}")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive; got {n_boot}")
    n, n_ct = arr.shape
    if strata is not None:
        strata = np.asarray(strata)
        if strata.shape != (n,):
            raise ValueError(
                f"strata must have shape ({n},) to match deltas' subject axis; "
                f"got {strata.shape}"
            )

    observed = np.abs(arr).mean(axis=0)
    rng = np.random.default_rng(seed)
    groups = (
        [np.where(strata == s)[0] for s in np.unique(strata)]
        if strata is not None
        else None
    )
    reps = np.empty((n_boot, n_ct), dtype=np.float64)
    for b in range(n_boot):
        if groups is None:
            pick = rng.integers(0, n, n)
        else:
            pick = np.concatenate([rng.choice(g, g.size, replace=True) for g in groups])
        reps[b] = np.abs(arr[pick]).mean(axis=0)

    order = np.argsort(observed)[::-1]
    top1, top2 = int(order[0]), int(order[1])
    tail = (100.0 - ci) / 2.0
    return {
        "observed": observed,
        "ci_low": np.percentile(reps, tail, axis=0),
        "ci_high": np.percentile(reps, 100.0 - tail, axis=0),
        "argmax_share": np.bincount(reps.argmax(axis=1), minlength=n_ct) / n_boot,
        "top1": top1,
        "top2": top2,
        "margin": float((observed[top1] - observed[top2]) / observed[top1])
        if observed[top1] != 0.0
        else 0.0,
        "n_subjects": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "ci": float(ci),
        "stratified": strata is not None,
    }


# What the production sweep MEASURED, per producer. Both were taken by driving the real
# function on real ROSMAP fold-0 data, never a reimplementation: the earlier proxy figures
# were wrong on both paths (D373 for per-cell-type, D379 for per-gene).
#
# The two differ because the ESTIMANDS differ, not the code: zeroing a cell type moves the
# prediction far more than zeroing one gene of 4785, so the same absolute normalisation
# shift is a 0.005 per cent drift on one and about 2858 per cent on the other. Keeping one
# table for both is how a per-gene run would come to be stamped with a figure five orders
# of magnitude too small.
_BATCHING_PROFILES: dict[str, dict] = {
    "per_cell_type": {
        # `.scratchpad/tabpfn_batch/verify_production_seam.py`
        "swept": frozenset({1, 2, 4, 8, 16, 31}),
        "drift_pct": {1: 0.0, 2: 0.0, 4: 0.005, 8: 0.005, 16: 6.940, 31: 6.940},
        # Ranks measured exact at every swept size; capped at 8 because one fold does not
        # license the wider claim and the drift jumps three orders of magnitude after it.
        "exact_ranks_through": 8,
        "magnitudes_survive": True,
        "measured_on": (
            "ROSMAP fold 0, 412x2000 context, 104 query, occluded queries batched and "
            "the unoccluded reference predicted separately"
        ),
    },
    "per_gene": {
        # `.scratchpad/tabpfn_batch/verify_per_gene_seam.py`
        "swept": frozenset({1, 2, 4, 8, 16, 32}),
        "drift_pct": {
            1: 0.0, 2: 1135.468, 4: 2857.212, 8: 2857.812, 16: 2857.812, 32: 1486.599
        },
        # The RANKING survives everywhere measured (rho 1.000000 at chunk 2, 0.999889
        # above), which is why this is not simply 1: a rank-only consumer can chunk and
        # take a 7.9x to 12.9x speedup. The MAGNITUDES do not survive at any size.
        "exact_ranks_through": 32,
        "magnitudes_survive": False,
        "measured_on": (
            "ROSMAP fold 0, 412-subject context, 104 query, 60 reachable genes, "
            "perturbed queries batched and the unperturbed reference predicted separately"
        ),
    },
}


def occlusion_batching_provenance(predict_chunk_size: int, *, path: str = "per_cell_type") -> dict:
    """Record how a TabPFN occlusion run batched its predicts, for a run's provenance.

    The chunk size is not a performance detail that leaves the numbers alone. TabPFN
    normalises across the query set, so batch composition is part of the estimand, and a
    shift small enough to be invisible in a printed table is exactly the shift that has to
    be stamped: two artifacts at different chunk sizes look identical to a reader comparing
    quoted magnitudes, and the difference surfaces later as an unexplained disagreement.

    ``path`` IS REQUIRED TO BE CORRECT AND IS NOT COSMETIC. The two producers have
    different estimands, not different implementations: ``base_ct_deltas`` zeroes a whole
    cell type, ``base_per_gene_deltas`` zeroes ONE gene of 4785. The same absolute
    normalisation shift is therefore a drift of 0.005 per cent on one and about 2858 per
    cent on the other, both measured on real ROSMAP fold-0 data. Stamping a per-gene run
    with the per-cell-type table understates its drift by five orders of magnitude, which
    is worst on the path that carries the compute and is most likely to be chunked
    (1624 predicts per fold against 32).

    The default is ``per_cell_type`` because that is the only path with a live stamping
    caller today; a per-gene caller must say so.

    Parameters
    ----------
    predict_chunk_size
        The value the run actually used. Must be at least 1.
    path
        ``"per_cell_type"`` or ``"per_gene"``, naming which producer's estimand the
        returned figures describe.

    Returns
    -------
    dict
        ``predict_chunk_size``, ``path``, ``is_deployed_default``, ``exact_ranks``,
        ``chunk_size_directly_measured``, ``measured_delta_drift_pct``,
        ``magnitudes_survive_chunking`` and ``drift_measured_on``.

    Raises
    ------
    ValueError
        If ``predict_chunk_size`` is below 1, or ``path`` is not a known producer.
    """
    chunk = int(predict_chunk_size)
    if chunk < 1:
        raise ValueError(f"predict_chunk_size must be at least 1, got {chunk}")
    if path not in _BATCHING_PROFILES:
        raise ValueError(
            f"path must be one of {sorted(_BATCHING_PROFILES)}; got {path!r}. The two "
            "producers have different estimands and therefore different drift, so this "
            "cannot be defaulted silently."
        )
    profile = _BATCHING_PROFILES[path]
    return {
        "predict_chunk_size": chunk,
        "path": path,
        "is_deployed_default": chunk == 1,
        # Ranks are exact through this bound on BOTH paths, but for different reasons and
        # with different margins; see each profile. Sizes between measured points are an
        # INFERENCE, which `chunk_size_directly_measured` distinguishes.
        "exact_ranks": chunk <= profile["exact_ranks_through"],
        "chunk_size_directly_measured": chunk in profile["swept"],
        "measured_delta_drift_pct": profile["drift_pct"].get(chunk),
        # Whether a MAGNITUDE readout is defensible at all on this path at chunk > 1. On
        # the per-gene path it is not, at any size: the ranking survives (rho 0.99989) and
        # the magnitudes do not. A consumer quoting a magnitude has to read this.
        "magnitudes_survive_chunking": chunk == 1 or profile["magnitudes_survive"],
        # The SCOPE of the drift figure, carried in the dict and not only in a docstring,
        # because a consumer receives this object and never reads the prose.
        "drift_measured_on": profile["measured_on"],
    }



def consensus_top_k_stability(
    per_method_scores: Mapping[str, np.ndarray],
    *,
    k: int = 5,
    fixed_votes: Mapping[int, int] | None = None,
    n_boot: int = 10000,
    seed: int = 42,
    report_set_sizes: Sequence[int] = (1, 3, 5),
) -> dict:
    """Bootstrap the cross-method top-K CONSENSUS, not the methods that feed it.

    ``per_ct_argmax_identifiability`` answers whether ONE method's leading cell type is
    readable. The reported consensus is a different quantity: each method casts votes for
    its own top K and the tally is ranked. The two dissociate in both directions on real
    data, where a method whose argmax is a coin flip can still cast a perfectly stable set
    of five, and a method with a decisive argmax can churn its fifth place. Reading one
    off the other scores the wrong statistic.

    Subjects are resampled JOINTLY across methods on a shared index. The methods are
    computed on one cohort, so resampling each independently would break the between-method
    dependence and report a consensus steadier than the data support.

    **Ties are counted, never broken.** A cell type that merely SHARES the maximum has not
    led, so ``p_strict_lead`` and ``p_at_least_tied`` are returned separately along with
    ``p_any_tie_at_top``. Ranking by a plain sort and reading position zero would report an
    arbitrary tie-break as a leader, which on a tied target is the whole answer inverted.

    Parameters
    ----------
    per_method_scores
        ``{method: [N, C]}`` per-subject, per-cell-type scores, already reduced to the
        quantity the consensus scores. All arrays must share the subject axis ``N`` and
        the cell-type axis ``C``. Non-finite columns are treated as unscored by that
        method, matching a roster asymmetry rather than being filled.
    k
        Votes cast per method.
    fixed_votes
        Optional ``{cell_type_index: votes}`` for methods that are NOT per-subject
        decomposable (a between-group distributional distance, a cohort-level information
        estimate, a refit). Their votes enter every replicate unchanged, so they shift the
        tally but contribute no variance, which makes the reported stability an UPPER
        bound on the full consensus.
    n_boot, seed
        Replicate count and PRNG seed, recorded in the result.
    report_set_sizes
        Set sizes at which to report reproduction of the observed leading set. A set of
        size ``s`` counts as reproduced only when it is the UNAMBIGUOUS top ``s``, so the
        statistic never depends on how a boundary tie happens to be broken.

    Returns
    -------
    dict
        ``observed_counts`` ``[C]``, ``observed_leaders``, ``p_strict_lead``,
        ``p_at_least_tied``, ``p_any_tie_at_top``, ``set_exact``,
        ``observed_set_ambiguous`` and the settings used.

    Raises
    ------
    ValueError
        If ``per_method_scores`` is empty, if the arrays disagree on either axis, if any
        array is not 2-D, if ``k`` exceeds the cell-type count, or if ``fixed_votes``
        names an index outside the roster.
    """
    if not per_method_scores:
        raise ValueError("per_method_scores is empty; a consensus needs at least one method")

    arrays = {m: np.asarray(a, dtype=np.float64) for m, a in per_method_scores.items()}
    for name, arr in arrays.items():
        if arr.ndim != 2:
            raise ValueError(f"{name}: expected a 2-D [N, C] array, got shape {arr.shape}")
    shapes = {arr.shape for arr in arrays.values()}
    if len(shapes) != 1:
        raise ValueError(
            "all methods must share the subject and cell-type axes; got "
            f"{ {m: a.shape for m, a in arrays.items()} }"
        )
    n_subjects, n_ct = shapes.pop()
    if not 0 < k <= n_ct:
        raise ValueError(f"k must be in 1..{n_ct}, got {k}")
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    # A leading set is defined by separation from its COMPLEMENT, so a size equal to the
    # roster has nothing to separate against and is not a claim about ranking at all.
    bad_sizes = [int(s) for s in report_set_sizes if not 0 < int(s) < n_ct]
    if bad_sizes:
        raise ValueError(
            f"report_set_sizes must each be in 1..{n_ct - 1} to leave a non-empty "
            f"complement; got {bad_sizes} for a roster of {n_ct}"
        )

    fixed = np.zeros(n_ct, dtype=np.int64)
    if fixed_votes:
        for idx, votes in fixed_votes.items():
            if not 0 <= int(idx) < n_ct:
                raise ValueError(
                    f"fixed_votes names cell-type index {idx}, outside 0..{n_ct - 1}"
                )
            fixed[int(idx)] += int(votes)

    def _tally(means: Mapping[str, np.ndarray]) -> np.ndarray:
        counts = fixed.copy()
        for arr in means.values():
            # -inf, not nan: argpartition would otherwise order NaN arbitrarily and a
            # cell type no method scored could win a seat.
            scores = np.where(np.isfinite(arr), arr, -np.inf)
            counts[np.argpartition(-scores, k - 1)[:k]] += 1
        return counts

    observed = _tally({m: arr.mean(axis=0) for m, arr in arrays.items()})
    obs_order = np.argsort(-observed, kind="stable")
    obs_max = observed.max()
    observed_leaders = np.flatnonzero(observed == obs_max)

    # A leading SET of size s is only defined when its smallest member strictly outranks
    # everything outside it. Consensus counts are small integers over few methods, so a
    # tie at the s-th/(s+1)-th boundary is common, and any sort-based reading of "the top
    # s" silently resolves it by index or insertion order. Two implementations that
    # differ only in that arbitrary rule disagreed here by 0.306 against 0.500, which is
    # how the ambiguity was found. Membership is therefore tested by the strict-separation
    # condition, which no tie-break can influence.
    def _is_unambiguous_top(counts: np.ndarray, members: np.ndarray) -> bool:
        mask = np.zeros(counts.size, dtype=bool)
        mask[members] = True
        return bool(counts[mask].min() > counts[~mask].max())

    rng = np.random.default_rng(seed)
    strict = np.zeros(n_ct, dtype=np.int64)
    at_least = np.zeros(n_ct, dtype=np.int64)
    n_tied = 0
    hits = dict.fromkeys(report_set_sizes, 0)
    obs_members = {s: obs_order[:s] for s in report_set_sizes}
    obs_ambiguous = {
        int(s): not _is_unambiguous_top(observed, obs_members[s]) for s in report_set_sizes
    }

    for _ in range(n_boot):
        pick = rng.integers(0, n_subjects, n_subjects)
        counts = _tally({m: arr[pick].mean(axis=0) for m, arr in arrays.items()})
        leaders = np.flatnonzero(counts == counts.max())
        at_least[leaders] += 1
        if leaders.size == 1:
            strict[leaders[0]] += 1
        else:
            n_tied += 1
        for size in report_set_sizes:
            if _is_unambiguous_top(counts, obs_members[size]):
                hits[size] += 1

    return {
        "observed_counts": observed,
        "observed_leaders": observed_leaders,
        "observed_is_tied": bool(observed_leaders.size > 1),
        "p_strict_lead": strict / n_boot,
        "p_at_least_tied": at_least / n_boot,
        "p_any_tie_at_top": n_tied / n_boot,
        # Fraction of replicates in which the OBSERVED leading set of that size is the
        # unambiguous top set: every member strictly above every non-member.
        "set_exact": {int(s): hits[s] / n_boot for s in report_set_sizes},
        # True where the observed set of that size is itself decided by a boundary tie,
        # in which case its stability is bounded by that ambiguity and not by sampling.
        "observed_set_ambiguous": obs_ambiguous,
        "k": int(k),
        "n_methods_resampled": len(arrays),
        "n_fixed_votes": int(fixed.sum()),
        "n_subjects": int(n_subjects),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def ensemble_mean_over_folds(fold_deltas: list[np.ndarray]) -> np.ndarray:
    """Per-donor mean of the per-fold delta arrays (SEA-AD ensemble).

    Every ROSMAP-trained fold scores the FULL SEA-AD roster, so ``fold_deltas`` holds
    one ``[n_roster, C]`` array per fold (same donor row order); the ensemble is their
    element-wise mean (EXP-074 / D12 fold-multiplicity reduction).

    Raises
    ------
    ValueError
        If ``fold_deltas`` is empty or the arrays do not share a shape.
    """
    if not fold_deltas:
        raise ValueError("fold_deltas is empty; nothing to ensemble")
    arrs = [np.asarray(a) for a in fold_deltas]
    ref = arrs[0].shape
    mismatched = [a.shape for a in arrs if a.shape != ref]
    if mismatched:
        raise ValueError(
            f"per-fold delta arrays must share a shape; reference {ref}, "
            f"mismatched {mismatched}"
        )
    return np.mean(np.stack(arrs, axis=0), axis=0)


__all__ = [
    "DEFAULT_BASE_BRACKET",
    "align_deltas_by_subject",
    "base_ct_deltas",
    "cache_cell_branch",
    "composite_ct_deltas",
    "deployed_residual_forward",
    "deployed_residual_forward_cached",
    "deployed_residual_forward_chunked",
    "deployed_residual_forward_chunked_cached",
    "ensemble_mean_over_folds",
    "occlude_ct_for_one_subject",
    "occlude_ct_in_batch",
    "per_ct_importance_from_deltas",
    "residual_ct_deltas",
    "residual_ct_deltas_per_subject",
    "residual_ct_deltas_chunked",
    "zero_ct_pseudobulk",
]
