"""Per-gene prediction-change attribution + primitive bake-off (whole-model Task 2.3).

The per-gene layer mirrors the per-CT occlusion layer (``occlusion.py``) at the GENE
granularity: instead of zeroing a cell-type ROW of the ``[n, 31, 4785]`` pseudobulk, it
perturbs a gene COLUMN ``[:, :, g]`` (all cell types) and reads the prediction change.
Two primitives are compared on ROSMAP (the P1 bake-off), the more faithful one is
selected (P10 deletion-AUC), and the SELECTED primitive is then used for the per-gene
importance of all three targets (P1: "use the selected primitive for all per-gene work
thereafter"):

  * ``occlusion``   -- ZERO gene g in the pseudobulk (``pseudobulk[:, :, g] = 0``, every
                       cell type) -> forward -> Delta_g. Parallels the per-CT occlusion
                       but zeroes a gene column, not a cell-type row.
  * ``permutation`` -- SHUFFLE gene g ACROSS DONORS: a per-fold-seeded (seed = fold index)
                       donor permutation is applied to the gene-g column ``[:, :, g]``
                       (all cell types of a donor move together) -> forward -> Delta_g.

Per-gene importance = mean over subjects of ``|Delta_g|`` (:func:`per_gene_importance_from_deltas`),
mirroring :func:`occlusion.per_ct_importance_from_deltas`.

THREE targets (mirroring the per-CT occlusion). The base + residual targets use the
SELECTED bake-off primitive (P1); the composite target is ALWAYS the whole-model OCCLUSION
prediction-change (P11), summed via the ``composite_ct_deltas`` additive identity:

  * base ``y_base``     -- the P4 TabPFN per-gene occlusion/permutation
                           (:func:`base_per_gene_deltas`, the SELECTED primitive): fit the
                           fold regressor ONCE on the ROSMAP fold-train context, then perturb
                           gene g in the raw query pseudobulk -> ``flatten_to_feature_set_A``
                           -> ``select_top_k`` -> predict. Only genes present in the fold
                           top-2000 selection can move the base (P9); every other gene has
                           an EXACT zero base delta (zeroing/shuffling it cannot change any
                           selected ``(cell_type, gene)`` column), so the base loop is
                           restricted to that gene set for efficiency without approximation.
  * residual ``f_hat_1`` -- the deployed encoder+head forward with gene g perturbed in the
                           pseudobulk + region_pseudobulk paths (the SELECTED primitive:
                           :func:`per_gene_occlusion_deltas` / :func:`per_gene_permutation_deltas`,
                           and their ``_chunked`` SEA-AD full-cohort counterparts). Because a
                           pseudobulk-only perturbation leaves cell_data/cell_offsets fixed,
                           the CellTransformer cell branch is computed ONCE per batch/chunk and
                           reused across all 4785 genes via the model's
                           ``forward_with_cached_cell_emb`` boundary (D20: an EXACT ~5x
                           optimisation, cached-vs-naive max|diff| 1.2e-7); the NPT head still
                           attends over the FULL cohort (D17 regime unchanged).
  * composite ``y_hat``  -- the whole-model OCCLUSION prediction-change (P11): ``Delta =
                           y_hat(zero gene g) - y_hat(unocc) = Delta_base_occ +
                           Delta_residual_occ``, the valid single-perturbation Delta-y-hat
                           (``y_hat = y_base + f_hat_1``). The composite ALWAYS uses the
                           OCCLUSION base + residual deltas, even when the bake-off selects
                           permutation for the base/residual targets: summing two
                           UNCOORDINATED donor shuffles (base perm != residual perm) is not a
                           coherent prediction-change, so the composite is defined by
                           occlusion only. When occlusion is selected (the tie-default),
                           base/residual reuse the same occlusion deltas, so composite ==
                           base + residual.

FAITHFULNESS CAVEAT (pinned decision D14, inherited from the per-CT occlusion): the
gene perturbation is PSEUDOBULK-ONLY. Zeroing/shuffling gene g touches ONLY the
pseudobulk column ``[:, :, g]`` and (for the encoder) the ``region_pseudobulk`` column
``[:, :, :, g]``. It does NOT change ``cell_data`` / ``cell_offsets`` / ``ccc_edge_*`` /
``cell_type_mask``: gene g's expression persists in the per-cell transformer branch and
its CCC edges persist in the graph. The residual/composite delta is therefore an
HGT-pathway prediction change, NOT a complete gene removal.

The permutation primitive shuffles the gene column ACROSS DONORS (a fold-seeded donor
permutation), distinct from the P-floor's gene-axis-within-(donor,CT) shuffle; that
structural floor is a separate concern and is NOT computed here.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import r2_score

from scripts.resdec_mhe.tabpfn._helpers import build_regressor, predict_with_sigma
from src.analysis.replication.base_transport import (
    flatten_to_feature_set_A,
    select_top_k,
)
from src.analysis.whole_model.occlusion import (
    cache_cell_branch,
    deployed_residual_forward_cached,
    deployed_residual_forward_chunked_cached,
)

# Task 2.3 uses the raw bracket only (P4/P13 primary); the scale-align bracket is Task 2.7.
DEFAULT_BASE_BRACKET = "raw"

# The P1 tie band: if the two deletion-AUCs are within this, SELECT occlusion (consistency
# with the per-CT primitive, which is occlusion).
PRIMITIVE_TIE_TOL = 0.02

# The P10 deletion-AUC fraction step (5% steps -> 21 fractions 0.0 .. 1.0).
DELETION_STEP = 0.05

_PRIMITIVES = ("occlusion", "permutation")

# The P10 deletion-AUC is np.trapz (the trapezoidal rule). numpy 2.0 renamed np.trapz ->
# np.trapezoid (byte-identical implementation) and deprecated the old name; bind the
# non-deprecated alias when present so the pinned trapezoidal integration is unchanged
# across numpy versions without emitting a DeprecationWarning.
_trapz = getattr(np, "trapezoid", np.trapz)


# --------------------------------------------------------------------------- #
# Gene perturbation primitives (pseudobulk-only; D14)
# --------------------------------------------------------------------------- #
def zero_gene_in_pseudobulk(pseudobulk: np.ndarray, gene: int) -> np.ndarray:
    """Return a COPY of ``pseudobulk`` with gene COLUMN ``gene`` zeroed (all cell types).

    ``pseudobulk`` is ``[n, n_cell_types, n_genes]``; only ``[:, :, gene]`` is set to 0.
    The input array is not mutated. (The gene-column analogue of
    ``occlusion.zero_ct_pseudobulk``, which zeroes a cell-type row.)
    """
    occ = np.array(pseudobulk, copy=True)
    occ[:, :, gene] = 0.0
    return occ


def permute_gene_in_pseudobulk(
    pseudobulk: np.ndarray, gene: int, perm: np.ndarray
) -> np.ndarray:
    """Return a COPY of ``pseudobulk`` with gene column ``gene`` permuted across donors.

    ``perm`` is a donor permutation (length ``n``); the gene-g column ``[:, :, gene]``
    (all cell types of a donor move together) is reordered to ``[perm, :, gene]``. Every
    other column is unchanged and the input is not mutated. ``perm`` is supplied by the
    caller (fold-seeded) so the shuffle is deterministic and its value multiset is
    preserved (a permutation reorders, never adds/drops values).
    """
    occ = np.array(pseudobulk, copy=True)
    occ[:, :, gene] = np.asarray(pseudobulk)[np.asarray(perm), :, gene]
    return occ


def _gene_index(genes) -> torch.Tensor:
    """Normalise an int or 1-D gene selector to a 1-D long tensor (for column indexing)."""
    if torch.is_tensor(genes):
        idx = genes.reshape(-1).long()
    else:
        idx = torch.as_tensor(np.atleast_1d(np.asarray(genes)), dtype=torch.long)
    return idx


def zero_gene_in_batch(batch: dict, genes) -> dict:
    """Return a batch with gene column(s) ``genes`` zeroed in the pseudobulk paths ONLY.

    Shallow-copies ``batch`` (other keys shared by reference), then CLONES and zeroes
    ``pseudobulk[:, :, genes]`` and, when present, ``region_pseudobulk[:, :, :, genes]``.
    ``genes`` may be a single int or a 1-D array (the multi-gene form feeds the P10
    deletion curve, which zeroes the top-fraction gene SET at once). Every other key
    (``cell_data`` / ``cell_offsets`` / ``ccc_edge_*`` / ``cell_type_mask`` / ``cognition``
    / ``metadata`` / ``subject_ids`` / ...) is passed through UNCHANGED (D14). The input
    ``batch`` is not mutated. (The gene-column analogue of ``occlusion.occlude_ct_in_batch``.)
    """
    idx = _gene_index(genes)
    occ = dict(batch)
    pb = batch["pseudobulk"]
    pb_mod = pb.clone()
    pb_mod[:, :, idx] = 0.0
    occ["pseudobulk"] = pb_mod

    rpb = batch.get("region_pseudobulk")
    if torch.is_tensor(rpb):
        rpb_mod = rpb.clone()
        rpb_mod[:, :, :, idx] = 0.0  # [B, n_regions, n_cell_types, n_genes]
        occ["region_pseudobulk"] = rpb_mod
    return occ


def permute_gene_across_chunks(
    chunk_batches: list[dict], gene: int, perm: np.ndarray
) -> list[dict]:
    """Return copies of ``chunk_batches`` with gene ``gene`` permuted across ALL donors.

    The donor permutation ``perm`` (length ``N_total`` = the concatenated roster) is
    applied to the gene-g column over the WHOLE roster, then scattered back into
    per-chunk copies in the original chunk order, so "shuffle across donors" spans the
    full cohort even when the roster is chunked for encoder memory. Both
    ``pseudobulk[:, :, gene]`` and (when present) ``region_pseudobulk[:, :, :, gene]`` are
    permuted with the SAME donor permutation (keeping the two pseudobulk paths consistent,
    exactly as ``zero_gene_in_batch`` zeroes both). All other keys are shared by reference;
    the inputs are not mutated. A single-batch caller passes ``[batch]`` (perm length =
    that batch's donor count), giving a within-batch donor shuffle.
    """
    perm = np.asarray(perm)
    sizes = [int(cb["pseudobulk"].shape[0]) for cb in chunk_batches]
    n_total = int(sum(sizes))
    if perm.shape != (n_total,):
        raise ValueError(
            f"perm must be a length-{n_total} donor permutation over the concatenated "
            f"roster; got shape {perm.shape}"
        )
    perm_t = torch.as_tensor(perm, dtype=torch.long)

    full_pb = torch.cat([cb["pseudobulk"] for cb in chunk_batches], dim=0)  # [N, C, G]
    col = full_pb[perm_t, :, gene]  # [N, C]

    has_region = all(torch.is_tensor(cb.get("region_pseudobulk")) for cb in chunk_batches)
    if has_region:
        full_rpb = torch.cat(
            [cb["region_pseudobulk"] for cb in chunk_batches], dim=0
        )  # [N, R, C, G]
        rcol = full_rpb[perm_t, :, :, gene]  # [N, R, C]

    out: list[dict] = []
    start = 0
    for cb, size in zip(chunk_batches, sizes):
        sl = slice(start, start + size)
        new_cb = dict(cb)
        pb_mod = cb["pseudobulk"].clone()
        pb_mod[:, :, gene] = col[sl]
        new_cb["pseudobulk"] = pb_mod
        if has_region:
            rpb_mod = cb["region_pseudobulk"].clone()
            rpb_mod[:, :, :, gene] = rcol[sl]
            new_cb["region_pseudobulk"] = rpb_mod
        out.append(new_cb)
        start += size
    return out


# --------------------------------------------------------------------------- #
# BASE per-gene deltas (P4): fit-once, predict-many, gene-set restricted (P9)
# --------------------------------------------------------------------------- #
def _default_base_predict(reg, X_topk: np.ndarray) -> np.ndarray:
    """Default base prediction: TabPFN median via ``predict_with_sigma`` (drops sigma)."""
    mean, _sigma = predict_with_sigma(reg, X_topk)
    return np.asarray(mean)


def _genes_reachable_by_topk(top_k_indices, n_genes: int) -> list[int]:
    """The distinct gene indices the fold top-2000 flat selection can reach.

    Feature-set "A" is the ``(cell_type, gene)`` C-order flatten, so a flat index maps to
    ``gene = idx % n_genes``. A gene absent from EVERY selected ``(cell_type, gene)`` column
    cannot change any selected feature, so its base occlusion/permutation delta is EXACTLY
    zero (P9). Restricting the base loop to the reachable gene set is therefore an exact
    optimisation, not an approximation.
    """
    genes = {int(idx) % int(n_genes) for idx in np.asarray(top_k_indices).ravel()}
    return sorted(genes)


def base_per_gene_deltas(
    query_pseudobulk: np.ndarray,
    X_ctx_topk: np.ndarray,
    y_ctx: np.ndarray,
    top_k_indices,
    *,
    primitive: str,
    seed: int = 42,
    perm_seed: int = 0,
    device: str = "cpu",
    regressor_factory=build_regressor,
    base_predict=None,
    return_unoccluded: bool = False,
    predict_chunk_size: int = 1,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Per-(subject, gene) base occlusion/permutation deltas for one fold (P4).

    Fits the fold TabPFN ONCE on the (already top-k-selected) ROSMAP context
    ``X_ctx_topk`` / ``y_ctx`` (raw bracket, V2_6, ``ignore_pretraining_limits=False``),
    then, with the context UNCHANGED, predicts the unoccluded query and, for each gene the
    fold top-2000 selection can reach, the gene-perturbed query. ``Delta[:, g] =
    pred(gene-g-perturbed) - pred(unoccluded)``; every unreachable gene keeps an EXACT 0
    delta (P9).

    ``primitive`` selects the perturbation, matching the P1 bake-off choice used for all
    per-gene work: ``"occlusion"`` zeroes the gene column; ``"permutation"`` applies a
    fold-seeded donor permutation to it (a fresh permutation per gene from a single
    ``perm_seed``-seeded RNG, so the whole call is deterministic).

    Parameters
    ----------
    query_pseudobulk
        ``[n_query, 31, 4785]`` RAW pseudobulk (unflattened, so a gene column can be
        perturbed BEFORE the feature-set-"A" flatten). Its shape is validated by
        ``flatten_to_feature_set_A``.
    X_ctx_topk, y_ctx, top_k_indices
        The ROSMAP fold-train context (already top-k-selected), its ``cogn_global``
        labels, and the fold's top-2000 flat indices. Identical to ``base_ct_deltas``.
    primitive
        ``"occlusion"`` or ``"permutation"``.
    seed
        The TabPFN regressor random_state (canonical 42), SEPARATE from ``perm_seed`` so
        the base regressor stays byte-identical to ``base_ct_deltas`` regardless of the
        permutation stream.
    perm_seed
        The donor-permutation RNG seed (= fold index for the P1/P10 fold-seeded
        permutation). Ignored for ``primitive="occlusion"``.
    regressor_factory, base_predict
        Injectable regressor/predict for GPU-free tests (defaults = real TabPFN median).
    return_unoccluded
        When True, also return the unoccluded base prediction ``[n_query]``.

    predict_chunk_size
        How many perturbed queries to send per ``predict`` call. **Defaults to 1, the
        deployed behaviour, which reproduces every recorded number exactly.** This path is
        where the hours are: 1624 predicts per fold against the per-cell-type path's 32,
        213 to 316 min per SEA-AD region against 20, and the speedup is correspondingly
        larger (7.9x at chunk 2, 11.6x at 4, measured below).

        **DO NOT CARRY THE PER-CELL-TYPE DRIFT FIGURES ACROSS TO THIS PATH.** An earlier
        version of this docstring claimed the bins fell in the same places
        (0.003 per cent at chunk 4 and 8), from a scratchpad measurement. Driving THIS
        function on real ROSMAP fold-0 data (412-subject context, 104 query, **60
        reachable genes**) says otherwise:

            chunk    time   speedup   delta drift   rank rho
                1   67.5 s    1.00x        0.000%   1.000000
                2    8.5 s    7.93x     1135.468%   1.000000
                4    5.8 s   11.61x     2857.212%   0.999889
                8    7.8 s    8.66x     2857.812%   0.999889
               16    5.2 s   12.95x     2857.812%   0.999889
               32    6.1 s   11.07x     1486.599%   0.999889

        **The two columns do not extrapolate to production scale the same way, and the
        difference is structural.** DRIFT and RANK RHO transfer: each predict call carries
        ``chunk x n_query`` rows whatever the total gene count, so batch composition, and
        therefore TabPFN's normalisation, is identical at 1624 genes and at 60. SPEEDUP
        does NOT transfer: at 1624 reachable genes the fixed per-call overhead amortises
        over 27x more calls than it did here, so treat 7.9x to 12.9x as a lower bound on
        the production gain rather than as the number. Re-time before quoting a speedup;
        the drift figures stand as measured.

        **The MAGNITUDES do not survive chunking here at any size, and the RANKING very
        nearly does.** The drift is expressed against ``mean|delta|``, and a per-gene delta
        is tiny (one gene of 4785 perturbed, against a whole cell type on the other path),
        so the same absolute normalisation shift is enormous relative to this estimand.
        That is the point rather than an artifact: a per-gene MAGNITUDE claim cannot be
        made from a chunked run, while a per-gene RANKING survives at rho 0.99989.

        So the deployed default of 1 is not merely conservative here, it is required for
        any magnitude readout, while a RANK-only consumer can take the 7.9x to 12.9x.
        Stamp whatever is used with
        ``occlusion.occlusion_batching_provenance(chunk, path="per_gene")``. The ``path``
        argument is not cosmetic: the per-cell-type table would report this run's drift as
        0.005 per cent when it is about 2858, and the function REFUSES an unknown path
        rather than defaulting to one.

        Under ``primitive="permutation"`` the per-gene RNG draw stays inside the block and
        in gene order, so the permutation sequence is identical to the unchunked loop's.
        Drawing per block instead would silently re-seed the null.

    Returns
    -------
    numpy.ndarray or tuple
        ``[n_query, n_genes]`` deltas (float64); or ``(deltas, unoccluded[n_query])``.
    """
    if primitive not in _PRIMITIVES:
        raise ValueError(f"primitive must be one of {_PRIMITIVES}; got {primitive!r}")
    predict = _default_base_predict if base_predict is None else base_predict
    if int(predict_chunk_size) < 1:
        raise ValueError(
            f"predict_chunk_size must be at least 1, got {predict_chunk_size}"
        )
    predict_chunk_size = int(predict_chunk_size)
    query_pseudobulk = np.asarray(query_pseudobulk)
    n_query, _n_cell_types, n_genes = query_pseudobulk.shape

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

    deltas = np.zeros((n_query, n_genes), dtype=np.float64)
    rng = np.random.default_rng(perm_seed)
    reachable = list(_genes_reachable_by_topk(top_k_indices, n_genes))
    for lo in range(0, len(reachable), predict_chunk_size):
        block = reachable[lo : lo + predict_chunk_size]
        rows = []
        for g in block:
            if primitive == "occlusion":
                pert = zero_gene_in_pseudobulk(query_pseudobulk, g)
            else:
                # permutation: a fold-seeded donor permutation, fresh per gene. The draw
                # happens HERE, inside the block in gene order, so the RNG sequence is
                # the same one the unchunked loop consumed. Drawing per block, or
                # vectorising the draws, would silently re-seed the null.
                pert = permute_gene_in_pseudobulk(
                    query_pseudobulk, g, rng.permutation(n_query)
                )
            rows.append(
                select_top_k(flatten_to_feature_set_A(pert), top_k_indices)
            )
        stacked = rows[0] if len(rows) == 1 else np.concatenate(rows, axis=0)
        preds = np.asarray(predict(reg, stacked), dtype=np.float64)
        for i, g in enumerate(block):
            deltas[:, g] = preds[i * n_query : (i + 1) * n_query] - unocc
    if return_unoccluded:
        return deltas, unocc
    return deltas


# --------------------------------------------------------------------------- #
# RESIDUAL per-gene deltas: deployed encoder forward, cell branch cached (D20)
# --------------------------------------------------------------------------- #
# The per-gene loop re-runs the deployed forward 4785x, but a pseudobulk-only gene
# perturbation changes ONLY the pseudobulk (the HGT branch); the CellTransformer branch
# consumes ONLY cell_data/cell_offsets, IDENTICAL across all genes. So the cell branch
# (``model.encoder.compute_cell_emb_only``) + the FiLM metadata (``model._get_metadata``)
# are computed ONCE per batch/chunk (:func:`occlusion.cache_cell_branch`, shared with the
# per-CT occlusion/LOCO paths since D28-followup) and reused for the unoccluded + every
# per-gene forward via the model's sanctioned ``forward_with_cached_cell_emb`` boundary.
# This is an EXACT efficiency optimisation (D20: measured cached-vs-naive max|diff| 1.2e-7
# = float noise, ~5x faster by not recomputing the ~1.3M-cell transformer per gene); it
# does NOT change the full-cohort NPT regime (D17).
def per_gene_occlusion_deltas(model, batch: dict) -> np.ndarray:
    """Per-(subject, gene) residual OCCLUSION deltas for one fold's batch (cell branch cached).

    Caches the cell branch + FiLM metadata ONCE from the un-occluded ``batch``
    (:func:`occlusion.cache_cell_branch`), forwards the unoccluded batch once, then, for each gene
    ``g``, forwards ``zero_gene_in_batch(batch, g)`` (pseudobulk + region_pseudobulk column g
    zeroed; all other inputs held fixed) via :func:`deployed_residual_forward_cached` reusing
    the cached ``cell_emb``. ``Delta[:, g] = f_hat_1(occ) - f_hat_1(unocc)``. Identical (to
    float noise) to the naive per-gene forward because the cell branch consumes only
    cell_data/cell_offsets (unchanged across the occlusion); the gene-column analogue of
    ``occlusion.residual_ct_deltas``.

    Returns ``[n, n_genes]`` deltas (float64).
    """
    n_genes = int(batch["pseudobulk"].shape[2])
    cell_embs, meta_full = cache_cell_branch(model, [batch])
    cell_emb = cell_embs[0]

    unocc = np.asarray(
        deployed_residual_forward_cached(model, batch, cell_emb, meta_full), dtype=np.float64
    )
    n = unocc.shape[0]
    deltas = np.empty((n, n_genes), dtype=np.float64)
    for g in range(n_genes):
        occ_pred = np.asarray(
            deployed_residual_forward_cached(
                model, zero_gene_in_batch(batch, g), cell_emb, meta_full
            ),
            dtype=np.float64,
        )
        deltas[:, g] = occ_pred - unocc
    return deltas


def per_gene_permutation_deltas(model, batch: dict, *, seed: int) -> np.ndarray:
    """Per-(subject, gene) residual PERMUTATION deltas for one fold's batch (cell branch cached).

    Caches the cell branch + FiLM metadata ONCE from the un-perturbed ``batch``, forwards the
    unoccluded batch once, then, for each gene ``g``, applies a fold-seeded donor permutation
    to gene g's column (across the batch's donors) and forwards via
    :func:`deployed_residual_forward_cached` reusing the cached ``cell_emb`` (the permutation
    touches only the pseudobulk column, so the cached cell branch stays valid).
    ``Delta[:, g] = f_hat_1(perm) - f_hat_1(unocc)``. A single ``seed``-seeded RNG draws a
    fresh permutation per gene, so the whole call is deterministic (seed = fold index). The
    donor-permutation scope is the batch's donor axis, matching the deployed per-batch NPT
    inference context.

    Returns ``[n, n_genes]`` deltas (float64).
    """
    n = int(batch["pseudobulk"].shape[0])
    n_genes = int(batch["pseudobulk"].shape[2])
    cell_embs, meta_full = cache_cell_branch(model, [batch])
    cell_emb = cell_embs[0]

    unocc = np.asarray(
        deployed_residual_forward_cached(model, batch, cell_emb, meta_full), dtype=np.float64
    )
    deltas = np.empty((n, n_genes), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for g in range(n_genes):
        perm = rng.permutation(n)
        perm_batch = permute_gene_across_chunks([batch], g, perm)[0]
        occ_pred = np.asarray(
            deployed_residual_forward_cached(model, perm_batch, cell_emb, meta_full),
            dtype=np.float64,
        )
        deltas[:, g] = occ_pred - unocc
    return deltas


def per_gene_occlusion_deltas_chunked(
    model, chunk_batches: list[dict]
) -> tuple[np.ndarray, list[str]]:
    """Per-(subject, gene) residual OCCLUSION deltas over a full-cohort roster (cell branch cached).

    The SEA-AD full-cohort counterpart to :func:`per_gene_occlusion_deltas`: the roster is
    supplied as a list of donor-chunks (the DEFAULT driver path passes a SINGLE full-cohort
    chunk -- see below), the cell branch + FiLM metadata are cached ONCE per chunk
    (:func:`occlusion.cache_cell_branch`), and every forward runs through
    :func:`deployed_residual_forward_chunked_cached` (the encoder's non-cell path per chunk
    reusing that chunk's cached ``cell_emb``, the NPT head ONCE over the full-cohort
    embeddings). Each gene is zeroed in EVERY chunk. Because the head still attends over the
    full cohort and the cell branch is per-sample-independent, the deltas are identical (to
    float noise) to a naive per-gene full forward.

    OOM note (D20): caching the cell branch frees the ~12 GiB of transient CellTransformer
    activations from the per-gene loop, so a SINGLE full-cohort chunk (no encoder split)
    should fit even for the densest region (MEC). The driver defaults to one full-cohort
    chunk; encoder-split chunking (``chunk_batches`` = multiple chunks) is a memory lever to
    re-add ONLY if a real-GPU MEC run still OOMs, and it stays exact (the head sees the same
    full cohort either way).

    Returns ``(deltas [N, n_genes] float64, subject_ids)`` in chunk-concatenation order.
    """
    if not chunk_batches:
        raise ValueError("chunk_batches is empty; nothing to perturb")
    n_genes = _consistent_gene_count(chunk_batches)
    cell_embs, meta_full = cache_cell_branch(model, chunk_batches)

    unocc = np.asarray(
        deployed_residual_forward_chunked_cached(model, chunk_batches, cell_embs, meta_full),
        dtype=np.float64,
    )
    n = unocc.shape[0]
    deltas = np.empty((n, n_genes), dtype=np.float64)
    for g in range(n_genes):
        occ_chunks = [zero_gene_in_batch(cb, g) for cb in chunk_batches]
        occ = np.asarray(
            deployed_residual_forward_chunked_cached(model, occ_chunks, cell_embs, meta_full),
            dtype=np.float64,
        )
        deltas[:, g] = occ - unocc
    subject_ids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
    return deltas, subject_ids


def per_gene_permutation_deltas_chunked(
    model, chunk_batches: list[dict], *, seed: int
) -> tuple[np.ndarray, list[str]]:
    """Per-(subject, gene) residual PERMUTATION deltas over a full-cohort roster (cell branch cached).

    The SEA-AD full-cohort counterpart to :func:`per_gene_permutation_deltas`: the cell branch
    + FiLM metadata are cached ONCE per chunk, then for each gene a fold-seeded donor
    permutation over the WHOLE concatenated roster is applied (``permute_gene_across_chunks``)
    and the roster is forwarded through :func:`deployed_residual_forward_chunked_cached`
    (encoder non-cell path per chunk reusing the cached ``cell_emb``, head ONCE over the full
    cohort). The permutation touches only the pseudobulk column, so the cached cell branch
    stays valid, and the donor shuffle spans the full cohort even when the roster is chunked.
    The DEFAULT driver path passes a SINGLE full-cohort chunk (see
    :func:`per_gene_occlusion_deltas_chunked` for the OOM/chunking lever).

    Returns ``(deltas [N, n_genes] float64, subject_ids)`` in chunk-concatenation order.
    """
    if not chunk_batches:
        raise ValueError("chunk_batches is empty; nothing to perturb")
    n_genes = _consistent_gene_count(chunk_batches)
    cell_embs, meta_full = cache_cell_branch(model, chunk_batches)

    unocc = np.asarray(
        deployed_residual_forward_chunked_cached(model, chunk_batches, cell_embs, meta_full),
        dtype=np.float64,
    )
    n = unocc.shape[0]
    deltas = np.empty((n, n_genes), dtype=np.float64)
    rng = np.random.default_rng(seed)
    for g in range(n_genes):
        perm = rng.permutation(n)
        perm_chunks = permute_gene_across_chunks(chunk_batches, g, perm)
        occ = np.asarray(
            deployed_residual_forward_chunked_cached(model, perm_chunks, cell_embs, meta_full),
            dtype=np.float64,
        )
        deltas[:, g] = occ - unocc
    subject_ids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
    return deltas, subject_ids


def _consistent_gene_count(chunk_batches: list[dict]) -> int:
    """Return the shared pseudobulk gene count across chunks, or raise on a mismatch."""
    n_genes = int(chunk_batches[0]["pseudobulk"].shape[2])
    mismatched = [
        int(cb["pseudobulk"].shape[2])
        for cb in chunk_batches
        if int(cb["pseudobulk"].shape[2]) != n_genes
    ]
    if mismatched:
        raise ValueError(
            "all chunk_batches must share the pseudobulk gene count; "
            f"reference {n_genes}, mismatched {mismatched}"
        )
    return n_genes


# --------------------------------------------------------------------------- #
# Importance + P10 deletion-AUC + P1 primitive selection
# --------------------------------------------------------------------------- #
def per_gene_importance_from_deltas(deltas: np.ndarray) -> np.ndarray:
    """Per-gene importance = mean over subjects of ``|Delta|`` (mirror per-CT).

    ``deltas`` is ``[N, n_genes]``; returns ``[n_genes]`` = ``abs(deltas).mean(axis=0)``.
    The absolute value is taken BEFORE the mean, so a signed delta that cancels across
    subjects still contributes its magnitude (the same convention as
    ``occlusion.per_ct_importance_from_deltas``).

    THE DENOMINATOR IS EVERY SUBJECT, WHICH DILUTES THE BASE TARGET. On the base target
    a gene is reachable only in the folds whose top-2000 selection contains it, so its
    delta is identically zero for every subject in the other folds, and dividing by N
    rather than by the reachable count deflates it in proportion to how often the
    selection dropped it. Measured on ROSMAP (n=4785 genes, 5 folds):
    Spearman(importance, number of folds reaching the gene) = **+0.8238**, with mean
    importance rising 0.000816 -> 0.002009 -> 0.003587 -> 0.005928 -> 0.010927 for genes
    reached by 1 to 5 folds, a 13.4x range from the denominator alone.

    The convention is deliberate and defensible: out-of-fold, an unreachable gene
    genuinely does not move that donor's prediction, so its zero is a real zero. The
    consequence to carry is that the base ranking is PARTLY a ranking of XGBoost
    feature-selection stability, which is a property of the pipeline rather than of a
    cohort and therefore recurs wherever the pipeline is run. Consumers that read this
    as a per-gene effect size should use
    :func:`per_gene_importance_over_reaching_subjects` alongside it and report both.
    """
    arr = np.asarray(deltas)
    if arr.ndim != 2:
        raise ValueError(f"deltas must be 2-D [N, n_genes]; got shape {arr.shape}")
    return np.abs(arr).mean(axis=0)


def per_gene_importance_over_reaching_subjects(
    deltas: np.ndarray, fold: np.ndarray
) -> np.ndarray:
    """Per-gene importance averaged over only the subjects whose fold REACHES the gene.

    The undiluted counterpart of :func:`per_gene_importance_from_deltas`. A gene is
    treated as reached in a fold when its delta is nonzero for at least one subject of
    that fold, which is the same test the reachability audit uses and needs no access to
    the top-k index files. A gene reached by no fold returns 0.0 rather than NaN, so the
    two vectors remain elementwise comparable.

    Neither vector is the correct one in general. They answer different questions: the
    diluted one asks how much this gene moves predictions ACROSS THE COHORT, the
    undiluted one asks how much it moves them WHERE IT IS IN THE MODEL. Emit both so the
    choice is visible to whoever ranks on it.
    """
    arr = np.abs(np.asarray(deltas))
    if arr.ndim != 2:
        raise ValueError(f"deltas must be 2-D [N, n_genes]; got shape {arr.shape}")
    folds = np.asarray(fold).reshape(-1)
    if folds.shape[0] != arr.shape[0]:
        raise ValueError(
            f"fold has {folds.shape[0]} entries for {arr.shape[0]} subjects"
        )
    total = np.zeros(arr.shape[1], dtype=np.float64)
    count = np.zeros(arr.shape[1], dtype=np.float64)
    for f in np.unique(folds):
        rows = folds == f
        block = arr[rows]
        reached = block.sum(axis=0) > 0
        total[reached] += block[:, reached].sum(axis=0)
        count[reached] += float(rows.sum())
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def deletion_fractions(step: float = DELETION_STEP) -> np.ndarray:
    """The deletion-curve fractions ``[0.0, step, ..., 1.0]`` (5% steps -> 21 points)."""
    return np.round(np.arange(0.0, 1.0 + step / 2.0, step), 8)


def _masked_r2(true_y: np.ndarray, pred: np.ndarray) -> float:
    """R2 on the finite-label subset (D19 mask; a no-op on all-finite ROSMAP cognition).

    NaN when the finite subset has < 2 rows. The deletion-AUC is ROSMAP-only (finite
    cognition), so the mask never drops a row there; it is applied for uniformity with the
    label-scored LOCO path.
    """
    a = np.asarray(true_y, dtype=np.float64)
    b = np.asarray(pred, dtype=np.float64)
    mask = np.isfinite(a)
    if int(mask.sum()) < 2:
        return float("nan")
    return float(r2_score(a[mask], b[mask]))


def deletion_auc(
    predict_fn,
    importance: np.ndarray,
    true_y: np.ndarray,
    *,
    step: float = DELETION_STEP,
) -> tuple[float, np.ndarray, np.ndarray]:
    """P10 deletion-AUC: faithfulness of a per-gene importance RANKING.

    Removes genes in DESCENDING importance order in ``step`` (5%) fractions; at each
    fraction the top-``round(f * n_genes)`` genes are ZEROED (via ``predict_fn``) and the
    scored target's prediction R2 vs ``true_y`` is recorded. deletion-AUC =
    ``np.trapz(R2, fractions)``. LOWER = more faithful (removing the top-ranked genes drops
    R2 fast). Deterministic: the descending order uses a stable argsort (importance ties
    broken by index), so no random subset is drawn.

    ``predict_fn(genes_to_zero: np.ndarray[int]) -> preds [N]`` encapsulates the model,
    the batch(es), the gene-zeroing, and the forward (the driver closes over the residual
    encoder forward, scoring the residual target's prediction f_hat_1 against the true
    cognition label; P10 "the target's prediction R2 (residual target)"). At fraction 0.0
    it is called with an empty gene set (the unperturbed baseline); at 1.0 with all genes.

    Returns ``(auc, fractions, r2_values)``.
    """
    importance = np.asarray(importance)
    if importance.ndim != 1:
        raise ValueError(f"importance must be 1-D [n_genes]; got shape {importance.shape}")
    true_y = np.asarray(true_y, dtype=np.float64)
    n_genes = int(importance.shape[0])
    order = np.argsort(-importance, kind="stable")  # descending importance, stable ties
    fractions = deletion_fractions(step)

    r2_values = np.empty(fractions.shape[0], dtype=np.float64)
    for i, frac in enumerate(fractions):
        k = int(round(float(frac) * n_genes))
        genes_to_zero = order[:k]
        preds = np.asarray(predict_fn(genes_to_zero), dtype=np.float64)
        r2_values[i] = _masked_r2(true_y, preds)
    auc = float(_trapz(r2_values, fractions))
    return auc, fractions, r2_values


def select_primitive(
    occ_auc: float, perm_auc: float, *, tol: float = PRIMITIVE_TIE_TOL
) -> tuple[str, float]:
    """P1 selection: the LOWER deletion-AUC wins; ties (within ``tol``) go to occlusion.

    ``occlusion`` is the default (consistency with the per-CT primitive), so it is chosen
    whenever ``perm_auc`` does not beat ``occ_auc`` by MORE than ``tol``. Returns
    ``(primitive, chosen_auc)``.
    """
    if perm_auc < occ_auc - tol:
        return "permutation", float(perm_auc)
    return "occlusion", float(occ_auc)


__all__ = [
    "DEFAULT_BASE_BRACKET",
    "DELETION_STEP",
    "PRIMITIVE_TIE_TOL",
    "base_per_gene_deltas",
    "deletion_auc",
    "deletion_fractions",
    "per_gene_importance_from_deltas",
    "per_gene_importance_over_reaching_subjects",
    "per_gene_occlusion_deltas",
    "per_gene_occlusion_deltas_chunked",
    "per_gene_permutation_deltas",
    "per_gene_permutation_deltas_chunked",
    "permute_gene_across_chunks",
    "permute_gene_in_pseudobulk",
    "select_primitive",
    "zero_gene_in_batch",
    "zero_gene_in_pseudobulk",
]
