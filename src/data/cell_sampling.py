"""
Cell sampling strategies for Set Transformer branch.

Handles sampling cells from each cell type for cell-level modeling,
with various strategies for handling variable cell counts.
"""

import logging
from typing import Literal

import numpy as np
from anndata import AnnData

from src.data.constants import EPSILON_POSITIVE_FLOOR

logger = logging.getLogger(__name__)


class CellSampler:
    """
    Sample cells from each cell type for Set Transformer input.

    Strategies:
    - random: Uniform random sampling
    - stratified: Sample proportionally to preserve distribution
    - importance: Use metadata to prioritize certain cells (future)

    Note on Worker Reproducibility:
        When using DataLoader with num_workers > 0, each worker process gets a
        copy of the dataset (including this sampler) with the same RNG state.
        Worker-level re-seeding is handled by _worker_init_fn() in
        src.data.collate, which seeds each worker's CellSampler.rng with
        (base_seed + worker_id) for unique but reproducible samples per worker.

    Reproducibility scope (canonical vs on-the-fly):
        This sampler holds a single shared ``self.rng`` that is advanced by the
        DataLoader __getitem__ visitation order. Identical sampled barcodes
        across runs therefore require num_workers, batch_size, and DDP
        world_size to be held constant, and the on-the-fly path does not assert
        this. PrecomputedDataset is the canonical reproducible path: it reads
        deterministic precomputed pseudobulk/cell features from disk and does
        not invoke this sampler, so reported results are independent of loader
        worker/batch/world-size configuration. Use CellSampler.sample() on the
        on-the-fly path for augmentation only, where draw-to-draw variation is
        acceptable, not for runs whose numbers must reproduce exactly.
    """

    def __init__(
        self,
        max_cells_per_type: int = 1000,
        min_cells_threshold: int = 50,
        strategy: Literal["random", "stratified", "importance"] = "random",
        seed: int | None = None,
    ):
        """
        Initialize sampler.

        Args:
            max_cells_per_type: Maximum cells to sample per cell type
            min_cells_threshold: Minimum cells required to include cell type
            strategy: Sampling strategy
            seed: Random seed for reproducibility
        """
        self.max_cells_per_type = max_cells_per_type
        self.min_cells_threshold = min_cells_threshold
        self.strategy = strategy
        self.rng = np.random.default_rng(seed)

    def sample(
        self,
        adata: AnnData,
        cell_type_column: str = "supercluster_name",
        cell_types: list[str] | None = None,
        precomputed_indices: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """
        Sample cells from each cell type.

        Args:
            adata: AnnData object (single subject)
            cell_type_column: Column containing cell type labels
            cell_types: List of cell types to sample (in order)
            precomputed_indices: Optional pre-computed dict mapping cell_type_name
                -> np.ndarray of positional indices. When provided, skips the
                per-cell-type np.where scan (perf optimization from __getitem__).

        Returns:
            Dictionary mapping cell_type -> array of cell indices
        """
        if cell_types is None:
            cell_types = adata.obs[cell_type_column].unique().tolist()

        sampled_indices = {}

        for ct_name in cell_types:
            if precomputed_indices is not None:
                ct_indices = precomputed_indices.get(ct_name, np.array([], dtype=np.int64))
                ct_mask = None  # Lazily computed below if needed
            else:
                ct_mask = adata.obs[cell_type_column] == ct_name
                ct_indices = np.where(ct_mask.values)[0]
            n_cells = len(ct_indices)

            if n_cells < self.min_cells_threshold:
                # Not enough cells, skip this cell type
                sampled_indices[ct_name] = np.array([], dtype=np.int64)
                continue

            if n_cells <= self.max_cells_per_type:
                # Take all cells
                sampled_indices[ct_name] = ct_indices
            else:
                # Sample based on strategy
                if self.strategy == "random":
                    sampled = self._random_sample(ct_indices)
                elif self.strategy == "stratified":
                    # Reconstruct boolean mask if we used precomputed indices
                    if ct_mask is None:
                        ct_mask = adata.obs[cell_type_column] == ct_name
                    sampled = self._stratified_sample(adata, ct_indices, ct_mask)
                elif self.strategy == "importance":
                    # Reconstruct boolean mask if we used precomputed indices
                    if ct_mask is None:
                        ct_mask = adata.obs[cell_type_column] == ct_name
                    sampled = self._importance_sample(adata, ct_indices, ct_mask)
                else:
                    raise ValueError(f"Unknown strategy: {self.strategy}")

                sampled_indices[ct_name] = sampled

        return sampled_indices

    def _random_sample(self, indices: np.ndarray) -> np.ndarray:
        """Uniform random sampling without replacement."""
        return self.rng.choice(indices, self.max_cells_per_type, replace=False)

    def _stratified_sample(
        self,
        adata: AnnData,
        indices: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Stratified sampling to preserve within-type distribution.

        Uses clustering or metadata to define strata.
        """
        # Check if clustering exists
        if "leiden" in adata.obs.columns:
            strata_col = "leiden"
        elif "louvain" in adata.obs.columns:
            strata_col = "louvain"
        else:
            # Fall back to random sampling
            return self._random_sample(indices)

        # Get strata for these cells.
        # Alignment note: `indices` (from np.where(mask.values)[0]) and
        # `adata.obs.loc[mask, strata_col].values` iterate True positions
        # in the same positional order by definition of boolean indexing,
        # so strata[i] always corresponds to indices[i].
        strata = adata.obs.loc[mask, strata_col].values

        # Sample proportionally from each stratum
        unique_strata, counts = np.unique(strata, return_counts=True)
        total_cells = len(indices)
        samples_per_stratum = (counts / total_cells * self.max_cells_per_type).astype(int)

        # Ensure we get exactly max_cells_per_type
        diff = self.max_cells_per_type - samples_per_stratum.sum()
        if diff > 0:
            # Add remaining samples to largest strata
            largest_strata_idx = np.argsort(counts)[-diff:]
            samples_per_stratum[largest_strata_idx] += 1
        elif diff < 0:
            # Rounding produced more than max_cells_per_type; reduce largest strata
            excess = -diff
            largest_first = np.argsort(counts)[::-1]
            for idx in largest_first:
                reduce = min(excess, samples_per_stratum[idx])
                samples_per_stratum[idx] -= reduce
                excess -= reduce
                if excess == 0:
                    break

        # Note: if a stratum has fewer cells than its allocated quota, we take
        # all available cells. The shortfall is NOT redistributed to other strata,
        # so the final count may be less than max_cells_per_type. This is acceptable
        # because downstream padding handles variable-length cell arrays.
        sampled_parts = []
        for stratum, n_samples in zip(unique_strata, samples_per_stratum):
            stratum_mask = strata == stratum
            stratum_indices = indices[stratum_mask]

            if len(stratum_indices) <= n_samples:
                sampled_parts.append(stratum_indices)
            else:
                sampled_parts.append(self.rng.choice(stratum_indices, n_samples, replace=False))

        result_arr = np.concatenate(sampled_parts) if sampled_parts else np.array([], dtype=np.int64)
        result = result_arr[:self.max_cells_per_type]
        # Surface any shortfall > 10 % at debug level so non-uniform
        # information gradients across subjects are visible to anyone
        # tracing why a model treats two samples differently.
        if len(result) < 0.9 * self.max_cells_per_type:
            logger.debug(
                "Stratified sampling returned %d/%d cells (%.0f%%) — "
                "strata too small for full allocation. Per-subject cell "
                "count varies; downstream padding handles the variable "
                "length but the model sees fewer cells from this subject.",
                len(result), self.max_cells_per_type,
                100 * len(result) / self.max_cells_per_type,
            )
        return result

    # Default candidate columns for importance sampling, tried in order. The
    # explicit list documents the assumed scanpy QC convention; a caller can
    # override via the cell_sampling.importance_score_columns config knob if
    # needed.
    DEFAULT_IMPORTANCE_COLUMNS: tuple[str, ...] = (
        "importance_score",
        "n_genes",
    )

    def _importance_sample(
        self,
        adata: AnnData,
        indices: np.ndarray,
        mask: np.ndarray,
        importance_columns: tuple[str, ...] | None = None,
    ) -> np.ndarray:
        """
        Importance sampling based on cell-level scores.

        Can use QC metrics, expression of marker genes, etc.

        Args:
            adata: Per-subject AnnData.
            indices: Pre-derived positional indices for the cell type.
            mask: Boolean mask on adata.obs picking out the cell type.
            importance_columns: Override of the default candidate column list.
                If ``None``, uses :attr:`DEFAULT_IMPORTANCE_COLUMNS`.
        """
        # Derive indices from mask to guarantee alignment between mask and indices.
        # This prevents silent bugs if the caller ever passes non-aligned arguments.
        derived_indices = np.where(mask.values if hasattr(mask, 'values') else mask)[0]
        if len(derived_indices) != len(indices):
            raise ValueError(
                f"mask/indices mismatch: mask selects {len(derived_indices)} cells "
                f"but indices has {len(indices)} entries"
            )
        indices = derived_indices

        # Pick the first available candidate column.
        candidates = importance_columns or self.DEFAULT_IMPORTANCE_COLUMNS
        scores = None
        for col in candidates:
            if col in adata.obs.columns:
                scores = adata.obs.loc[mask, col].values
                break
        if scores is None:
            logger.debug(
                "Importance sampling: none of %s in adata.obs; "
                "falling back to random sample.",
                candidates,
            )
            return self._random_sample(indices)

        # Guard against NaN: fill with column median so non-NaN cells keep
        # their importance signal instead of dropping to a flat random sample.
        if np.isnan(scores).any():
            n_nan = int(np.isnan(scores).sum())
            finite = scores[~np.isnan(scores)]
            if finite.size == 0:
                logger.debug(
                    "Importance sampling: column has all-NaN values; "
                    "falling back to random sample."
                )
                return self._random_sample(indices)
            median = float(np.median(finite))
            scores = np.where(np.isnan(scores), median, scores)
            logger.debug(
                "Importance sampling: filled %d NaN scores with median (%.3g).",
                n_nan, median,
            )

        # Convert to probabilities (higher score = higher probability)
        scores = scores - scores.min() + EPSILON_POSITIVE_FLOOR  # Ensure positive
        probs = scores / scores.sum()

        # Sample without replacement using probabilities
        sampled = self.rng.choice(
            indices,
            size=self.max_cells_per_type,
            replace=False,
            p=probs,
        )

        return sampled


def subsample_adata(
    adata: AnnData,
    max_cells_per_type: int = 1000,
    cell_type_column: str = "supercluster_name",
    seed: int = 42,
) -> AnnData:
    """
    Subsample AnnData to have at most max_cells per cell type.

    Useful for reducing memory during preprocessing. Unlike CellSampler.sample(),
    this function does not enforce min_cells_threshold — all cell types are
    retained regardless of count. This is appropriate for preprocessing where
    we want to keep all cell types for pseudobulk computation.

    Args:
        adata: Full AnnData
        max_cells_per_type: Maximum cells per cell type
        cell_type_column: Column for cell type labels
        seed: Random seed

    Returns:
        Subsampled AnnData
    """
    rng = np.random.default_rng(seed)

    keep_parts = []

    for ct_name in adata.obs[cell_type_column].unique():
        ct_mask = adata.obs[cell_type_column] == ct_name
        ct_indices = np.where(ct_mask.values)[0]

        if len(ct_indices) <= max_cells_per_type:
            keep_parts.append(ct_indices)
        else:
            sampled = rng.choice(ct_indices, max_cells_per_type, replace=False)
            keep_parts.append(sampled)

    keep_indices = np.concatenate(keep_parts) if keep_parts else np.array([], dtype=np.int64)
    keep_indices.sort()  # in-place sort, avoids Python sorted()

    return adata[keep_indices].copy()


def get_cell_type_counts(
    adata: AnnData,
    subject_column: str = "ROSMAP_IndividualID",
    cell_type_column: str = "supercluster_name",
) -> dict[str, dict[str, int]]:
    """
    Get cell counts per cell type per subject.

    Args:
        adata: AnnData object
        subject_column: Column for subject IDs
        cell_type_column: Column for cell type labels

    Returns:
        Nested dict: subject_id -> cell_type -> count
    """
    counts = {}

    for subject_id in adata.obs[subject_column].unique():
        subject_mask = adata.obs[subject_column] == subject_id
        ct_counts = adata.obs.loc[subject_mask, cell_type_column].value_counts()
        counts[subject_id] = ct_counts.to_dict()

    return counts


def filter_subjects_by_cell_coverage(
    adata: AnnData,
    required_cell_types: list[str],
    min_cells_per_type: int = 50,
    subject_column: str = "ROSMAP_IndividualID",
    cell_type_column: str = "supercluster_name",
) -> list[str]:
    """
    Filter to subjects having minimum cells in required cell types.

    Args:
        adata: AnnData object
        required_cell_types: Cell types that must be present
        min_cells_per_type: Minimum cells required per type
        subject_column: Column for subject IDs
        cell_type_column: Column for cell type labels

    Returns:
        List of subject IDs meeting criteria
    """
    counts = get_cell_type_counts(adata, subject_column, cell_type_column)

    valid_subjects = []
    for subject_id, ct_counts in counts.items():
        has_all = True
        for ct in required_cell_types:
            if ct_counts.get(ct, 0) < min_cells_per_type:
                has_all = False
                break

        if has_all:
            valid_subjects.append(subject_id)

    return valid_subjects
