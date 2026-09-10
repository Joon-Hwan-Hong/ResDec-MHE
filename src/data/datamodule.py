"""LightningDataModule for DDP-safe data loading."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import lightning.pytorch as pl
import torch
from omegaconf import DictConfig

from src.data.collate import create_dataloader
from src.data.datasets import CognitiveResilienceDataset, PrecomputedDataset
from src.data.feature_loaders import (
    load_residualized_targets,
    load_trajectory_targets,
)
from src.data.prefetch import ThreadedPrefetcher
from src.data.splits import get_fold_subjects, get_final_train_subjects

if TYPE_CHECKING:
    import anndata
    import pandas as pd

logger = logging.getLogger(__name__)


class CognitiveResilienceDataModule(pl.LightningDataModule):
    """LightningDataModule for cognitive resilience prediction.

    Wraps dataset creation and DataLoader construction for DDP-safe training.
    Lightning automatically adds DistributedSampler when strategy="ddp".

    Note: For reproducible validation, use PrecomputedDataset (precomputed .pt features).
    On-the-fly CognitiveResilienceDataset uses random cell sampling which introduces
    stochastic variation in val/test metrics.

    Args:
        config: Full experiment config (needs data section)
        metadata: Subject-level metadata DataFrame
        splits: Splits dict from create_stratified_splits or load_splits
        fold_idx: CV fold index (0-indexed)
        precomputed_dir: If provided, use PrecomputedDataset
        adata: AnnData object (required if precomputed_dir is None)
        final_mode: If True, train on full train_val_pool, test on holdout
        liana_results: Dict mapping subject_id -> LIANA+ DataFrame for CCC edges
            (only used with on-the-fly CognitiveResilienceDataset, not PrecomputedDataset)
        preloaded_cache: Pre-loaded subject tensors from
            ``PrecomputedDataset.load_subject_cache``. Eliminates per-trial disk I/O
            during HPO. Only used with PrecomputedDataset.
    """

    def __init__(
        self,
        config: DictConfig,
        metadata: pd.DataFrame,
        splits: dict,
        fold_idx: int,
        precomputed_dir: str | Path | None = None,
        adata: anndata.AnnData | None = None,
        final_mode: bool = False,
        liana_results: dict[str, pd.DataFrame] | None = None,
        preloaded_cache: dict[str, dict] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.metadata = metadata
        self.splits = splits
        self.fold_idx = fold_idx
        self._prefetchers: list[ThreadedPrefetcher] = []
        self.precomputed_dir = Path(precomputed_dir) if precomputed_dir is not None else None
        self.adata = adata
        self.final_mode = final_mode
        self.liana_results = liana_results
        self.preloaded_cache = preloaded_cache

        self._data_cfg = config.data
        self._dl_cfg = self._data_cfg.dataloader
        self.batch_size = self._dl_cfg.batch_size

        self._train_ds = None
        self._val_ds = None
        self._test_ds = None

        # Train-only age stats for FiLM metadata z-scoring. Populated in
        # ``setup()`` from the fold's train subjects — val/test use the same
        # stats to avoid leakage.
        self._train_age_mean: float | None = None
        self._train_age_std: float | None = None

        # sha256 of every ante-mortem content-shuffle permutation this datamodule drew, one per
        # split it built a dataset for, so the run's own output records WHICH permutation its
        # control trained under rather than only that one happened. Empty for every arm that does
        # not set data.serum_film.content_shuffle.
        self.content_shuffle_digests: list[str] = []

        # Variant-target override: when cfg.data.residualize_against is set,
        # setup() injects fold-specific residual targets as a synthetic
        # metadata column and stores the column name here so _make_dataset
        # passes it as target_column. Empty string means use raw cogn_global.
        self._target_column_override: str = ""

        # Per-visit trajectory target, loaded in setup() when cfg.data.trajectory is set and left
        # None otherwise. None is what keeps every other arm's sample dict, batch dict and
        # state_dict exactly what they are today.
        self._visit_records: dict[str, tuple] | None = None

    @property
    def _effective_num_workers(self) -> int:
        """Return 0 workers when using precomputed (heap-loaded) data.

        With heap-loaded .pt files, __getitem__ is a dict lookup on
        in-memory tensors (O(1), no disk I/O).  DataLoader workers
        add no throughput benefit but their fork() fails under
        overcommit_memory=2 because process-private pages are counted
        toward the commit limit.  This applies regardless of GPU count.
        """
        if self.precomputed_dir is not None:
            return 0
        return self._dl_cfg.get("num_workers", 4)

    def setup(self, stage: str | None = None) -> None:
        """Create datasets for the appropriate splits.

        Note: No idempotency guard (e.g., ``if self._train_ds is not None: return``)
        because Lightning may call setup() multiple times with different stages,
        and the CV loop legitimately recreates DataModules with different fold_idx.
        Recreating datasets is cheap (index-only, no data copy).
        """
        # Variant-target injection: when cfg.data.residualize_against is set,
        # the dataset classes read targets from metadata.loc[sid, target_column],
        # so the cleanest wire-up for a per-fold residual target is to inject
        # the fold's residuals as a synthetic metadata column and override
        # target_column. (Plan Task 4 originally proposed swapping a
        # load_targets() call, but the datamodule does not own that call —
        # the dataset does.)
        rcfg = self._data_cfg.get("residualize_against")
        if rcfg is not None and self.final_mode:
            raise NotImplementedError(
                "final_mode=True with cfg.data.residualize_against is not "
                "supported: residual cache is per-fold; final_mode trains on "
                "the full train_val_pool with no fold structure. Use per-fold "
                "training and aggregate, or extend "
                "scripts/resdec_mhe/cogn_residual/compute_residual_target.py to "
                "emit a final-mode cache."
            )
        if rcfg is not None:
            cache_dir = Path(rcfg.cache_dir)
            override_col = f"_residual_target_fold{self.fold_idx}"
            stale = [
                c for c in self.metadata.columns
                if c.startswith("_residual_target_fold")
            ]
            if stale:
                self.metadata = self.metadata.drop(columns=stale)
            # expected_axes makes cfg.data.residualize_against.axes load-bearing. Residualization
            # happens only in compute_residual_target.py, driven by its --axes argument, so without
            # this the config's axes are decorative and the log line below would assert the config's
            # claim as though it were the run's provenance.
            residuals = load_residualized_targets(
                subject_ids=self.metadata["ROSMAP_IndividualID"].tolist(),
                cache_dir=cache_dir, fold_idx=self.fold_idx,
                expected_axes=list(rcfg.axes),
            )
            self.metadata = self.metadata.copy()
            self.metadata[override_col] = self.metadata[
                "ROSMAP_IndividualID"
            ].map(residuals)
            self._target_column_override = override_col
            logger.info(
                "Variant residualized target injected: fold=%d cache=%s "
                "n_subjects=%d (axes=%s)",
                self.fold_idx, cache_dir, len(residuals),
                list(rcfg.axes),
            )

        # Per-visit trajectory target. Opt-in, and deliberately independent of the scalar target
        # above: the trajectory arm keeps the deployed scalar as `cognition` so val/r2 stays the
        # deployed reading, and adds the visits alongside it.
        tcfg = self._data_cfg.get("trajectory")
        if tcfg is not None:
            if self.final_mode:
                raise NotImplementedError(
                    "final_mode=True with cfg.data.trajectory is not supported: the visit cache is "
                    "per-fold because its two pathology fits are, and final_mode has no fold "
                    "structure. Extend compute_trajectory_target.py to emit a final-mode cache."
                )
            self._visit_records = load_trajectory_targets(
                subject_ids=self.metadata["ROSMAP_IndividualID"].tolist(),
                cache_dir=Path(tcfg.cache_dir), fold_idx=self.fold_idx,
                expected_axes=list(tcfg.axes),
            )
            n_visits = sum(len(v[0]) for v in self._visit_records.values())
            logger.info(
                "Trajectory target injected: fold=%d cache=%s %d donors, %d dated visits",
                self.fold_idx, tcfg.cache_dir, len(self._visit_records), n_visits,
            )

        if self.final_mode:
            train_subjects = get_final_train_subjects(self.splits)
            test_subjects = self.splits["holdout_test"]

            # Compute TRAIN-only age stats for FiLM metadata z-scoring.
            # Val/test datasets reuse these same stats to avoid leakage.
            self._compute_train_age_stats(train_subjects)

            if stage in ("fit", None):
                self._train_ds = self._make_dataset(train_subjects)
                if len(self._train_ds) == 0:
                    raise ValueError(
                        f"Training dataset is empty after filtering. "
                        f"Original: {len(train_subjects)} subjects. "
                        f"Check that .pt files exist or adata contains these subjects."
                    )
                logger.info(
                    "Final mode: %d train subjects", len(train_subjects)
                )
            if stage in ("test", None):
                self._test_ds = self._make_dataset(test_subjects)
                logger.info(
                    "Final mode: %d holdout test subjects", len(test_subjects)
                )
        else:
            train_subjects = get_fold_subjects(
                self.splits, fold_idx=self.fold_idx, split_type="train"
            )
            val_subjects = get_fold_subjects(
                self.splits, fold_idx=self.fold_idx, split_type="val"
            )

            # Compute TRAIN-only age stats for FiLM metadata z-scoring.
            # Val/test datasets reuse these same stats to avoid leakage.
            self._compute_train_age_stats(train_subjects)

            if stage in ("fit", None):
                self._train_ds = self._make_dataset(train_subjects)
                self._val_ds = self._make_dataset(val_subjects)
                if len(self._train_ds) == 0:
                    raise ValueError(
                        f"Training dataset is empty after filtering (fold {self.fold_idx}). "
                        f"Original: {len(train_subjects)} subjects. "
                        f"Check that .pt files exist or adata contains these subjects."
                    )
                if len(self._val_ds) == 0:
                    raise ValueError(
                        f"Validation dataset is empty after filtering (fold {self.fold_idx}). "
                        f"Original: {len(val_subjects)} subjects."
                    )
                logger.info(
                    "Fold %d: %d train, %d val subjects",
                    self.fold_idx, len(train_subjects), len(val_subjects),
                )
            if stage in ("test", None):
                test_subjects = get_fold_subjects(
                    self.splits, fold_idx=self.fold_idx, split_type="test"
                )
                self._test_ds = self._make_dataset(test_subjects)

    @property
    def train_dataset(self):
        """Public access to the training dataset (used by LightningModule for 1/N KL scaling)."""
        return self._train_ds

    @property
    def _is_ddp(self) -> bool:
        """True iff a Trainer is attached and ``world_size > 1`` (DDP active).

        Centralises the "trainer is attached and CUDA is in use under DDP"
        check that the train/val/test dataloader builders previously
        repeated three times.
        """
        return (
            torch.cuda.is_available()
            and self.trainer is not None
            and self.trainer.world_size > 1
        )

    @property
    def train_target_mean(self) -> float | None:
        """Compute mean of training targets for data-driven prior centering.

        Returns None if training dataset has not been created yet (setup not called)
        or if the dataset is empty.
        """
        if self._train_ds is None or len(self._train_ds) == 0:
            return None
        # Direct array access avoids N __getitem__ calls + dict construction.
        # Both CognitiveResilienceDataset and PrecomputedDataset expose
        # ``_target_array``; gate on hasattr to fail soft against future
        # dataset replacements (caller can recover by walking __getitem__).
        if not hasattr(self._train_ds, "_target_array"):
            return None
        return float(np.mean(self._train_ds._target_array))

    def _make_dataset(self, subject_ids: list[str]):
        """Create a dataset for the given subject IDs."""
        meta_csv = self._resolve_meta_csv()
        target_column = self._target_column_override or self._data_cfg.get(
            "target_column", "cogn_global"
        )
        # Variant override fallback, NARROWED 2026-08-14 to its stated purpose.
        #
        # WHAT IT IS FOR: holdout_test subjects are NOT in the per-fold residual cache
        # (the cache spans train_val_pool only), so their override value is NaN and the
        # dataset falls back to the raw target rather than crashing.
        #
        # WHY IT IS NOW GUARDED: as written, ANY NaN in the override column silently
        # swapped the WHOLE dataset onto the raw target. That is a silent substitution of
        # the estimand, and it is not hypothetical. The `slope_cogn_global` panel target is
        # undefined for the 48 subjects with fewer than 3 visits; `holdout_test` is EMPTY in
        # `outputs/splits.json`, so all 48 sit in the train/val pool. Training that target
        # would have fired this fallback on every fold, completed green, and reported a
        # "slope resilience" result that was in fact raw `cogn_global`, with a log line
        # blaming "likely holdout_test" that would have been false.
        #
        # The fallback therefore applies ONLY where its premise holds: the NaN subjects are
        # a subset of holdout_test. Anything else raises, because a target that is undefined
        # for part of the training cohort is a decision about the cohort, not something a
        # loader may resolve on its own.
        if self._target_column_override:
            mcol = self.metadata.set_index("ROSMAP_IndividualID")[
                self._target_column_override
            ]
            requested = [s for s in subject_ids if s in mcol.index]
            nan_ids = set(mcol.loc[requested].index[mcol.loc[requested].isna()])
            if nan_ids:
                holdout = set(self.splits.get("holdout_test") or [])
                unexplained = nan_ids - holdout
                if unexplained:
                    raise ValueError(
                        f"Variant target override '{self._target_column_override}' is NaN "
                        f"for {len(nan_ids)} requested subject(s), of which "
                        f"{len(unexplained)} are NOT in holdout_test "
                        f"(e.g. {sorted(unexplained)[:5]}). The fallback to the raw target "
                        f"exists only for holdout_test subjects absent from the per-fold "
                        f"residual cache. Silently substituting the raw target here would "
                        f"train and score a DIFFERENT ESTIMAND than the one requested. "
                        f"Decide explicitly how the undefined subjects are handled (restrict "
                        f"the cohort and rebuild the splits, or build a target defined on "
                        f"all of them) before running this variant."
                    )
                target_column = self._data_cfg.get(
                    "target_column", "cogn_global"
                )
                logger.warning(
                    "Variant override is NaN for %d holdout_test subject(s) absent from "
                    "the per-fold residual cache; falling back to %s for this dataset.",
                    len(nan_ids), target_column,
                )
        # Ante-mortem serum as FiLM conditioning. The fold is known HERE and nowhere below,
        # and the signature is standardised within each fold's own training donors, so this
        # is the only place the block can be selected without leaking across the split.
        extra_metadata = self._serum_film_block(subject_ids)

        if self.precomputed_dir is not None:
            return PrecomputedDataset(
                feature_dir=self.precomputed_dir,
                subject_ids=subject_ids,
                metadata=self.metadata,
                subject_column=self._data_cfg.get(
                    "subject_column", "ROSMAP_IndividualID"
                ),
                target_column=target_column,
                pathology_columns=list(
                    self._data_cfg.get("pathology_columns", [])
                ),
                preloaded_cache=self.preloaded_cache,
                meta_csv=meta_csv,
                age_mean=self._train_age_mean,
                age_std=self._train_age_std,
                extra_metadata=extra_metadata,
                visit_records=self._visit_records,
            )
        else:
            if self.adata is None:
                raise ValueError(
                    "adata is required when precomputed_dir is not provided"
                )
            return CognitiveResilienceDataset(
                self.adata,
                self.metadata,
                subject_ids,
                liana_results=self.liana_results,
                cell_type_column=self._data_cfg.get(
                    "cell_type_column", "supercluster_name"
                ),
                subject_column=self._data_cfg.get(
                    "subject_column", "ROSMAP_IndividualID"
                ),
                target_column=target_column,
                pathology_columns=list(
                    self._data_cfg.get("pathology_columns", [])
                ),
                max_cells_per_type=self._data_cfg.cell_sampling.get(
                    "max_cells_per_type", 1000
                ),
                min_cells_threshold=self._data_cfg.cell_sampling.get(
                    "min_cells_threshold", 50
                ),
                sampling_strategy=self._data_cfg.cell_sampling.get(
                    "sampling_strategy", "random"
                ),
                sampling_seed=self.config.experiment.get("seed", 42),
                region_column=self._data_cfg.get(
                    "region_column", "BrainRegion"
                ),
                max_missing_subject_fraction=self._data_cfg.get(
                    "max_missing_subject_fraction", 0.1
                ),
                meta_csv=meta_csv,
                age_mean=self._train_age_mean,
                age_std=self._train_age_std,
                extra_metadata=extra_metadata,
                visit_records=self._visit_records,
            )

    def _serum_film_block(self, subject_ids: list[str]) -> dict | None:
        """The fold's ante-mortem serum block for FiLM, or None when the config omits it.

        `cfg.data.serum_film.path` names the per-fold signature; `cfg.model.resdec_head
        .d_metadata` must then equal 8 plus the block width, and a mismatch raises in the
        module rather than being silently truncated.
        """
        cfg = self._data_cfg.get("serum_film")
        if cfg is None:
            return None
        import numpy as np

        from src.data.serum_film import load_multiassay_film_block, load_serum_film_block

        # Dispatch on the FILE's own schema rather than a second config key: the multi-assay
        # artifact carries a per-platform presence mask, the single-assay one carries has_serum.
        path = Path(cfg.path)
        with np.load(path, allow_pickle=True) as z:
            multi = "has_platform" in z.files
        loader = load_multiassay_film_block if multi else load_serum_film_block
        block, names = loader(path, int(self.fold_idx), list(subject_ids))
        # HOW MANY DONORS THE BLOCK ACTUALLY COVERS, counted over EVERY missingness bit rather
        # than the last one. The single-assay layout ends in one `serum_missing` bit, so reading
        # the last entry was right for it; the multi-assay layout ends in one bit PER PLATFORM,
        # so the same read counted only the donors carrying the LAST platform. On the five-platform
        # block that is monocyte, 136 donors, and it logged that as the arm's coverage where the
        # union is 346. The trailing bits are the ones the loaders name `*_missing`, and a donor is
        # covered when any one of them is zero.
        n_bits = sum(1 for n in names if n.endswith("_missing"))
        n_covered = sum(1 for v in block.values() if float(v[-n_bits:].min()) == 0.0)
        logger.info(
            "Serum FiLM block injected: fold=%d %d fields %s, %d/%d subjects carry at least one "
            "of its %d platform(s)",
            self.fold_idx, len(names), names, n_covered, len(block), n_bits,
        )
        # THE CONTENT CONTROL. `content_shuffle` permutes WHICH donor carries WHICH blood row while
        # holding every donor's coverage pattern fixed, so token count, mask structure, parameter
        # count and optimiser path are identical to the arm's and only the pairing between a donor
        # and their own blood is destroyed. It is the control no encoder-seam entry on record
        # carries, and without it a gain at this seam cannot be told from the width of the block.
        #
        # The permutation is drawn from the RUN's seed and the fold, so it is reproducible, and its
        # own sha256 is handed to the training entry point to be recorded beside the fold's metrics.
        if bool(cfg.get("content_shuffle", False)):
            from src.data.serum_film import content_shuffle_block, load_blood_token_layout

            layout = load_blood_token_layout(path)
            seed = int(self.config.experiment.get("seed", 42)) * 1000 + int(self.fold_idx)
            block, digest = content_shuffle_block(block, layout, seed=seed)
            # One dataset is built per split, and the splits are disjoint, so a donor is permuted
            # only against donors on their own side of the fold and no blood crosses the split.
            self.content_shuffle_digests.append(f"n={len(block)}:{digest}")
            logger.info(
                "Ante-mortem CONTENT SHUFFLE applied: fold=%d seed=%d over %d subjects, coverage "
                "pattern held fixed, permutation sha256 %s",
                self.fold_idx, seed, len(block), digest,
            )
        return block

    def _resolve_meta_csv(self) -> Path | None:
        """Return the path to metadata.csv, or None if not configured.

        Reads ``data.metadata_path`` from the config. The value may point at
        a directory (the legacy convention from configs/default.yaml, in
        which case ``metadata.csv`` is appended) or directly at a CSV file.
        Returns None if the resolved path does not exist — the dataset then
        skips FiLM metadata wiring and the lightning module's None→zeros
        fallback kicks in. Emits a ``logger.warning`` when ``metadata_path``
        was configured but resolves to a nonexistent file so misconfiguration
        (e.g. a typo) doesn't silently degrade FiLM to a no-op.
        """
        meta_path_str = self._data_cfg.get("metadata_path", None)
        if meta_path_str is None:
            return None
        meta_path = Path(meta_path_str)
        meta_csv = meta_path / "metadata.csv" if meta_path.is_dir() else meta_path
        if not meta_csv.exists():
            logger.warning(
                "metadata_path=%r resolves to %s which does not exist — "
                "FiLM will run with zero metadata (no-op). Check data.metadata_path.",
                meta_path_str, meta_csv,
            )
            return None
        return meta_csv

    def _compute_train_age_stats(self, train_subjects: list[str]) -> None:
        """Compute train-only age_mean / age_std for FiLM z-scoring.

        Reads ``age_death`` from ``self.metadata`` restricted to the fold's
        train subject IDs. Val/test datasets reuse these stats (set via
        ``self._train_age_mean`` / ``self._train_age_std``) to prevent val
        leakage through per-fold z-score statistics. When ``age_death`` is
        absent or no train subject has a non-NaN age, the stats are left as
        None. Passing None downstream makes ``load_metadata_vector`` warn and
        use the cohort-wide ROSMAP fallback stats for any subject that does
        carry an age.
        """
        if "age_death" not in self.metadata.columns:
            return
        subject_column = self._data_cfg.get(
            "subject_column", "ROSMAP_IndividualID"
        )
        if subject_column in self.metadata.columns:
            mask = self.metadata[subject_column].isin(train_subjects)
            train_ages = self.metadata.loc[mask, "age_death"].dropna()
        else:
            train_ages = self.metadata.loc[
                self.metadata.index.isin(train_subjects), "age_death"
            ].dropna()
        if len(train_ages) == 0:
            return
        self._train_age_mean = float(train_ages.mean())
        # ddof=0 (population std) matches compute_age_stats_from_training
        # (np.std) so per-fold FiLM z-scoring is consistent across the two
        # code paths. Using ddof=1 would subtly shift FiLM inputs.
        self._train_age_std = float(train_ages.std(ddof=0))

    def train_dataloader(self) -> torch.utils.data.DataLoader | ThreadedPrefetcher:
        """Create training DataLoader, optionally wrapped with ThreadedPrefetcher.

        On CUDA, wraps the DataLoader with ThreadedPrefetcher to overlap batch
        collation (torch.cat of ~1.4 GB cell_data) with GPU forward/backward.
        This reduces data loading time from 628ms to 103ms (2-GPU DDP) and
        158ms to ~0ms (1-GPU).

        When wrapping with ThreadedPrefetcher, DistributedSampler is added
        manually because Lightning only auto-adds sampler to DataLoader
        instances (ThreadedPrefetcher is not a DataLoader).  Val/test loaders
        return plain DataLoaders and get Lightning's automatic sampler.

        ThreadedPrefetcher also moves batches to the target CUDA device.
        Lightning's transfer_batch_to_device sees tensors already on device
        and becomes a no-op (torch .to() on same-device tensor returns self).
        """
        nw = self._effective_num_workers

        # Under DDP on CUDA, add DistributedSampler ourselves (see docstring)
        sampler = None
        if self._is_ddp:
            from torch.utils.data.distributed import DistributedSampler

            sampler = DistributedSampler(
                self._train_ds,
                num_replicas=self.trainer.world_size,
                rank=self.trainer.global_rank,
                shuffle=True,
                seed=self.config.experiment.get("seed", 42),
            )

        # When ThreadedPrefetcher will wrap the DataLoader, disable pin_memory
        # since the prefetcher does its own .to(device) — double-pinning wastes
        # a synchronous memcpy.
        use_prefetcher = torch.cuda.is_available() and self.trainer is not None
        pin = False if use_prefetcher else self._dl_cfg.get("pin_memory", True)

        # drop_last is normally True (avoid partial final batches) but when the
        # train cohort fits inside a single batch (full-cohort NPT mode used
        # by the ResDec-MHE head), dropping that single partial batch would
        # empty the loader. Auto-disable drop_last in that regime.
        drop_last = len(self._train_ds) > self.batch_size

        dl = create_dataloader(
            self._train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=drop_last,
            num_workers=nw,
            pin_memory=pin,
            multiregion=True,
            use_hgt_format=True,
            prefetch_factor=self._dl_cfg.get("prefetch_factor", 2) if nw > 0 else None,
            worker_init_fn=self._make_worker_init_fn() if nw > 0 else None,
            sampler=sampler,
            seed=self.config.experiment.get("seed", 42),
        )

        if use_prefetcher:
            device = torch.device(f"cuda:{self.trainer.local_rank}")
            pf = ThreadedPrefetcher(dl, device, prefetch_count=2)
            self._prefetchers.append(pf)
            return pf

        return dl

    def val_dataloader(
        self, *, pin_memory: bool | None = None,
    ) -> torch.utils.data.DataLoader | ThreadedPrefetcher | None:
        """Create validation DataLoader with deterministic cell sampling.

        DDP note: DistributedSampler pads dataset to make it evenly divisible
        across ranks. _gather_and_compute_metrics truncates to real dataset
        size for correct correlation metrics. Lightning handles
        DistributedSampler automatically (use_distributed_sampler=True).

        On CUDA, wraps with ThreadedPrefetcher (same as train_dataloader)
        to overlap collation with GPU compute.

        ``pin_memory`` overrides the configured setting for THIS loader only, and
        ``None`` (the default, and what Lightning's hook call passes) takes the
        configured value. It exists for callers that drain the whole split into
        memory at once, where page-locking every batch simultaneously charges the
        process's locked-memory limit for all of them and buys nothing, since each
        batch is consumed once and its copy to the device overlaps with nothing. It
        is a host-allocation attribute: the batches, their order and the bytes that
        reach the device are the same either way. The prefetcher path does its own
        device move and pins nothing regardless.

        Returns None in final_mode (no validation set exists).
        """
        if self._val_ds is None:
            return None
        nw = self._effective_num_workers
        use_prefetcher = torch.cuda.is_available() and self.trainer is not None
        requested_pin = (
            self._dl_cfg.get("pin_memory", True) if pin_memory is None else pin_memory
        )
        pin = False if use_prefetcher else requested_pin
        dl = create_dataloader(
            self._val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=nw,
            pin_memory=pin,
            multiregion=True,
            use_hgt_format=True,
            prefetch_factor=self._dl_cfg.get("prefetch_factor", 2) if nw > 0 else None,
            worker_init_fn=self._make_deterministic_worker_init_fn() if nw > 0 else None,
            seed=self.config.experiment.get("seed", 42),
        )
        if use_prefetcher:
            device = torch.device(f"cuda:{self.trainer.local_rank}")
            pf = ThreadedPrefetcher(dl, device, prefetch_count=2)
            self._prefetchers.append(pf)
            return pf
        return dl

    def test_dataloader(self) -> torch.utils.data.DataLoader | ThreadedPrefetcher:
        """Create test DataLoader with deterministic cell sampling.

        On CUDA, wraps with ThreadedPrefetcher (same as train/val) to overlap
        collation with GPU compute.
        """
        nw = self._effective_num_workers
        use_prefetcher = torch.cuda.is_available() and self.trainer is not None
        pin = False if use_prefetcher else self._dl_cfg.get("pin_memory", True)
        dl = create_dataloader(
            self._test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=nw,
            pin_memory=pin,
            multiregion=True,
            use_hgt_format=True,
            prefetch_factor=self._dl_cfg.get("prefetch_factor", 2) if nw > 0 else None,
            worker_init_fn=self._make_deterministic_worker_init_fn() if nw > 0 else None,
            seed=self.config.experiment.get("seed", 42),
        )
        if use_prefetcher:
            device = torch.device(f"cuda:{self.trainer.local_rank}")
            pf = ThreadedPrefetcher(dl, device, prefetch_count=2)
            self._prefetchers.append(pf)
            return pf
        return dl

    def shutdown_prefetchers(self) -> None:
        """Shut down all ThreadedPrefetcher instances created by this DataModule.

        Call before deleting the DataModule to ensure daemon producer threads
        release their GPU tensor references. Replaces the fragile
        gc.get_objects() scan pattern.
        """
        for pf in self._prefetchers:
            pf.shutdown()
        self._prefetchers.clear()

    @staticmethod
    def _seed_worker(worker_seed: int) -> None:
        """Seed numpy / random / torch and the per-dataset CellSampler RNG.

        Shared between the rank-aware (train) and deterministic (val/test)
        worker init factories below, replacing two near-duplicate closures.
        """
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

        worker_info = torch.utils.data.get_worker_info()
        dataset = worker_info.dataset
        # PrecomputedDataset has no sampler — hasattr is a no-op for it.
        if hasattr(dataset, "sampler") and hasattr(dataset.sampler, "rng"):
            dataset.sampler.rng = np.random.default_rng(worker_seed)

    def _make_worker_init_fn(self):
        """Create a rank-aware worker init function for DDP reproducibility.

        Standard _worker_init_fn uses (global_seed + worker_id). Under DDP,
        multiple ranks share the same worker_ids (0..num_workers-1), so
        without rank offset, all ranks produce identical worker samples.

        This factory incorporates global_rank so each rank's workers get
        unique seeds: global_seed + global_rank * max_workers + worker_id.

        With persistent_workers=True, this init runs once at DataLoader creation.
        CellSampler RNGs advance naturally across epochs, providing different cell
        samples each epoch (data augmentation). The sampling sequence is reproducible
        only when num_workers, batch_size, and DDP world_size are held constant.
        """
        global_rank = self.trainer.global_rank if self.trainer is not None else 0
        # ``max_workers >= 1`` so the per-rank stride never collapses to 0
        # when num_workers=0; without this clamp, all ranks would land on
        # the same worker_seed for worker_id=0.
        max_workers = max(self._dl_cfg.get("num_workers", 4), 1)
        global_seed = self.config.experiment.get("seed", 42)

        def _rank_aware_worker_init_fn(worker_id: int) -> None:
            worker_seed = (
                global_seed + global_rank * max_workers + worker_id
            ) % (2**32)
            CognitiveResilienceDataModule._seed_worker(worker_seed)

        return _rank_aware_worker_init_fn

    def _make_deterministic_worker_init_fn(self):
        """Create a deterministic worker init function for val/test DataLoaders.

        Uses experiment seed (not hardcoded 42) for consistency with the rest
        of the reproducibility pipeline. Val/test workers get the same seed
        every epoch so evaluation is reproducible within and across runs.

        DDP note: Does not incorporate global_rank. Under DDP, all ranks'
        val/test workers use the same seed. This is correct because
        DistributedSampler gives each rank different subjects, and with
        PrecomputedDataset (recommended) cell sampling does not apply.
        """
        global_seed = self.config.experiment.get("seed", 42)

        def _det_worker_init_fn(worker_id: int) -> None:
            seed = global_seed + worker_id
            CognitiveResilienceDataModule._seed_worker(seed)

        return _det_worker_init_fn


