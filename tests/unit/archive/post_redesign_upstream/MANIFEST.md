# Post-Redesign Upstream Test Archive

Archived 2026-04-28. Tests for upstream / pre-redesign components that will not
be touched again now that the ResDec-MHE paper pipeline is locked. User
explicitly authorized aggressive archive + no mock data going forward.

Each entry cites a code-level justification: an import target or a class/script
under test that is no longer part of the canonical pipeline (canonical = the
ResDec-MHE Lightning module + ResDecMHEHead + scripts/resdec_mhe/...).

## Archived files

### tests/unit/data/ (all except `test_datamodule.py`)

- `test_cell_sampling.py` — cell-level sampling helpers; not used by canonical pseudobulk pipeline
- `test_collate.py` — pre-redesign collate fn (n-cells / n-regions stitching), pseudobulk path bypasses
- `test_datasets.py` — older Dataset implementations, superseded by canonical DataModule
- `test_enriched_features.py` — `src.data.enriched_features` (pre-redesign per-cell feature enrichment)
- `test_feature_loaders.py` — `src.data.feature_loaders` (HGT-era helpers)
- `test_flat_cells.py` — flat-cell concatenation pipeline (pre-pseudobulk)
- `test_io.py` — `src.utils.io.unpack_hgt_for_ccc` and HDF5 attention I/O (HGT/CCC era)
- `test_liana_processing.py` — LIANA preprocessing (CCC HGT branch, deprecated)
- `test_lr_annotation.py` — ligand-receptor annotation (CCC era)
- `test_metadata_wiring.py` — pre-redesign metadata-vector wiring
- `test_prefetcher.py` — `src.data.prefetch.ThreadedPrefetcher` (HGT era)
- `test_preprocessing.py` — older AnnData preprocessing helpers
- `test_splits.py` — splits utility tests; covered transitively by datamodule
- `test_tabpfn_input.py` — tabpfn_input flatten helpers; canonical reads precomputed caches via DataModule

### tests/unit/visualization/ (all except `test_composite.py`, `test_config.py`, `test_theme.py`)

- `test_activation_plots.py` — paper figures locked, smoke tests no longer maintained
- `test_attention_plots.py` — paper-locked attention figures
- `test_attribution_plots.py` — paper-locked Captum/DE concordance figure
- `test_counterfactual_plots.py` — paper-locked counterfactual figure
- `test_distributional_plots.py` — paper-locked Wasserstein/distributional figures
- `test_embedding_plots.py` — paper-locked embedding/UMAP figures
- `test_importance_plots.py` — paper-locked importance bars (also flagged as flaky by user)
- `test_learning_curve_plots.py` — paper-locked learning-curve figure
- `test_prediction_plots.py` — paper-locked predicted-vs-true scatter
- `test_training_curves.py` — paper-locked training-curve figure
- `test_weight_space_plots.py` — paper-locked weight-space PCA figure

### tests/unit/utils/

- `test_device.py` — `src.utils.device.move_batch_to_device` (small utility, stable, no future changes expected)
- `test_shm.py` — `src.utils.shm` shared-memory cleanup (system utility, stable)

### tests/unit/inference/

- `test_predict_script.py` — `scripts/inference/run_inference.py` import-style and split-mapping smoke. Canonical interpretability uses `ResDecLightningModule.load_from_checkpoint` directly (see `scripts/resdec_mhe/interpretability/captum_composite_attribution.py`); `Predictor.from_checkpoint` is deprecated for canonical pipeline.

### tests/unit/scripts/

- `test_run_permutation_test.py` — `scripts/run_permutation_test.py` shuffle helper. Permutation test was a one-time experiment (N=10, completed 2026-04-24); no future re-runs planned.

### tests/unit/training/

- `test_callbacks.py` — bulk of file tests `TemperatureAnnealing`, `GradientNormLogger`, `KLAnnealing-related`, `ResilienceModelCheckpoint`, Pyro restore/resync — all used by deprecated `scripts/training/train.py`. Canonical `scripts/resdec_mhe/training/train.py` only imports `MinEpochEarlyStopping`. User explicitly authorized archive.
- `test_generate_plots_script.py` — old `scripts/analysis/generate_plots.py` orchestrator
- `test_gradient_modulation.py` — `OGMGEModulator` / `GradientModulationCallback` from `src.training.gradient_modulation`. Verified zero matches in `src/training/resdec_lightning_module.py` and `scripts/resdec_mhe/training/train.py` — gradient modulation is not in canonical pipeline.
- `test_losses.py` — `BetaNLLLoss` heteroscedastic loss. Canonical `resdec_lightning_module.py` imports only `mse_loss` (line 48); `BetaNLLLoss` is used only by deprecated `src/training/lightning_module.py` (line 44).
- `test_metrics.py` — `ResilienceMetrics`. Used by deprecated `src/training/lightning_module.py` (line 45) and `scripts/analysis/run_analysis.py` (line 697). Canonical `resdec_lightning_module.py` does NOT import metrics module.
- `test_run_analysis_script.py` — old `scripts/analysis/run_analysis.py` orchestrator (HGT/CCC era plot pipeline)

### tests/unit/models/ (2026-04-28 batch)

- `test_cell_type_selector.py` — `CellTypeSelector` (`src/models/components/cell_type_selector.py`): pre-redesign sigmoid cell-type-weighting module, exported but not instantiated by the canonical encoder `src/models/full_model.py` (datasets.py mentions it only in docstrings)

---

## 2026-06-09 batch — frozen ResDec-MHE architecture + paper-figure smoke + off-path

User-authorized extension: archive frozen-architecture unit internals + paper-locked figure
smoke tests + off-canonical-path tests now that the ResDec-MHE pipeline is locked. The locked
encoder (`CognitiveResilienceModel`) and head (`ResDecMHEHead`) composite forward contract stays
guarded end-to-end by the KEPT tests `tests/unit/models/test_full_model_cf_split.py`,
`tests/unit/models/resdec_head/test_encoder_integration.py`,
`tests/unit/models/resdec_head/test_resdec_mhe_head_smoke.py`, and all of `tests/integration/`.
Active visualization primitives `test_composite.py`, `test_config.py`, `test_theme.py`,
`test_prediction_plots.py` kept in `tests/unit/visualization/`.

### Frozen encoder internals (locked `src/models/full_model.py::CognitiveResilienceModel` sublayers)

- `test_cell_transformer.py` — `CellTransformer` per-cell-type encoder; architecture locked
- `test_cross_attention_fusion.py` — `CrossAttentionFusion` / `NormalizedConcatFusionLayer`; locked
- `test_fusion_layer.py` — fusion-layer shape contracts; locked
- `test_gene_attention_gate.py` — gene-attention gate; locked
- `test_hgt_conv_tensor.py` — HGT convolution tensor op; locked
- `test_hgt_encoder_tensor.py` — HGT encoder; locked
- `test_pathology_attention.py` — `PathologyStratifiedAttention`; locked
- `test_pathology_encoder.py` — pathology encoder; locked
- `test_region_handler.py` — `RegionHandler` unit (integration-covered by `tests/integration/test_region_handler_integration.py`)
- `test_region_handler_learning.py` — RegionHandler gradient-flow + full-model integration; architecture locked

### Frozen head internals (locked `src/models/resdec_head/` sublayers)

- `test_cross_stage_attention.py` — `CrossStageAttention` fires only at n_stages≥2 (non-canonical; `DEFAULT_N_STAGES=1` does not instantiate it); archived with the multi-stage machinery
- `test_film_metadata.py` — `FiLMMetadata` (canonical FiLM receives zero metadata); locked
- `test_hyper_connections.py` — `HyperConnection`; locked
- `test_multi_stage.py` — n_stages∈{2,3} composition machinery (canonical is n_stages=1)
- `test_npt_stage.py` — `NPTStage`; locked
- `test_tabm_wrapper.py` — `TabMWrapper`; locked

### Paper-locked figure smoke tests

- `test_architecture_figures.py` — `make_lab_meeting_architecture_figures.py` smoke; deck delivered
- `test_capstone_composite.py` — interpretability-capstone composite figure smoke; paper-locked
- `test_lab_meeting_figures.py` — lab-meeting figure orchestrator smoke; deck delivered
- `test_remaining_lab_meeting_figures.py` — remaining lab-meeting figures smoke; deck delivered
- `test_supp_figures.py` — supplementary figure (SAE top-features heatmap + CCC supp) smoke; paper-locked

### Off-canonical-path

- `test_regional_analysis.py` — `RegionalAnalyzer` / `RegionalAnalysisResult` used only by legacy `scripts/analysis/run_analysis.py`; zero references in `scripts/resdec_mhe/*` or the canonical encoder
- `test_losses.py` (was `tests/unit/training/test_losses.py`, 5 tests) — DELETED, not moved: tested off-path `BetaNLLLoss` (used only by deprecated `src/training/lightning_module.py`), and the comprehensive pre-redesign `test_losses.py` already in this archive (see `### tests/unit/training/` entry above) is a superset of its coverage
