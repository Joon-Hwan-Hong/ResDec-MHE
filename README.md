# ResDec-MHE

**Res**idual **Dec**omposition + **M**ulti-**H**ead **E**nsemble.

Hybrid graph-tabular model for predicting cognitive resilience from single-nucleus RNA-seq, with a multi-method interpretability suite.

## Overview

- **Task.** Continuous regression of `cogn_global` from per-subject snRNA-seq features, ROSMAP cohort, N=516.
- **Architecture.** Heterogeneous graph transformer + set transformer + fusion encoder, with a multi-head residual head over a frozen TabPFN-2.6 prediction. Composite output: `ŷ = ŷ_TabPFN + f_residual`.
- **Headline.** Oracle-epoch ceiling R² = 0.4550 ± 0.0996 (per-fold std, ddof=1); **nested deployable R² = +0.4266** (pooled out-of-fold, both seeds). Quote both, each labelled: 0.4550 selects the epoch on the fold it scores, 0.4266 selects on an inner split (D607/EXP-217). Pooled R² = 0.4601. (Efficacy headline on tabpfn v8, adopted 2026-06-26, MINIMAL scope; deep-model-derived analyses below remain on the 7.1.1 base.)
- **Permutation null.** N=50 full-pipeline label-shuffle re-trains. z = 9.30, one-sided p = 0.0196 (= 1/51).

Manuscript in preparation.

## Results

![Figure 1 — predicted vs actual cognition (left) and 50-permutation null collapse (right)](figures/fig2_result.png)

Left: 5-fold cross-validation predictions vs actual `cogn_global`, all 516 subjects pooled. Color = per-subject residual. Right: 50 label-shuffled permutation-null R² values (small dots, KDE underlay) vs canonical R² = 0.4436 (large dot). Null mean = -0.32, std = 0.082. **The figure is rendered on the 7.1.1 base, so its 0.4436 is not the v8 headline above; the permutation-null conclusion is unaffected (0 of 50 null draws reach canonical either way).**

### Baselines

One row per method family. R² is mean ± std across the same 5 folds. Full 22-baseline + 13-ablation table at [`tables/baseline_table.md`](tables/baseline_table.md) (also [`tables/baseline_table.csv`](tables/baseline_table.csv) for programmatic use).

| Model                         | R² (5-fold)        |
| ----------------------------- | ------------------ |
| **ResDec-MHE (this repo)**    | **0.4550 ± 0.10**  |
| TabPFN-2.6 standalone         | 0.4189 ± 0.10      |
| XGBoost (best classical)      | 0.3584 ± 0.05      |
| RandomForest                  | 0.3136 ± 0.07      |
| Ridge                         | 0.2697 ± 0.08      |
| Clinical-only linear regression | 0.2100 ± 0.08    |
| MixMIL (Engelmann '24)        | 0.1572 ± 0.08      |
| GPIO                          | 0.1529 ± 0.07      |
| Perceiver-IO                  | 0.1246 ± 0.05      |
| scPhase (Wu et al. '26)          | -0.0742 ± 0.05     |

### Statistical tests

- **vs TabPFN-2.6: report a TIE, not a margin (D607/EXP-217).** Under nested epoch selection the difference is **+0.0026, p 0.80**. The older "combined z = 4.02, p = 2.93 × 10⁻⁵" is on the RETIRED 7.1.1 base (that artifact's `tabpfn_mean_r2` is 0.3994, not the v8 0.4189) AND on oracle-epoch selection, which inflates every arm by ~+0.0461. Quote the R² and the external transfer, never a margin over TabPFN.
- **vs 22 baselines**: all 22 clear when seeds are combined, Stouffer one-sided p **1.56 × 10⁻⁵ to 1.60 × 10⁻³**. Per seed, **101 of 110** comparisons reach p ≤ 0.0625 and **nine sit at 0.09375**, all from the two XGBoost variants at 4 folds won of 5 (EXP-303). Do NOT write "all 22 at p ≤ 0.0625 per seed". With n=5 folds the per-seed p is floored at 0.03125. 22/22 pass BH-FDR at α = 0.05 (worst q = 0.014). Source: [`baseline_fdr_correction.json`](outputs/canonical/interpretability/baseline_fdr_correction.json).
- **vs clinical-only baseline** (age, sex, education, Braak stage, APOE-ε4 dosage): ΔR² = +0.234 per-fold, 5/5 fold wins, paired Wilcoxon p = 0.03125. Source: [`clinical_baseline_summary.json`](outputs/canonical/clinical_baseline/clinical_baseline_summary.json).
- **Cross-seed stability**: 5 seeds yield mean R² = 0.4347 ± 0.0075, vs within-seed cross-fold std ≈ 0.10 — train/val split drives variance, not seed.

> **Caveat on validation.** All numbers above are 5-fold cross-validation on N=516 ROSMAP subjects with no held-out 20% test set. **External replication EXISTS and has since 2026-07-13 (EXP-074):** the ROSMAP-trained predictor rank-transfers to SEA-AD DFC, n=77, Spearman **0.441** base / **0.460** full, permutation p **0.0005**, with a clean negative control (label-shuffled fit gives 0.019, CI spanning zero). **Report RANK, not R²** — zero-shot R² is negative in both brackets because the assay scale does not transfer.

## Architecture

```
Per-subject input:
  ~70k cells × 31 cell types × 4785 highly variable genes
  Across 6 brain regions; per-CT cell counts span 4 orders of magnitude
  Cell-cell communication graph (CellChatDB-derived) per subject

         pseudobulk per (CT, gene)        cell-cell graph
                  │                              │
                  ▼                              ▼
         ┌──────────────────────────────────────────────┐
         │                Encoder                        │
         │  ├─ HGT graph transformer                     │
         │  ├─ Set transformer (cells per type)          │
         │  └─ Fusion → 64-d subject embedding z         │
         └──────────────────────────────────────────────┘
                              │
                              ▼
         ┌──────────────────────┐    ┌──────────────────────┐
         │  ResDec head         │    │ TabPFN-2.6 (frozen)  │
         │  8 parallel heads    │    │ per-CT gene-mean     │
         │  → f_residual        │    │ pseudobulk → ŷ_TabPFN│
         └──────────────────────┘    └──────────────────────┘
                     │                          │
                     └──────────┬───────────────┘
                                ▼
                       ŷ = ŷ_TabPFN + f_residual
```

Components:
- **TabPFN-2.6** (Hollmann et al. 2025): pretrained tabular foundation model, frozen, used as a baseline prediction. Inputs: per-cell-type gene-mean pseudobulk.
- **HGT** (Heterogeneous Graph Transformer): graph attention over the per-subject cell-cell communication graph (CellChatDB ligand-receptor pairs).
- **Set transformer** (Lee et al. 2019, ISAB variant): permutation-invariant pooling over cells within each cell type.
- **Fusion**: concatenate HGT and set-transformer outputs, project to a 64-dim subject embedding `z`.
- **ResDec head**: 8 parallel prediction heads (TabM-style multi-head expansion, k_tabm = 8) over `z`, with a vanilla 4-head multi-head attention block. Output is averaged into `f_residual`.

Ablations (computed on the tabpfn 7.1.1 base; the efficacy headline above is on tabpfn v8):

| Variant                                  | R² (5-fold)       |
| ---------------------------------------- | ----------------- |
| Canonical (this repo)                    | 0.4436 ± 0.10     |
| No TabPFN base (deep encoder only)       | 0.2659 ± 0.04     |
| FiLM with real subject metadata          | 0.4333 ± 0.08     |
| Diff-attention head (Ye et al. 2025)     | 0.4373 ± 0.09     |
| n_stages = 2                             | 0.4305 ± 0.09     |
| n_stages = 3                             | 0.4310 ± 0.09     |

The canonical configuration uses a FiLM layer with a zero metadata vector (effectively a no-op).

Lightning module: [`src/training/resdec_lightning_module.py`](src/training/resdec_lightning_module.py). Training driver: [`scripts/resdec_mhe/training/train.py`](scripts/resdec_mhe/training/train.py). Config: [`configs/resdec_mhe/canonical.yaml`](configs/resdec_mhe/canonical.yaml).

## Task framing

![Figure 2 — cognition vs global pathology, 516 ROSMAP subjects](figures/fig1_problem.png)

Each dot is one subject. Dashed line: OLS fit `cogn_global ~ gpath`. Color: per-subject residual (green = high cognition given pathology; magenta = low). Spearman ρ = -0.461 across 516 subjects.

- Training target is `cogn_global` (continuous z-scored cognition composite). The model is **not** trained on a pathology-residualized target.
- "Cognitive resilience" is interpreted post-hoc: subjects above the regression line have cognition higher than their pathology alone would predict.
- Cohort: ROSMAP, longitudinal study of brain aging at the Rush Alzheimer's Disease Center, gated via Synapse.

## Interpretability

Eleven methods grouped into three families. Outputs at [`outputs/canonical/interpretability/`](outputs/canonical/interpretability/).

| Family                                      | Methods                                                      |
| ------------------------------------------- | ------------------------------------------------------------ |
| Gradient-attribution (Captum)               | Integrated Gradients, GradientSHAP, SmoothGrad               |
| Attention-based                             | AttnLRP, GMAR, GAF AF / AGF / GF                             |
| Distributional / information / perturbation | Wasserstein-1, Conditional MI, LOCO zero-out                 |

<details>
<summary>Per-method one-line tooltips</summary>

| Method | Family | What it computes |
|---|---|---|
| Integrated Gradients (IG) | gradient | path integral of `∂output/∂input` from a baseline to the input |
| GradientSHAP | gradient | Shapley-value gradient attribution averaged over baselines |
| SmoothGrad | gradient | Gaussian-noise-averaged input gradient |
| AttnLRP | attention | layer-wise relevance propagation through attention layers |
| GMAR | attention | generic multi-head attention rollout |
| GAF AF / AGF / GF | attention | three variants of generic attention flow (Chefer et al. 2021) |
| Wasserstein-1 | distributional | per-(CT, gene) earth-mover distance, resilient n=129 vs vulnerable n=129 |
| Conditional MI | information | per-CT mutual information between pseudobulk and target, on raw N=516 |
| LOCO zero-out | perturbation | each CT's pseudobulk replaced with zero; measure ΔR² (5-fold inference) |

</details>

### Cross-method results — 12 panels, one per method

![Figure 3 — 12-panel methods grid: 3 sunbursts (gradient-attribution) + 5 radial violins (attention) + ridge plot (Wasserstein) + slope chart (CMI) + tornado (LOCO) + size-encoded heatmap (consensus)](figures/fig3_methods_grid.png)

Each panel is a method's native visualization, not a unified bar chart:

- **Sunbursts** (Captum IG, GradientSHAP, SmoothGrad): inner ring = top cell types, outer ring = top genes per CT, area ∝ `mean_abs_attribution`. Splatter sector is largest in all three; Fibroblast second.
- **Radial violins / rainclouds** (AttnLRP, GMAR, GAF AF/AGF/GF): each spoke is a CT, the violin shows the per-subject (n=516) distribution of that method's attribution magnitude. AttnLRP top-1 = Splatter; GMAR/GAF AF top-1 = Fibroblast; GAF GF top-1 = Microglia. The five attention methods diverge below their top-2.
- **Ridge plot** (Wasserstein-1): top-5 (CT, gene) pairs by W₁ distance, each as a horizontal pair of overlaid resilient (n=129) vs vulnerable (n=129) pseudobulk distributions. Top-1 (CT, gene) is **Fibroblast × ST5** (W₁=0.322), not Splatter; Splatter × CTNNA2 is rank 2 (0.310).
- **Slope chart** (CMI): per-CT, unconditional MI → conditional MI given pathology (paired). Top-1 by conditional MI = MGE interneuron (0.230); Splatter is rank 5 (0.225). Negative deltas (pathology-conditioning increases MI) suggest pathology-orthogonal information.
- **Tornado / diverging bars** (LOCO ΔR² zero-out): both load-bearing (negative ΔR²) and adversarial (positive ΔR²) directions visible. Top load-bearing: Splatter (-0.0214); top adversarial: Cerebellar inhibitory (+0.0043).
- **Size-encoded consensus heatmap** (panel 12): each of the 31 CTs as a dot; color = top-5 frequency across the 10 ranking methods (all 11 are drawn, but conditional MI casts no vote — its per-cell-type ordering is not identifiable at this cohort size), size = (1 − zero_frac) coverage status (sparse-coverage CTs visibly smaller).

Splatter is a [Siletti et al. 2023](https://www.science.org/doi/10.1126/science.add7046) reference cell type identified in our cohort by SST+CHODL+NPY+NOS1 markers. The two CTs reaching top-5 most often are Splatter (8/10) and Fibroblast (8/10), and they co-occur in 7 of the 10; **no cell type is top-5 in all ten methods**. Below those, agreement decays quickly: Miscellaneous 7/10, LAMP5-LHX6 and Chandelier 5/10, then a five-way tie at 3/10 (Astrocyte, Committed oligodendrocyte precursor, Deep-layer corticothalamic and 6b, Microglia, Vascular). **The ranking should therefore not be read past the fourth position.** Only 10 of the 31 CTs receive any top-5 vote at all. Sparse-coverage CTs (high zero_frac) are drawn smaller because a gradient taken at a near-empty slot is a known artifact source, so size should be read alongside colour rather than after it.

<details>
<summary>Alternative consensus visualizations</summary>

**Brain-anatomy spatial map** — CTs laid out by their approximate anatomical / lineage origin, color = top-5 frequency, size = coverage:

![Brain-anatomy spatial consensus map](figures/fig3alt_brain_anatomy.png)

**Voronoi treemap** — true power-diagram (Aurenhammer 1987 algorithm; 116 iterations to <5% area error). Each CT is an organic region with area ∝ top-5 frequency, color = the same metric; sparse CTs are hatched:

![Voronoi treemap consensus (custom power-diagram)](figures/fig3alt_voronoi.png)

</details>

![Figure 4 — UpSet plots: top-5 cell types across the 10 ranking methods (top) and top-50 (cell type, gene) pairs across 6 gene-rankable methods (bottom)](figures/fig4_upset.png)

Top: set-overlap of method top-5 cell-type rankings across the 10 ranking methods. No cell type is top-5 in all ten; Splatter and Fibroblast lead at 8 of 10 each and co-occur in 7 of them.

Bottom: set-overlap of top-50 (CT, gene) pair rankings, restricted to 6 gene-rankable methods (Captum IG, GradientSHAP, SmoothGrad, DE Wilcoxon, DE DESeq2, Wasserstein-1). Within-attribution-family overlaps reach 48/50; cross-family agreement drops to 0–8. 0 pairs in 6/6; 31 of 2332 union genes (collapsing the CT axis) appear in 6/6. Median pairwise Jaccard on (CT, gene) pairs = 0.0; on genes only = 0.16.

Source: [`outputs/canonical/interpretability/cross_method_gene_jaccard.json`](outputs/canonical/interpretability/cross_method_gene_jaccard.json).

### SAE causal patching

![Figure 5 — SAE polar feature wheel (left) and per-feature patch ΔR² raincloud (right)](figures/fig5_sae_main.png)

**Left panel:** 323 SAE features that pass the relaxed-interpretability filter (`non-dead AND mw_p_cognition < 0.05 AND fraction_active ∈ [10⁻⁴, 0.5] AND ct_dominance ≤ 0.7`), arranged on a circle. Each spoke is one feature; spoke length ∝ `ct_dominance`, color ∝ the feature's top cell type (`top_cell_types[0]`). Of these 323, exactly **one** has Splatter as its top cell type — feature 572 (highlighted with a red star). For comparison: 28 features have Microglia as top-CT, 23 OPC, 22 Deep-layer IT; Splatter is the lowest count of any of the 31 CTs.

**Right panel:** raincloud (KDE + strip + box) of patch ΔR² across the 5 cross-validation folds for 11 features: feature 572 (Splatter top-CT) on top, plus 10 randomly sampled control features below. Saturate-mode patch (clamp activation to its 99th-percentile cohort value) on feature 572: ΔR² = +0.000213 ± 0.000666 (5 folds). Random-feature null (10 × 5 = 50 saturate-mode patches): ΔR² = -0.0000728 ± 0.001190. The two distributions overlap.

Source: [`outputs/canonical/sae/feature_xref_consensus.json`](outputs/canonical/sae/feature_xref_consensus.json), [`outputs/canonical/interpretability/sae_causal_patching.json`](outputs/canonical/interpretability/sae_causal_patching.json), [`outputs/canonical/sae/batch_topk/fused/exp32_k64_seed0/feature_report.json`](outputs/canonical/sae/batch_topk/fused/exp32_k64_seed0/feature_report.json).

<details>
<summary>Alternative SAE visualizations</summary>

**Decoder-weight heatmap** — 11 patched features × 31 CTs, color = decoder weight (PiYG diverging, centered at 0). Loaded from the SAE state_dict (`W_dec` shape `[64, 2048]`); per-CT projection computed as `μ_c @ W_dec[:, j]` where `μ_c` is the per-CT mean encoder activation. Feature 572 (top row) shows broadly positive projection across many CTs with Splatter winning by a small margin (Splatter +1.72, Hippocampal CA1-3 +1.69, Oligodendrocyte +1.67) — consistent with its low ct_dominance (0.155 — polysemantic, not Splatter-axis):

![SAE decoder-weight heatmap](figures/fig5alt_decoder_heatmap.png)

**UMAP point cloud** — 2D UMAP of the 323 relaxed-filter features' 64-dim decoder vectors, with hexbin density backdrop. Splatter feature (red star) and 10 random control features (grey diamonds) highlighted:

![SAE UMAP point cloud](figures/fig5alt_umap.png)

</details>

<details>
<summary>Appendix β — unified bar-chart view of all 11 methods (for readers who want a clean ranked view)</summary>

A 12-panel grid (one per method, plus consensus) showing top-5 CTs as horizontal bars with method-specific units. Sparse CTs (zero_frac ≥ 0.20) are hatched. Same data as Fig 3 main, different visual encoding. The consensus panel counts appearances across the 10 rank-consensus methods; conditional MI has its own panel but casts no vote, because its per-cell-type ordering is not identifiable at this cohort size:

![Unified bar-chart grid (β)](figures/figbeta_bars.png)

</details>

## Cognitive-residual variants

Beyond the canonical model trained on raw `cogn_global`, two variants train on **pathology-residualized cognition**, asking how much non-pathology-mediated cognitive signal the encoder captures.

- **Variant A (gpath-only):** target = `cogn_global − (α + β·gpath)`, fit per-fold on training subjects only.
- **Variant B (multi-axis):** target = `cogn_global − (α + β₁·gpath + β₂·tangsqrt + β₃·amylsqrt)`. Sensitivity check.

The **default residual base for both variants is a stacked TabPFN-2.6 + RandomForest average** (per-subject mean prediction; sigma = elementwise max). The stacked base improves the residual-base R² from TabPFN-only 0.181 → 0.219 (Variant A) and lifts the composite ResDec-MHE R² from 0.249 → 0.280. **Across 5 seeds × 5 folds = 25 paired observations**, the stacked-base advantage is **Δ = +0.038 ± 0.036, 23/25 paired wins, n=25 paired Wilcoxon-greater p = 9×10⁻⁶, Stouffer combined p (across the 5 seeds) = 0.0002, 5/5 seeds favor stacked**. Cross-seed std (0.008) is ~10× smaller than within-seed cross-fold std (~0.08) — the +0.038 Δ is a stable effect across seeds, not a single-seed artifact.

**Variant A composite R² across residual-base choices (5-fold mean ± std, best-checkpoint reinfer):**

| Residual base | Composite R² | Encoder marginal Δ (5/5 folds, p=0.031) |
|---|---:|---:|
| **Stacked TabPFN+RF (default)** | **0.280 ± 0.066** | +0.061 over base (p=0.031) |
| TabPFN-only | 0.249 ± 0.095 | +0.068 over base (p=0.031) |
| RandomForest only | 0.239 ± 0.041 | +0.042 over base (p=0.031) |

| Model on residualized target | Variant A R² (5-fold) | Variant B R² (5-fold) |
|---|---|---|
| **ResDec-MHE w/ stacked base (this repo)** | **0.280 ± 0.066** | 0.184 ± 0.073 |
| ResDec-MHE w/ TabPFN-only base | 0.249 ± 0.095 | 0.168 ± 0.083 |
| RandomForest               | 0.197 ± 0.034 | 0.149 ± 0.072 |
| TabPFN-2.6 standalone       | 0.181 ± 0.090 | 0.157 ± 0.090 |
| SVR (RBF)                   | 0.157 ± 0.040 | 0.129 ± 0.038 |
| XGBoost (CPU)               | 0.138 ± 0.050 | 0.053 ± 0.102 |
| Clinical-only (APOE+age+sex+ed+Braak) | 0.020 ± 0.041 | 0.007 ± 0.044 |
| ElasticNet                  | -0.003 | -0.002 |
| Ridge                       | -0.164 ± 0.108 | -0.168 ± 0.152 |

For Variant A: stacked-base ResDec-MHE wins the panel by +0.083 over the strongest classical baseline (RandomForest) and +0.099 over TabPFN. The clinical-only baseline at R²≈0.02 confirms residualization is clean — most clinical signal is via pathology and the residual target retains negligible clinical predictivity. The "swap residual base" choice is exposed via the variant config's `data.tabpfn_oof_dir` / `tabpfn_outer_dir` fields; see `configs/resdec_mhe/cogn_residual/{gpath_only,gpath_only_tabpfn_base,gpath_only_rf_base,multi_axis,multi_axis_tabpfn_base}.yaml`.

**Variant A permutation null** (N=50 full-pipeline label-shuffle re-trains, stacked base — matches the canonical N=50 headline; outputs at `outputs/canonical/cogn_residual/gpath_only/permutation_test_n50_stacked/permutation_summary.json`):
- **z = +8.24 null-std units**, one-sided empirical p = 0.0196 (= 1/51, floor at N=50)
- null mean = −0.2356 ± 0.0626
- 0/50 null permutations ≥ canonical R²=+0.280
- N=20 stacked-base sensitivity check (preserved at `permutation_test_n20_stacked/`): z = +9.79; TabPFN-only N=20 (`permutation_test_n20/`): z = +6.64.

**Variant B permutation null** (N=20 stacked base; `multi_axis/permutation_test_n20_stacked/`): z = +4.81, p = 0.0476, 0/20 null ≥ canonical R²=+0.184, null mean = −0.253 ± 0.091. Confirms multi_axis residualized target is also predictable above null.

**Cross-variant differential analyses (stacked base):**
- DAE (per CT-gene attribution magnitude paired Wilcoxon): 0/148335 pairs significant at BH-FDR for Captum IG / GradientSHAP / SmoothGrad → variant doesn't redirect per-pair attribution.
- DCR (per-method CT-rank Spearman): ρ = 0.65-0.96 for 7/8 attribution methods → CT importance ranking preserved. Captum IG ρ=0.88, GAF AF ρ=0.96, GMAR ρ=0.95. One outlier: gradient-free GAF at ρ=-0.07 (mildly improved from -0.20 under TabPFN-only; method-noise rather than biology). Multi-axis Captum IG ρ=0.78.
- DCCI (CT-CT edge attention paired Wilcoxon): 0/961 edges significant → CCC structure preserved.

**Within-variant binned subgroup** (top vs bottom quartile residualized target; n_resilient = n_vulnerable = 129 each from N=516; stacked-base attribution for variants):
- DGE Wilcoxon: canonical 4154/148335 sig pairs; Variant A 1239 (≈30 % of canonical); Variant B 261 (≈6 %). Monotonic decrease as residualization removes more variance.
- DGE DESeq2: 0/148335 sig in all 3 variants. Cross-method disagreement vs Wilcoxon at this N (~258) is dramatic — the deep model captures distributional signal classical DGE cannot recover.
- Per-CT Captum importance: 0/31 CTs significant in canonical or Variant B; **1/31 in Variant A: Deep-layer corticothalamic and 6b (padj=0.033)** — the same CT that hosts PDE10A/ADAMTSL1/NRXN3/ERBB4 in the gene-level resilience module. Attribution-level convergence with gene-level finding.
- Differential CCC: 0/961 edges significant in canonical / Variant A.

**Variant A counterfactuals** (Wachter Mode-A literal, B=20 batched on the 148,335-dim PFC slice, two target modes; `interpretability/counterfactuals_{relative,absolute}/`):
- Top-5 CT overlap relative-vs-absolute: **4/5** (matches canonical CF's 4/5 stability).
- Top-10 (CT, gene) pair overlap: **8/10** (matches canonical's 8/10).
- Top-5 CTs (across both modes): Ependymal, Upper rhombic lip, Amygdala excitatory, Medium spiny neuron, Vascular/Lower rhombic lip — sparse / non-cortical compartments. The Splatter dominance of canonical CF is absent under variant residualization, suggesting pathology-residualization re-routes the model's actionable-perturbation surface to different compartments.
- Variant CF wall is **3.7× faster than canonical** (~150 min vs canonical 548 min per mode); residualized target is more easily perturbed.

**Variant A distributional analyses** (raw pseudobulk; `interpretability/distributional_resilience/wasserstein_per_celltype_pseudobulk.json` + `interpretability/conditional_mi_per_celltype_raw_{max,vector}.json`):
- **Wasserstein-1 top-5 CTs by mean W₁**: Splatter (mt-genes), **Fibroblast (top gene FKBP5, W₁=0.41)**, Miscellaneous (ROBO2), **Deep-layer corticothalamic and 6b (top gene PDE10A, W₁=0.38)**, Hippocampal CA1-3 (NRG1).
- **Conditional-MI top-5 CTs**: **Deep-layer corticothalamic and 6b (cond=0.214, #1)**, Bergmann glia, Choroid plexus, Eccentric MSN, Committed OPC. The L6-CT compartment is the only top-5 entry with positive Δ (cond < unc, indicating pathology-mediated info present); the others have cond > unc (pathology-orthogonal residual signal).
- **Astrocyte's top gene by W₁ is ALDH1A1 (W₁=0.31)** — distributional-level support for the retinoic-acid-arm interpretation.

**Multi-way convergence on Deep-layer corticothalamic and 6b for variant resilience**: binned-subgroup attribution-level (padj=0.033, Variant A only), Wasserstein top-4 with PDE10A as lead gene, Conditional-MI rank-1. This is a 3-way convergence on the L6-CT synaptic-matrisome resilience module (PDE10A + ADAMTSL1 + NRXN3 + ERBB4) — analogous to canonical's 6-way Splatter convergence but localized to a circuit-defined cortical compartment rather than the heterogeneous Splatter pseudobulk.

**Variant A learning curve** (5 seeds × 4 sub-Ns; `outputs/canonical/cogn_residual/gpath_only/learning_curve_k5/`):

| N | Cross-seed mean R² | Range across 5 seeds |
|---:|---:|---|
| 100 | +0.145 | [+0.098, +0.176] |
| 200 | +0.156 | [+0.125, +0.189] |
| 300 | +0.133 | [+0.074, +0.201] |
| 400 | +0.169 | [+0.136, +0.213] |
| **516 (full, EXP-051 stacked seed 42)** | **+0.280** | — |

All pairwise sub-N Wilcoxon (n=25 paired observations each) p > 0.14 — sub-Ns are noise-equivalent. Sub-N vs full-N=516 (paired by fold at seed 42, n=5): 5/5 fold wins for canonical, p=0.0312 (smallest possible at n=5) at every sub-N. **Only robust claim**: N=516 dominates every sub-N. Cross-seed std (~0.03–0.05) is 3–4× smaller than within-seed cross-fold std (~0.09–0.14) — fold-split drives noise, not seed.

Interpretation: residualizing cognition against pathology retains substantial predictive signal that ResDec-MHE captures better than any tested baseline; the model attends to the same per-(CT, gene) features regardless of which scalar cognitive component is the target. Cognitive resilience is a fine-grained gene-by-cell-type phenotype, not a coarse-grained CT-level rewiring. The Variant A perm-null at z=+8.24 (N=50, p=1/51) and the multi-way convergence on Deep-layer corticothalamic and 6b (PDE10A) plus Astrocyte ALDH1A1 plus Fibroblast FKBP5 represent the strongest model-based + model-free cross-validated signals for pathology-orthogonal cognitive resilience at cell-type-by-gene resolution in human PFC to date (per WebSearch as of 2026-05-04 / Sun 2025 *Cell* multi-omic atlas).

Full per-variant artifacts under `outputs/canonical/cogn_residual/{gpath_only,multi_axis}/`. Plan + execution doc: `docs/plans/2026-05-03-cogn-residual-variant-design.md`. Per-experiment registry: `docs/MASTER-INFO.md` EXP-045 through EXP-058.

## Reproducibility

ROSMAP cohort data is gated. Place the inputs at:
- `data/snRNAseq/adata_ROSMAP_preprocessed.h5ad` (≈70 GB; 516 subjects × 31 CTs × 4785 HVGs)
- `data/precomputed/R*.pt` (516 files, one per subject: pseudobulk + cell metadata cache)
- `data/canonical/tabpfn_outer_fold{0..4}.npz`, `tabpfn_oof_fold{0..4}.npz` (per-fold TabPFN caches)
- `outputs/splits.json` (canonical 5-fold split assignments)
- `data/metadata_ROSMAP/metadata.csv` (clinical metadata)

Tests:
```bash
uv run pytest tests/unit/         # per-module
uv run pytest tests/integration/  # end-to-end
uv run pytest tests/              # full suite, ~12 min serial on a quiet host
```

End-to-end pipeline:

```bash
# 1. Build TabPFN caches
uv run python scripts/resdec_mhe/tabpfn/compute_top_k_features.py
uv run python scripts/resdec_mhe/tabpfn/compute_oof.py
uv run python scripts/resdec_mhe/tabpfn/compute_outer.py

# 2. Train ResDec-MHE 5-fold (parallel across 2 GPUs)
CONFIG=configs/resdec_mhe/canonical.yaml \
OUTROOT=outputs/canonical/p5_canonical_seed42 \
SEED=42 \
bash scripts/resdec_mhe/training/run_5fold_parallel.sh

# 3. Aggregate the paper baseline table
uv run python scripts/resdec_mhe/interpretability/make_baseline_table.py

# 4. Headline interpretability suite
uv run python scripts/resdec_mhe/interpretability/captum_composite_attribution.py
uv run python scripts/resdec_mhe/interpretability/run_distributional_resilience.py
uv run python scripts/resdec_mhe/interpretability/run_loco_zero_out.py
uv run python scripts/resdec_mhe/interpretability/run_resilience_analyses.py --aggregation raw_max

# 5. SAE distributed-representation suite
uv run python scripts/resdec_mhe/interpretability/extract_sae_activations.py
CUDA_VISIBLE_DEVICES=0 GPU_INDEX=0 NUM_GPUS=2 bash scripts/resdec_mhe/run_sae_sweep.sh &
CUDA_VISIBLE_DEVICES=1 GPU_INDEX=1 NUM_GPUS=2 bash scripts/resdec_mhe/run_sae_sweep.sh &
wait
uv run python scripts/resdec_mhe/interpretability/run_sae_causal_patching.py

# 6. Permutation null (N=50, full-pipeline; ~16 hr in tmux)
tmux new -d -s permnull_n50 'bash scripts/resdec_mhe/_launch_permnull_n50_perm_shard.sh'
uv run python scripts/resdec_mhe/training/aggregate_permnull_n50_shards.py

# Render the README's figures (10 PNG outputs in figures/)
uv run python scripts/archive/figures_pre_seaad/make_readme_fig1_problem.py
uv run python scripts/archive/figures_pre_seaad/make_readme_fig2_result.py
uv run python scripts/resdec_mhe/interpretability/make_readme_fig3_methods_grid.py
uv run python scripts/archive/figures_pre_seaad/make_readme_fig3alt_brain_anatomy.py
uv run python scripts/archive/figures_pre_seaad/make_readme_fig3alt_voronoi.py
uv run python scripts/resdec_mhe/interpretability/make_readme_fig4_upset.py
uv run python scripts/archive/figures_pre_seaad/make_readme_fig5_sae_main.py
uv run python scripts/archive/figures_pre_seaad/make_readme_fig5alt_decoder_heatmap.py
uv run python scripts/archive/figures_pre_seaad/make_readme_fig5alt_umap.py
uv run python scripts/resdec_mhe/interpretability/make_readme_figbeta_bars.py
```

## Repository structure

### Top-level

```
proj_ml_snrna/
├── src/             # Production source (importable as src.*)
├── scripts/         # CLI entrypoints + orchestration
├── configs/         # OmegaConf YAMLs
├── tests/           # pytest tree
├── baselines/       # Vendored or adapted external baselines
├── tables/          # Tracked baseline + ablation tables (.md, .csv)
├── figures/         # Tracked README figures (PNG)
├── tools/           # Standalone tooling (test runners, sweeps)
├── docs/            # Local-only knowledge base + plans (gitignored)
├── data/            # Raw + precomputed inputs (gitignored)
├── outputs/         # Training + interpretability outputs (gitignored)
├── pytest.ini       # Pytest config (markers, ignore patterns)
├── README.md        # This file
└── LICENSE          # GPL-3.0
```

### `src/` — production code

```
src/
├── analysis/                  # Post-hoc analyses
│   ├── attribution/           # Captum IG, GradientSHAP, SmoothGrad
│   ├── attention/             # AttnLRP, GMAR, GAF AF/AGF/GF
│   ├── distributional/        # Wasserstein-1, pseudobulk distributional shifts
│   ├── information_theory/    # Conditional MI, raw-pseudobulk
│   ├── perturbation/          # LOCO zero-out, counterfactuals (Wachter Mode-A)
│   ├── sae/                   # Sparse autoencoders: TopK, BatchTopK, training, inference
│   ├── ccc/                   # Cell-cell-communication graph analyses
│   └── statistical/           # Wilcoxon, Stouffer, BH-FDR, bootstrap CI
├── data/                      # Data IO and pipeline
│   ├── cohorts/        # AnnData → per-subject pseudobulk + cell metadata
│   ├── feature_loaders.py # Cached PrecomputedDataset (.pt files)
│   ├── datamodule.py          # PyTorch Lightning DataModule
│   ├── feature_loaders.py     # Targets and metadata utilities
│   ├── splits.py              # Stratified K-fold split logic
│   └── constants.py           # CT names, region IDs, edge type IDs
├── models/                    # Encoder + heads
│   ├── full_model.py          # CognitiveResilienceModel (encoder)
│   ├── hgt/                   # Heterogeneous Graph Transformer
│   ├── set_transformer/       # ISAB-based set transformer over cells per CT
│   ├── fusion/                # Cross-attention fusion of HGT + set-transformer
│   ├── pathology_attention/   # Pathology-stratified attention pooling
│   └── resdec_head/           # ResDecMHEHead (canonical head)
│       ├── film_metadata.py            # FiLM conditioning layer
│       ├── tabm_wrapper.py            # TabM-style multi-head expansion
│       ├── differential_attention.py       # Vanilla MHA + diff-attention variant
│       └── hyper_connections.py       # HyperConn residual link
├── training/                  # Lightning training
│   ├── resdec_lightning_module.py  # The LightningModule
│   ├── callbacks/                  # Custom Lightning callbacks
│   └── optimizers/                 # OptimizerFactory + LR schedulers
├── inference/                 # Inference pipelines
├── visualization/             # Figure-drawing primitives
│   ├── theme.py               # Project visual standard (palettes, fonts, save_fig)
│   ├── prediction_plots.py    # Predicted vs actual, per-fold scatters
│   ├── archive/attribution_plots.py   # Captum / SAE attribution figures
│   ├── attention_plots.py     # Attention rollout, per-CT magnitudes
│   ├── archive/distributional_plots.py # Wasserstein, density overlays
│   ├── archive/architecture_plots.py  # Architecture diagrams
│   └── ...                    # Additional per-analysis modules
└── utils/                     # Shared utilities (io, gene names, cell types, reproducibility)
```

### `scripts/resdec_mhe/` — CLI entrypoints + orchestration

```
scripts/resdec_mhe/
├── training/
│   ├── train.py                              # Main training driver
│   ├── run_5fold_parallel.sh                 # Train 5 folds across 2 GPUs
│   ├── run_seed_variation.sh                 # Train across 5 seeds for variance estimate
│   ├── run_permutation_test.py               # Full-pipeline label-shuffle null
│   ├── run_permutation_test_inference_only.py # Strategy-A perm null (~1 sec/perm)
│   ├── aggregate_permnull_n50_shards.py      # Aggregate sharded perm-null shards
│   └── _launch_permnull_n50_perm_shard.sh    # tmux launcher for sharded perm null
├── tabpfn/
│   ├── compute_top_k_features.py             # Build top-K HVG selection for TabPFN
│   ├── compute_oof.py                        # Inner-OOF predictions (training residual base)
│   └── compute_outer.py                      # Outer-fold predictions (val residual base)
├── interpretability/        # ~100 scripts: SAE, Captum, CMI, Wasserstein, figures
│   ├── captum_composite_attribution.py       # Captum IG over the canonical model
│   ├── extract_sae_activations.py            # Pull encoder activations for SAE training
│   ├── run_sae_sweep.sh                      # 60-config SAE sweep
│   ├── run_sae_causal_patching.py            # SAE feature causal-patching experiment
│   ├── run_distributional_resilience.py      # Pseudobulk Wasserstein-1
│   ├── run_loco_zero_out.py                  # LOCO ΔR² ablation
│   ├── run_resilience_analyses.py            # Conditional MI on raw pseudobulk
│   ├── make_baseline_table.py                # Aggregate canonical + 22 baselines
│   ├── make_readme_fig{1,2,3,4,5}_*.py       # README figure orchestrators
│   └── ...                                   # ~80 additional analysis + figure scripts
├── eval/                                     # Evaluation utilities
└── batch_runners/                            # Sweep runners
```

### `configs/` — OmegaConf YAMLs

```
configs/
├── default.yaml                              # Base configuration (anonymized example paths)
├── resdec_mhe/
│   ├── canonical.yaml                        # Canonical reproduction config (the actual one)
│   ├── example_config.yaml                   # Anonymized template — copy + edit
│   ├── ablations/                            # Per-ablation YAMLs (no-tabpfn, no-film, ...)
│   ├── diff_test_no_reg_with_flag.yaml       # DiffAttn variant config
│   └── entropy_reg.yaml                      # Entropy-regularization variant
├── ablations/                                # Cross-cutting ablation configs
├── archived/                                 # Pre-canonical configs (kept for diff/history)
├── hpo_round6.yaml, hpo_round7.yaml          # Optuna HPO sweep configs
└── MapMyCells/                               # MapMyCells alignment configs
```

### `tests/` — pytest tree

```
tests/
├── unit/                # Per-module unit tests (5,024 tests, ~12 min serial sweep)
│   ├── analysis/        # SAE, Captum, CMI, Wasserstein
│   ├── data/            # Datasets, datamodule, splits, loaders
│   ├── models/          # Encoder + heads
│   ├── training/        # Lightning module, optimizers, schedulers
│   ├── visualization/   # Figure-drawing primitives
│   ├── interpretability/# Interp orchestrator helper tests
│   └── archive/         # Pre-canonical legacy tests (excluded by pytest.ini)
├── integration/         # End-to-end pipeline smoke tests
├── regression/          # Numerical regression checks
├── smoke/               # Fast sanity checks
└── negative/            # Negative-controls (intentional failures)
```

### `baselines/` — vendored or adapted external baselines

```
baselines/
├── mixmil/                # MixMIL (Engelmann et al. 2024) — adapted for the 516-split
├── scPhase/               # scPhase (Wu et al. 2026) — adapted
├── gpio/                  # GPIO baseline
├── cloudpred/             # CloudPred (Daum et al. 2024)
├── perceiver_io/          # Perceiver-IO baseline
├── set_transformer/       # Set-transformer-only baseline
└── abmil/                 # Attention-MIL baseline
```

### `outputs/` (gitignored) — training + interpretability artifacts

```
outputs/
├── canonical/                                  # Canonical run artifacts
│   ├── p5_canonical_seed42/                    # 5-fold canonical training output
│   ├── p5_ablation_*/                          # Ablation training outputs
│   ├── permutation_test_n50_full/              # N=50 permutation null shards + summary
│   ├── clinical_baseline/                      # Clinical-only LinReg + ElasticNet
│   ├── interpretability/                       # All post-hoc analyses
│   │   ├── captum_ig/                          # Captum IG attribution outputs
│   │   ├── captum_robustness/                  # GradientSHAP + SmoothGrad
│   │   ├── attention_attribution/              # AttnLRP / GMAR / GAF outputs
│   │   ├── distributional_resilience/          # Wasserstein-1 pseudobulk
│   │   ├── conditional_mi_*.json               # CMI variants (raw_max, raw_vector)
│   │   ├── loco_zero_out/                      # LOCO ΔR² per CT
│   │   ├── counterfactuals_{relative,absolute}/# Wachter counterfactuals
│   │   ├── ccc/, ccc_heterogeneity/            # Cell-cell-communication analyses
│   │   ├── seed_variation_wilcoxon.json        # Cross-seed Wilcoxon + Stouffer
│   │   ├── baseline_fdr_correction.json        # BH-FDR + Bonferroni vs 22 baselines
│   │   ├── paper_baseline_table.{md,csv}       # Full 22-baseline + 13-ablation table
│   │   └── ...                                 # ~60 additional analysis JSONs
│   └── sae/                                    # Sparse autoencoder sweep + causal patching
│       ├── batch_topk/, topk/                  # Per-architecture sweeps
│       ├── feature_xref_consensus.json         # Consensus across SAE configs
│       ├── stability_smaller_m/                # 180-config smaller-m sweep
│       └── cross_seed_stability/               # Cross-seed feature stability
└── splits.json                                 # Canonical 5-fold split assignments
```

### `data/` (gitignored) — inputs

```
data/
├── snRNAseq/             # Preprocessed AnnData (h5ad)
├── precomputed/          # Per-subject pseudobulk + cell metadata cache (R*.pt files)
├── canonical/            # Per-fold TabPFN OOF + outer caches (tabpfn_*.npz)
├── metadata_ROSMAP/      # Clinical metadata CSV
├── database/             # CellChatDB ligand-receptor pairs
└── liana_cache/          # LIANA-derived cell-cell communication graphs
```

## Citation

```
Hong, J.H. (2026). ResDec-MHE: Hybrid Graph-Tabular Model for Cognitive
Resilience Prediction with Multi-Method Interpretability. GitHub:
https://github.com/Joon-Hwan-Hong/multi-scale-hybrid-hgt
```

## License

GPL-3.0. See [LICENSE](LICENSE).

## Acknowledgments

PyTorch, PyTorch Lightning, Pyro, OmegaConf, scanpy, anndata, statsmodels, Captum. Baselines: TabPFN-2.6 (Hollmann et al. 2025), XGBoost, MixMIL (Engelmann et al. 2024), scPhase (Wu et al. 2026), GPIO, CloudPred, Perceiver-IO. SAE methodology: Cunningham et al. 2024, Bussmann 2024, Gao 2024, Paulo & Belrose 2025, Heap et al. 2026. ROSMAP cohort: Religious Orders Study and Memory and Aging Project, Rush Alzheimer's Disease Center.
