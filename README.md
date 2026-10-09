# Cell-type-resolved post-mortem brain gene expression and ante-mortem blood profiles predict cognition and cognitive resilience

Research code for a manuscript in preparation, using ResDec-MHE for cell-resolved model interrogation and paired brain/blood molecular analyses. Updated **7 October 2026** for the applied framework-led manuscript and six-figure portfolio.

## Scientific questions

Cognition varies among people carrying Alzheimer's disease neuropathology. This project asks which brain cell populations inform cognitive prediction, how their expression relates to pathology and cognition, and which measurements collected during life connect to brain cellular and protein profiles. Repeated cognitive assessments characterize the level and timing of the information carried by those measurements.

The tissue analyses combine the original ROSMAP DLPFC single-nucleus RNA-sequencing dataset and the **111-donor multiregion dataset** into a shared cell-type vocabulary. The modelling cohort contains **516 donors**, with a fixed panel of **4,785 genes across 31 cell types**. The merged sources cover six broad brain regions. Original DLPFC BA9 and multiregion frontal-pole BA10 samples share the prefrontal model group; Methods retains their source distinction. Independent cohort analyses use the Seattle Alzheimer's Disease Brain Cell Atlas (SEA-AD) and PsychAD's Mount Sinai collection. Circulating-assay analyses retain each assay's own fitting and held-out scoring donors.

## Outcomes and model

Three quantities have distinct roles:

| Quantity | Definition and use |
| --- | --- |
| Global cognition | The ROSMAP cognitive composite nearest death; the primary tissue predictor's outcome. |
| Encoder training residual | Observed cognition minus the tabular base's training-only out-of-fold prediction; the encoder learns this increment. |
| Cognitive resilience | Cognition after ordinary least-squares adjustment for measured neuropathologies; the outcome for standalone assay predictors and specified tissue variants. Historical decline and post-draw change are evaluated separately. |

ResDec-MHE adds a learned encoder prediction to a fixed TabPFN-2.6 base prediction:

```text
predicted global cognition = tabular prediction + encoder prediction of its residual
```

The base uses training-selected cell-type expression features. The encoder combines pooled and regional pseudobulk expression, sampled individual nuclei and cell–cell communication features through a heterogeneous graph transformer, a set transformer and cross-attention fusion. Pathology-conditioned pooling uses global pathology, amyloid and tangle measures. The prediction head also receives APOE genotype, sex, age and missingness indicators through an eight-component metadata vector. APOE uses allele-presence bits for ε2, ε3 and ε4.

[Canonical configuration](configs/resdec_mhe/canonical.yaml), [inherited defaults](configs/default.yaml) and the [Lightning module](src/training/resdec_lightning_module.py) define these inputs and the composite prediction. [Residual-target configurations](configs/resdec_mhe/cogn_residual/) specify the separate pathology-adjusted analyses.

## Current findings

| Analysis | Result and scope |
| --- | --- |
| Cell-population dependence and association | A sparse mapped group with SST/NPY/NOS1 enrichment in the DLPFC input source ranks among the leading three expression-zeroing costs in all five technical training runs. Its native mixtures depend on input source. A separate consensus of partial association, mediation and two interaction procedures involving raw cognition and global AD pathology supports **seven other neuronal populations** against their sampling-depth-preserving donor-reassignment references. Prediction dependence and observed-expression associations identify distinct cellular information. |
| Molecular identity across cohorts | The sparse mapped group has the highest SST expression in most carrying donors across nine SEA-AD regions. Marker identity and population dependence ordering have distinct cross-cohort behaviour; the R²-effect ordering has mean between-cohort Spearman agreement **−0.0762**. |
| Paired blood–brain molecular correspondence | In **136 paired donors**, monocyte RNA has its largest same-person correspondence gap with microglial RNA among **31 brain populations**: **0.0209** across **1,633 shared expressed genes**, and **0.0195** across all **1,714 shared genes**. Serum profiles predict **ten of 67 targeted brain proteins** after multiplicity correction, in **194–195 scoring donors** for the supported proteins. |
| Tissue prediction | Nested pooled out-of-fold **R² = 0.4266** in 516 donors; TabPFN base **0.4229**. Checkpoints are chosen within the training portion of each outer fold. The matched mean-fold ResDec-MHE-minus-base difference is **0.0026, p = 0.80**. |
| SEA-AD transport | Five frozen ROSMAP full-framework models were evaluated separately in **all ten regions**, with **31–81 scored donors per region**. The **50 stored model–region correlations** span Spearman **0.1804–0.5521**; absolute R² values are negative on the external cognitive scale. Models repeat each region's donors, and regions overlap. These communication-enabled full-roster evaluations are distinct from the older prefrontal-only protocol. |
| PsychAD transport | The full frozen framework was evaluated in **762 Mount Sinai donors** using source-verified gene identifiers, real communication inputs and observed APOE. The predefined primary pathology-input route gives Spearman **0.5773** for raw CDR and **0.3157** for Braak/CERAD-adjusted CDR, with R² **−0.0872** and **0.0110**, respectively. These measure rank association and accuracy on the external outcome scale. Table S4 retains all twenty model readings and four ensembles, including the zero-pathology-input sensitivities. |
| Historical cognitive decline | A directly trained pathology-adjusted rate model scores **468 donors** with at least three visits; two technical runs give mean **R² = 0.0698** and Fisher-z Spearman **ρ = 0.2459**. Checkpoints are selected on the scored folds; historical decline is separate from subsequent change after collection. |
| Serum prediction of cognitive resilience | A serum metabolome ridge predictor fitted on **253 modelling donors** reaches Pearson **r = 0.3897**, out-of-sample **R² = 0.1245**, in **194 held-out ROSMAP donors outside the tissue-modelling cohort**. |
| Change after serum collection | The level-trained serum score correlates with endpoint-excluded change from the draw onward at unadjusted **r = 0.2380 in 86 held-out donors**. A separate strictly post-draw, baseline-adjusted comparison gives partial **r = 0.1138, p = 0.1394 in 175 donors**. These protocols have different donor rosters and visit windows. |
| Clinical comparisons | In **113 matched donors** with Braak stage IV–VI, a diagnosis-trained serum classifier has **AUC = 0.7083** and the cached nested tissue score trained on raw cognition has **AUC = 0.8665**. In separate held-out level-target comparisons, adding serum to cognition measured at the draw changes Pearson correlation by **0.0002 in 186 donors**. Post-mortem targeted brain proteins add **0.0111 in 333 donors** over the cognitive composite at the visit nearest three years before death, retained if at least one year earlier. |

Expression zeroing is a prediction-time perturbation of pooled and regional pseudobulk rows. Its cost is the loss in raw-cognition composite R² with the tabular base fixed; sampled-nucleus, cell-presence and communication inputs remain. The mixed-method association consensus and external product-term interaction tests measure separate relationships.

The gene table retains signed original estimates for illustrative SHISA6/MGE, GRM8/CGE and HES4/corticothalamic–6b associations and every other tested pair. Cross-cohort attribution contributions compare **population orderings** based on top-gene attribution magnitudes; the donor-mean contribution uses unrescaled scores. The separate gene-list analysis changes the reference and applies square-root scaling. Expression controls preserve either each row's value multiset or each feature's mean and variance; leader recovery compares each method with its own observed leader.

The blood-routing display shows separate population-query and assay-key contrasts by technical run. Assay signatures use a co-pathology-adjusted outcome defined over assay-covered modelling donors; cross-fitting is conditional on that definition. This within-cohort readout has its own target construction, distinct from the standalone held-out serum-level and brain-protein predictors. All displayed molecular-input R² contrasts score raw cognition, using recomposed predictions for composite-trained neural arms.

Nested accuracy pools the two technical seeds' out-of-fold predictions over the same 516 donors. The earlier **0.4550** reference is a seed-42 five-fold mean with checkpoints chosen on the scored fold. Interpretability analyses use those scored-fold-selected models. Each analysis retains its own checkpoint rule, fold aggregation and control; seed repetitions reuse the frozen donor folds.

Blood assays are integral alternative and combined model inputs. A separately fitted blood/pathology/demographic encoder predicts cognition above its outcome-shuffled control in **272 donors carrying at least two platforms**. For pathology-adjusted cognition, adding an encoder to the blood tabular base reduces rank correlation by **0.1189**. Combined tissue/blood models expose recorded population-query and platform attention marginals alongside their matched content-shuffled contrasts. These model readouts retain their actual inputs and control definitions; paired molecular measurements provide separate biological evidence.

## Code navigation

| Purpose | Source |
| --- | --- |
| Cohort inputs and donor batches | [Cohort adapters](src/data/cohorts/), [data module](src/data/datamodule.py), [cohort configurations](configs/cohorts/) |
| Tissue model | [Encoder](src/models/full_model.py), [fusion](src/models/fusion/), [residual head](src/models/resdec_head/), [training driver](scripts/resdec_mhe/training/train.py) |
| Tabular caches and residual targets | [TabPFN cache builders](scripts/resdec_mhe/tabpfn/), [residual-target builders](scripts/resdec_mhe/cogn_residual/), [nested split builder](scripts/audit/build_nested_splits.py) |
| External cohort prediction | [SEA-AD tabular transport](scripts/resdec_mhe/resilience_ops/run_base_transport.py), [SEA-AD full-model transport](scripts/resdec_mhe/resilience_ops/run_fullstack_transport.py), [source-verified PsychAD full-framework evaluation](scripts/resdec_mhe/resilience_ops/psychad_repair_20261007.py) |
| Expression dependence and attribution | [Expression-zeroing producer](scripts/resdec_mhe/interpretability/run_loco_zero_out.py), [donor-restricted comparison](scripts/audit/loco_donor_restricted_occlusion.py), [interpretability analyses](scripts/resdec_mhe/interpretability/) |
| Association consensus controls | [Sampling-depth-preserving comparison](scripts/audit/moderation_abundance_floor.py), [consensus diagnostics](scripts/audit/moderation_consensus_vs_abundance.py) |
| Circulating assays and tissue proteins | [Connection programme](scripts/connection/README.md), [assay producers](scripts/connection/modalities/), [monocyte processing](scripts/connection/monocyte/), [protein and mediation analyses](scripts/connection/mediation/) |
| Longitudinal and clinical comparisons | [Tissue temporal analysis](scripts/connection/temporal/brain_signal_in_time.py), [clinical benchmarks](scripts/connection/benchmark/) |
| Manuscript reporting | [Number derivation](scripts/manuscript/derive_manuscript_numbers.py), [supplementary-table builder](scripts/manuscript/build_supplementary_tables.py), [Word editing and checks](scripts/manuscript/) |
| Validation code | [Unit tests](tests/unit/), [integration tests](tests/integration/) |

The tracked [baseline table](tables/baseline_table.csv) retains its historical comparison rows. Current manuscript comparisons additionally specify their checkpoint selection, target and aggregation through local reporting artifacts.

## Data access and reproduction

ROSMAP data are accessed through the AD Knowledge Portal/Synapse under the relevant data-use terms. The tissue input is a derived merge of the DLPFC resource (**syn31512863**) and the RNA view of a multiregion multiome resource (**syn66271522**). No single deposited ROSMAP release is the merged expression object used here. Clinical and neuropathological tables come from **syn3191087**; assay-specific accessions and transformations are recorded in the local manuscript's Methods.

SEA-AD single-nucleus data come from the Allen Institute's public `s3://sea-ad-single-cell-profiling` bucket; clinical and pathology tables come from the SEA-AD portal. PsychAD metadata and expression come from **syn53446136** and **syn68554477**, with the applicable data-use certificates. Cohort and assay providers retain their own access terms.

Reproduction requires the authorized inputs, the mapped gene/cell-type rosters, frozen donor splits, per-donor tensors and fold-specific tabular caches. The configurations and producers record their expected paths. Common local inputs include `data/precomputed/`, `data/canonical/`, `data/metadata_ROSMAP/` and `outputs/splits.json`; separate assay and external-cohort producers read additional inputs. Some scripts contain project-specific absolute paths that must be reviewed for a new installation.

[requirements.lock.txt](requirements.lock.txt) records the current environment, including Python 3.12-era scientific packages and CUDA-specific dependencies. Historical experiments retain their own run/configuration records. Reproduction should match the intended target, fitting/scoring populations, frozen folds, preprocessing, checkpoint rule and permutation procedure before launching a producer.

The working project keeps the manuscript, supplementary workbook, numeric source ledger and canonical result artifacts under **local-only** `docs/` and `outputs/`. Data, fitted checkpoints and caches are also excluded from the code repository. Local agent configuration (`.agent/`, `.codex/` and `agent.md`) is excluded. A code-only checkout therefore needs those authorized inputs and reporting artifacts to reproduce the complete manuscript.

## Current manuscript figures and reporting

The author-approved portfolio uses **six main figures and six supplementary figures**. The sequence is cohorts/framework, neuronal/gene relationships, independent clinical and anatomical applications, ante-mortem modelling, measured RNA/protein brain–blood correspondence, and cognitive targets/time. Blood-input controls occupy Supplementary Figure 4; paired-RNA details occupy Supplementary Figure 5. Raw foundation-versus-full prediction comparisons have no figure panels. All ten SEA-AD regions and the complete PsychAD full-framework evaluation have saved results with their own outcomes and scoring populations.

The default renderer is `scripts/manuscript/figures/build_portfolio.py`. `framework_portfolio.py` dispatches the source-bound empirical builders. Matplotlib plates show all 21 saved focal gene/population coefficients and uncertainty, donor expression–cognition relationships, both full PsychAD clinical outcomes, all ten SEA-AD regional applications, source-specific sampling and marker distributions, assay-availability combinations, the complete 31-population by 136-donor brain–blood correspondence map, all 67 measured proteins and historical-rate predictions. Supplementary Figure 6 adds the existing blood-score/historical-decline correspondence alongside clinical references. Ordinary rendering reads reviewed arrays and stored estimates; model fitting and RNA reconstruction are separate commands. Stable families and reviewed caption/source contracts govern display numbering. `reader_revision_selection_20261007.json` pins the current renderers and portable display bundles; source drift refuses rendering. Panel titles are omitted where axes, legends and captions decode the evidence. The gene/protein/history relationships serve the biological argument.

Figure 1 is authored in HTML/CSS and inline SVG through `figure1_geometry.json`, inspected in Chrome and exported to SVG and 600-dpi PNG. Its three panels combine cohort anatomy, existing provider UMAPs and brain/blood input matrices; show the model; and illustrate its scientific readouts without direct findings. Medial views show one right atlas hemisphere with a strong outer outline and neutral sampled-region proxies. UMAP colours retain their own class legend, and blood matrices have a local negative/zero/positive key. The brain matrices use a nonwhite sequential scientific colour map, and serum lipids, oxylipins and metabolites appear as offset heatmap sheets. The current editable delivery is `figure1_revised_20261007.pptx`. The original author-edited and preceding PowerPoints are preserved. Ordinary rendering never writes PowerPoint files.

Generated PNG/SVG plates and `panel_caption_source_map.json` are local outputs under `outputs/canonical/manuscript_figures/`. The map records panel letters, captions, source paths, hashes and read-time provenance. Supplementary display numbers follow first mention in the manuscript. The companion source modules and retained `legacy_20261003/` renderers are required by the current figure entrypoints and must accompany a source distribution.

The local master is `docs/manuscript/manuscript.docx`, accompanied by the **nine-sheet** `docs/manuscript/supplementary_tables.xlsx`. Tables S1–S9 follow first mention. S1 records actual cohort donor scopes, demographics, missingness and regional coverage. The full-precision `supplementary_table_S3_complete_gene_consensus.csv` retains all 148,335 gene–population pairs and signed constituent estimates. S4 includes the fifty regional model readings, merged-source sampling and annotation records, all one hundred focal regional marker records, ten separate Microglia controls, assignment-confidence summaries, and the twenty PsychAD model readings/four ensembles. The table builder retains the reviewed extensions on regeneration; the six-block S4 extension reads a checksum-bound reporting bundle without opening model inputs or calculating scores. A second bound extension preserves the S2 mixed-group note and the source-qualified conditional protein and historical blood comparisons in S5/S6, with the predecessor-to-final workbook hash chain verified. Immutable source-family CSV copies and prior rendering records are retained separately from current display labels. Native Word editing preserves citation fields, equations and source-bound numbers. Selected claims and omitted analysis families are recorded in `docs/manuscript/findings_selection.json`.

The experiment record has a source correction for EXP-393: its historical `model_residual` comparator is prediction error. The current manuscript retains the verified blood-score/historical-decline comparisons and uses independent tissue-prediction artifacts for cohort transport. The selected evidence and positive omitted families have source-qualified rationale in `docs/manuscript/findings_selection.json`.

The older PNGs under `figures/` and the pre-SEA-AD figure scripts are historical displays; the current manuscript uses the portfolio described above.

## License and credit

Code is licensed under [GPL-3.0](LICENSE). Dataset permissions are governed by the respective providers. This work uses data from the ROSMAP studies at the Rush Alzheimer's Disease Center, the Allen Institute's SEA-AD programme and the PsychAD Consortium, along with the source tissue and assay studies.
