# Assay and modality producers

This directory contains producers and shared helpers for circulating assays, monocyte expression, brain proteins, cognitive trajectories and molecular model inputs. It includes manuscript analyses, sensitivity comparisons and exploratory branches. The [connection guide](../README.md) maps those roles to the clinical and temporal producers in neighboring directories.

Most standalone assay ridges predict **pathology-adjusted cognitive level**. That target differs from raw global cognition, a model's encoder training residual, diagnosis and cognitive slope. Every comparison retains its own fitting/scoring donors and timing window.

## Manuscript source map

| Producer | Role | Local reported artifact |
|---|---|---|
| [serum_heldout_corrected.py](serum_heldout_corrected.py) | Corrected serum/lipidome/oxylipin/plasma assay fits; shared inner-CV ridge helper | `outputs/canonical/modalities_snapshot/serum_heldout_corrected.json` |
| [serum_predicts_brain_proteins.py](serum_predicts_brain_proteins.py) | Serum-to-targeted-brain-protein prediction with distinct raw and sex-adjusted variants | `outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_raw.json` and `_sexadj.json`. The manuscript uses the sex-adjusted 10/67 result; the old unsuffixed artifact is a separate 8/67 record. |
| [srm_adds_to_brain_model.py](srm_adds_to_brain_model.py) | Targeted brain-protein score conditional on cached tissue prediction; 67-protein and 119-peptide panels | `outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json`. Current producer uses fresh fold arrays and training-only imputation/finite/nonconstant feature eligibility. |
| [two_stage_cognition_plus_omics.py](two_stage_cognition_plus_omics.py) | Molecular prediction of the training residual after prior cognition, with independent held-out scoring | `outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json`; stored serum/SRM correlation increments 0.0002/0.0111 on 186/333 scoring donors |
| [resilience_pred_vs_decline.py](resilience_pred_vs_decline.py); [all_arms_vs_decline.py](all_arms_vs_decline.py) | Level-trained assay predictions against endpoint-excluded post-draw slopes | Same-named JSONs in `outputs/canonical/modalities_snapshot/`; serum 86, plasma 423 and lipidome 66 are distinct scoring sets |
| [prognostic_one_outcome.py](prognostic_one_outcome.py); [serum_predicts_decline.py](serum_predicts_decline.py) | Whole-history comparison excluding the final assessment; separate slope-trained serum arm | Same-named JSONs in `outputs/canonical/modalities_snapshot/` |
| [same_molecule_plasma_brain.py](same_molecule_plasma_brain.py); [srm_matched_n.py](srm_matched_n.py) | Cross-tissue protein correspondence; targeted/discovery panels at matched training size | Same-named JSONs in `outputs/canonical/modalities_snapshot/`; panel and scoring-set differences remain explicit |
| [build_serum_signature.py](build_serum_signature.py); [build_multiassay_signature.py](build_multiassay_signature.py); [blood_assay_fusion.py](blood_assay_fusion.py) | Per-fold assay representations and assay-score combinations | `outputs/canonical/serum_signature_per_fold.npz`, `multiassay_signature_per_fold.npz`, `blood_assay_fusion.json` and accompanying reports |

Related manuscript producers are [clinical_discrimination_model_vs_blood.py](../benchmark/clinical_discrimination_model_vs_blood.py), [prognostic_cognitive_slope.py](../benchmark/prognostic_cognitive_slope.py), [prognostic_resilience_signature_cox.py](../benchmark/prognostic_resilience_signature_cox.py), [brain_signal_in_time.py](../temporal/brain_signal_in_time.py) and the [monocyte resilience arm](../monocyte/run_resilience_arm.py). The adjusted 175-donor serum slope test and 213-donor conversion test are separate from the unadjusted 86-donor assay ridge comparison.

## Output routing and dependencies

Destinations vary by producer. Many now write `outputs/canonical/modalities_snapshot/` after relocation from historical scratch locations. Others write elsewhere under `outputs/canonical/` or beside their source; representation builders also write data/NPZ files or accept an output argument. The current SRM producer accepts `--output` for a separately reviewed candidate.

Many scripts call `serum_heldout_corrected.fitpred`; signature/score builders share helpers and cached fold targets; analyses such as `readable_vs_relevant.py` and `tmt_synaptic_set_test.py` read earlier assay results. Each analysis's dependencies include its imported helpers, raw data, caches and stored results.

The cross-platform SRM/TMT agreement producer remains in [crosstissue](../crosstissue/srm_vs_tmt_agreement.py) with a scratch destination, while the manuscript reads a separate canonical snapshot. Raw and sex-adjusted serum-scan variants have explicit filename suffixes. Files in [superseded/](superseded/) preserve older analysis versions.

The listed artifacts, external assay data and cached predictions are stored in the local research workspace. The manuscript provenance records are `docs/manuscript/number_sources.json`, `number_collisions_resolved.json` and `number_ledger.json`, interpreted with the Word master and `docs/MASTER-INFO.md`. Re-running a producer can replace an estimate cited by those records.

## Execution

For an approved producer, run from `/host/milan/tank/Joon/proj_ml_snrna`, because several output paths are repository-relative. Some input paths are hard-coded to the local workspace and ROSMAP data mount. The project interpreter command is:

```text
/home/bic/joonh/.local/bin/uv run --no-sync --quiet /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python <approved-producer.py> <approved-arguments>
```

Preserve the selected analysis's scale, preprocessing, target, donor roles, fold/seed aggregation and null/test definitions.
