# cohort_inference: how to add a new method

This directory contains statistical inference methods that operate on the
continuous all-516 cohort with raw cogn + pathology + per-(subject, CT, gene)
pseudobulk. Each method emits per-(CT, gene) effect tables for downstream
cross-method consensus.

## To add a new method

1. **Implement the helper** at `src/analysis/cohort_inference/<method>.py` with
   a top-level `fit_<method>(...)` function returning a DataFrame with columns:
   `cell_type, gene, effect_size, effect_sign, p, q_storey, q_per_ct_bh`.
2. **Add 3 tests** at `tests/unit/analysis/cohort_inference/test_<method>.py`:
   synthetic effect recovery, null distribution, NaN handling.
3. **Wrap with stability** in the run-driver: `from src.analysis.cohort_inference.stability import with_stability`
   then `wrapped = with_stability(fit_<method>, n_bootstrap=100, q_threshold=0.10)`.
4. **Add a method case** to `scripts/resdec_mhe/resilience_ops/run_cohort_inference.py`
   (the unified driver).
5. **Update consensus dispatch**: add `(model_target, '<method>')` entry to
   `EFFECT_STATISTIC_DISPATCH` in `run_per_method_perm_null.py` if the method
   emits attribution-style effects.

## Method signature contract

- Inputs: `(pseudobulk_array: np.ndarray[n_subj, n_ct, n_gene], cohort_df: pd.DataFrame, **method_kwargs)`.
- `cohort_df` has columns: `ROSMAP_IndividualID, cogn_global, gpath, age_death, msex, educ, apoe_genotype`.
- Output: DataFrame with at minimum `cell_type, gene, effect_size, effect_sign, p, q_storey, q_per_ct_bh`.
- Wrapping with `with_stability(fit_<method>, ...)` produces `{"main": ..., "stability": ...}` where stability has `cell_type, gene, selection_freq`.
