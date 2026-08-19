# The ante-mortem connection programme

Design: `docs/plans/2026-08-19-antemortem-connection-design.md`.
Decisions and results: `docs/handoffs/whole-model-goal-decisions.md`, entries D557 to D567.

## Why this directory exists

The project's central weakness is that its molecules are measured post-mortem while its outcome,
cognition, is measured before death. Swapping the input matrix for a blood assay and re-running the
pipeline does not fix that; it produces a parallel arm. Every script here instead gives the
post-mortem brain data a **job the blood cannot do**: target, mediator, instrument's outcome,
discovery instrument, or imputation target.

**These scripts write their outputs into `.scratchpad/`, which is gitignored by design.** The code is
tracked here because it produces registered findings; the outputs are reproducible by re-running it.
Every path resolves through an absolute `ROOT`, so the scripts run from any working directory.

## What produced what

| script | EXP | registered in | finding |
|---|---|---|---|
| `crosstissue/serum_predicts_brain_proteins.py` | EXP-171 | D558, corrected D565 | Ante-mortem serum predicts post-mortem brain protein levels on 195 out-of-cohort donors. **10 of 67 survive BH** (chance 3.4), 7 of 10 synaptic, Fisher odds 9.76, p 0.0026. |
| `crosstissue/serum_tmt_proteome_v2.py` | EXP-176 | D560, D565 | Proteome-wide version, 8,817 TMT proteins. **0 survive BH, and the null is uninformative**: at n=125 across 8,817 tests a protein needs r about 0.38. |
| `crosstissue/tmt_synaptic_set_test.py` | EXP-180 | D565 | Set-level and tail-level synaptic enrichment in the unbiased proteome, against a **detection-matched** null on external KEGG definitions. Null on all three definitions. |
| `crosstissue/srm_vs_tmt_agreement.py` | EXP-181 | D565 | **The measurement that dissolves the apparent non-replication.** SRM and TMT agree about the same protein in the same DLPFC at **median r +0.1653** (62 proteins, 400 donors). Attenuation-adjusted, the TMT values sit where expected (t -0.367, **p 0.7224**). VGF has the second-highest agreement of all 62 (+0.6429). |
| `crosstissue/same_molecule_plasma_brain.py` | EXP-177 | D562 | The same protein in plasma and brain, 41 proteins, 462 donors, with the **1,640 mismatched pairs as the control**. Diagonal 0.0509 vs off-diagonal 0.0454, p 0.146, 0 of 41 at BH. Excludes brain-to-blood leakage as the mechanism. |
| `mediation/mediation_serum_brain_resilience.py` | EXP-172 | D560 | First mediation test. Indirect +0.0055, CI [-0.0066,+0.0262]. Later shown to be **mis-specified**, not merely null. |
| `mediation/readable_vs_relevant.py` | EXP-173 | D561 | Are the brain proteins serum can READ the ones that PREDICT resilience? Measured on **disjoint donor sets**. Largely no: rho +0.0864, p 0.4868. The apparent enrichment is carried entirely by VGF. |
| `mediation/vgf_mediation.py` | EXP-174 | D561 | Re-test with four pre-declared mediators including a negative control. VGF alone gives an indirect **8x** the eight-protein mediator EXP-172 used. |
| `mediation/vgf_mediation_pooled.py` | EXP-175 | D561 | Same test at the full n=444. Indirect +0.0222, CI [+0.0050,+0.0457], about 7 percent mediated, **but neither cohort half is significant alone**. Quote as suggestive, never established. |
| `mediation/vgf_attack.py` | EXP-178 | D564 | Three pre-declared falsification tests on VGF. Not an abundance readout (association *strengthens* to +0.3117 once the panel's global axis is removed), not a residualisation artifact, **but it does read gpath at -0.2929** and so is not the pathology-independent signal the serum arms are. |
| `pathways/metabolon_pathways_v2.py` | EXP-182 | D566 | Serum pathway analysis, corrected for the permutation-floor defect. **Six of nine** super-pathways survive, not four tied at a floor. Amino Acid leads; Tryptophan is the top sub-pathway at q 0.0001. |
| `instrument/` (8 scripts) | Build C | D563 | Genotype as an instrument. **Null with a decisive floor**: a perfect instrument at n=405 has MDE 0.244 against a largest real effect of 0.171. A genuine ceiling, not an engineering gap. |
| `discovery/` (6 scripts + `fetch_kegg.sh`) | Build D | D563 | Brain tissue as the discovery instrument. A 3-metabolite KEGG-named serum set beats **all 2000** size-matched random triples, r +0.2598 on 194 out-of-cohort donors, p 0.0010. Its signal is serotonin. |
| `../analysis/connection/build_e_*.py` | Build E | D563 | Blood as an imputation source. **Serum used directly beats the measured brain ceiling** (0.4015 vs 0.1939, Williams p 0.0155). Recovery fraction is unresolved, ratio CI [-0.538,+1.501]. |

## Two defects these scripts were corrected for, and the signature to watch

**The permutation floor.** With `N_NULL=200` a permuted p cannot fall below 1/201 = 0.004975. Proteins
or pathways tied at that value have their BH hit count set by the resolution limit rather than by how
they rank. This corrupted both EXP-171 (8 hits, really 10) and EXP-151 (four tied pathways, really six
surviving). **A tie at 1/(N+1) is the signature.** The fix is an analytic Pearson p, valid here because
the prediction is fixed with respect to the held-out donors.

**Cross-assay disagreement.** Two mass-spec assays of the same brain protein agree at median r +0.1653.
Any comparison across assays must carry that attenuation, or a real effect will read as a failed
replication. See `crosstissue/srm_vs_tmt_agreement.py`.

## Standing rules inherited by anything added here

1. Check the scale per dataset. Metabolon is raw and needs a log; SRM is already log-scale; TMT is
   linear and needs a log. Never infer scale from the assay family.
2. **No absolute variance filter on TMT.** It drops proteins detected in 100 percent of donors that
   fail only on reporter-ion ratio compression, and destroys the signal monotonically.
3. Impute from training donors only, fold-wise where predictions are out-of-fold.
4. Never stratify by a variable measured at the same time as the target's outcome.
5. Effect size beside every p, n beside every number, and a floor beside every null.
