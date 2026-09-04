"""Does inherited AD risk reach the resilience residual in ROSMAP, or stop at the pathology?

THE QUESTION AND WHY IT DECIDES THE TRANSLATIONAL ARGUMENT. If the blood and brain signals this
project reports are downstream of genetic AD risk, they report risk, which many cheaper instruments
already do. If they are independent of it, they report something risk does not carry, and that is
the claim worth making. PsychAD answered this once (EXP-344): an AD polygenic score reached the
residual at +0.0671 (p 0.0726, n 717) and APOE e4 dosage at +0.0383 (p 0.2921, n 758), while both
reached about +0.20 against the clinical dementia rating itself. ROSMAP is the replication, and at
more donors than PsychAD had.

WHAT THE RESIDUAL ALREADY REMOVES, said plainly because it is what makes the result readable. The
target is cognition minus what that donor's measured neuropathology predicts, and the design holds
global AD pathology among its axes. So an APOE effect that runs entirely through plaques and tangles
is removed BY CONSTRUCTION. The arm asks whether anything is left over: whether APOE moves cognition
by a route the autopsy does not measure. A near-zero answer is therefore informative about the
residual's independence and is not a claim that APOE does not matter for Alzheimer's disease.

TWO POSITIVE CONTROLS THAT MUST PASS, on the same donors, or the near-zero means nothing.
  * APOE e4 dosage against `cogn_global` itself, which is PsychAD's own comparator at about +0.20.
  * APOE e4 dosage against `gpath`, global AD pathology, which is where the effect is expected.
If either fails, the genotype column is not carrying APOE and no null from it is readable.

E2 IS RUN AS ITS OWN DOSAGE, not folded into a single risk axis. The e2 allele is protective and the
e4 allele is harmful, so a single count loses the direction that a protective allele carries and
could cancel against it.

THE SCORE IS COUNTED FROM THE GENOTYPE STRING, never from a numeric cast. `apoe_genotype` is stored
as a two-digit integer naming the two alleles, so 34 is one e3 and one e4. Casting it to a number
and using it as a dose would make 44 an eleven-fold larger exposure than 34.

RUN: .venv/bin/python -u scripts/connection/modalities/apoe_resilience_arm.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.serum_heldout_corrected import AXES, N_NULL, SEED  # noqa: E402
from src.data.residualization import (  # noqa: E402
    apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators,
)

META = ROOT / "data/metadata_ROSMAP/metadata.csv"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
OUT = ROOT / "outputs/canonical/apoe_resilience_arm.json"
VALID_GENOTYPES = {"22", "23", "24", "33", "34", "44"}


def dosages(raw: pd.Series) -> pd.DataFrame:
    """e2 and e4 allele counts from the two-digit genotype code, refusing anything else."""
    s = raw.dropna().astype(float).astype(int).astype(str).str.zfill(2)
    bad = sorted(set(s) - VALID_GENOTYPES)
    if bad:
        raise RuntimeError(f"apoe_genotype holds {bad}, which are not two-allele codes over "
                           f"{{2,3,4}}. Refusing to count alleles from an unrecognised coding.")
    return pd.DataFrame({"e2": s.str.count("2").astype(float),
                         "e4": s.str.count("4").astype(float)}, index=s.index)


def arm(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, label: str) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    a, b = x[ok], y[ok]
    n = int(ok.sum())
    rp = float(stats.pearsonr(a, b)[0])
    rs = float(stats.spearmanr(a, b).statistic)
    draws = np.array([float(stats.spearmanr(rng.permutation(a), b).statistic)
                      for _ in range(N_NULL)])
    return {"what": label, "n": n, "pearson": round(rp, 4), "spearman": round(rs, 4),
            "p_analytic": float(stats.spearmanr(a, b).pvalue),
            "null_mean": round(float(draws.mean()), 4), "null_sd": round(float(draws.std()), 4),
            "p_permutation": round((int((np.abs(draws) >= abs(rs)).sum()) + 1) / (N_NULL + 1), 5),
            "detectable_r_80pct": round(float(np.tanh(
                (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n - 3))), 4)}


def partial(x: np.ndarray, y: np.ndarray, Z: np.ndarray, rng: np.random.Generator,
            label: str) -> dict:
    """The same association with age at death and sex removed from both sides."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(Z).all(1)
    a, b, z = x[ok], y[ok], np.column_stack([np.ones(ok.sum()), Z[ok]])
    ra = a - z @ np.linalg.lstsq(z, a, rcond=None)[0]
    rb = b - z @ np.linalg.lstsq(z, b, rcond=None)[0]
    return arm(ra, rb, rng, label) | {"adjusted_for": ["age_death", "msex"]}


def main() -> None:
    rng = np.random.default_rng(SEED)
    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    coh = {str(s) for s in np.load(CACHE / "residual_target_fold0.npz",
                                   allow_pickle=True)["subject_ids"]}

    dos = dosages(md.set_index("ROSMAP_IndividualID")["apoe_genotype"])
    md = md.set_index("ROSMAP_IndividualID")
    cog = pd.to_numeric(md["cogn_global"], errors="coerce")
    gp = pd.to_numeric(md["gpath"], errors="coerce")
    eligible = sorted(set(dos.index) & set(cog[cog.notna()].index) & set(gp[gp.notna()].index))
    print(f"donors in metadata.csv                       {len(md)}")
    print(f"  with an APOE genotype                      {len(dos)}")
    print(f"  and the deployed criterion, cogn AND gpath {len(eligible)}")
    print(f"  of those, inside the 516 model cohort      {len(set(eligible) & coh)}")

    df = md.loc[eligible].reset_index()
    d2, names = missingness_indicators(
        binarize_axes(df, ["dlbdx", "hspath_typ"], missing="nan"),
        AXES + ["dlbdx_bin", "hspath_typ_bin"], fill=0.0, return_names=True)
    design = AXES + ["dlbdx_bin", "hspath_typ_bin"] + names
    fit = fit_pathology_residual(d2, target="cogn_global", axes=design)
    resid = apply_residual(d2, target="cogn_global", fit=fit)
    tmap = dict(zip(d2["ROSMAP_IndividualID"].astype(str), resid))
    print(f"  residual fitted on all {len(eligible)} of them, {len(design)} design columns; "
          f"pathology explains R2 {fit['r2']:.4f} of cognition" if "r2" in fit else
          f"  residual fitted on all {len(eligible)} donors, {len(design)} design columns")

    e2 = dos.loc[eligible, "e2"].to_numpy(float)
    e4 = dos.loc[eligible, "e4"].to_numpy(float)
    y_res = np.array([tmap[i] for i in eligible])
    y_cog = cog.loc[eligible].to_numpy(float)
    y_gp = gp.loc[eligible].to_numpy(float)
    Z = np.column_stack([pd.to_numeric(md.loc[eligible, "age_death"], errors="coerce"),
                         pd.to_numeric(md.loc[eligible, "msex"], errors="coerce")])

    results = {"all_eligible": {}, "model_cohort_516": {}}
    for tag, keep in (("all_eligible", np.ones(len(eligible), bool)),
                      ("model_cohort_516", np.array([i in coh for i in eligible]))):
        block = results[tag]
        block["n_donors"] = int(keep.sum())
        block["e4_allele_frequency"] = round(float(e4[keep].sum() / (2 * keep.sum())), 4)
        block["e2_allele_frequency"] = round(float(e2[keep].sum() / (2 * keep.sum())), 4)
        block["primary_e4_vs_residual"] = arm(e4[keep], y_res[keep], rng,
                                              "APOE e4 dosage against the resilience residual")
        block["e2_vs_residual"] = arm(e2[keep], y_res[keep], rng,
                                      "APOE e2 dosage against the resilience residual")
        block["positive_control_e4_vs_cognition"] = arm(
            e4[keep], y_cog[keep], rng, "APOE e4 dosage against cogn_global itself")
        block["positive_control_e4_vs_pathology"] = arm(
            e4[keep], y_gp[keep], rng, "APOE e4 dosage against global AD pathology")
        block["e4_vs_residual_adjusted"] = partial(
            e4[keep], y_res[keep], Z[keep], rng,
            "APOE e4 dosage against the residual, age and sex removed")
        for k, v in block.items():
            if isinstance(v, dict):
                print(f"  [{tag}] {v['what']:58s} n {v['n']:4d}  rho {v['spearman']:+.4f}  "
                      f"p {v['p_permutation']:.4f}  detects {v['detectable_r_80pct']:.4f}")

    for tag, block in results.items():
        for control in ("positive_control_e4_vs_cognition", "positive_control_e4_vs_pathology"):
            c = block[control]
            if abs(c["spearman"]) < c["detectable_r_80pct"]:
                print(f"  WARNING [{tag}] {control} reads {c['spearman']:+.4f} against a "
                      f"detectable {c['detectable_r_80pct']:.4f}; a null from these donors is "
                      f"not readable.", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether inherited Alzheimer risk, carried by APOE, reaches the resilience "
                    "residual in ROSMAP, replicating PsychAD's EXP-344 at more donors.",
        "psychad_comparators": {"ad_polygenic_score_vs_residual": 0.0671,
                                "apoe_e4_dosage_vs_residual": 0.0383,
                                "both_against_the_clinical_rating_itself": 0.20,
                                "n_prs": 717, "n_apoe": 758},
        "what_the_residual_removes": "cognition minus what the donor's measured neuropathology "
                                     "predicts, with global AD pathology among the design axes. An "
                                     "APOE effect running entirely through plaques and tangles is "
                                     "removed by construction, so this asks what is left over.",
        "allele_counting": "from the two-digit genotype code as a string, never a numeric cast",
        "residual_construction": {"design_columns": len(design), "axes": design,
                                  "fitted_on": "all eligible donors, one fit"},
        "the_other_half_of_inherited_risk": {
            "arm": "ad_polygenic_resilience_arm.py, RUN 2026-09-03 in the same session",
            "artifact": "outputs/canonical/ad_polygenic_resilience_arm.json",
            "why_it_is_separate": "ROSMAP carries no pre-computed polygenic score, so one was built "
                                  "from Bellenguez's own PGS002280 (PGS Catalog, GRCh37) scored "
                                  "against the tabix-indexed joint WGS. That score carries NO APOE "
                                  "variant, so it and this arm are complements rather than two "
                                  "views of one locus.",
        },
        "arms": results,
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
