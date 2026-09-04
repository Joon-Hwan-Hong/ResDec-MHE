"""Can PsychAD carry a cross-disorder specificity test, and what does its target already contain?

WHY THIS RUNS BEFORE THE TRANSPORT. PsychAD is not a third AD cohort. Of the 638 usable donors with
a primary diagnosis only 320 are AD; the rest are 92 controls, 89 dementia with Lewy bodies, 51
schizophrenia, 47 vascular, 30 tauopathy, 5 FTD and 4 PD. That composition is an opportunity and a
hazard at once.

THE OPPORTUNITY. EXP-330 concluded the resilience residual is AD-SHAPED, argued from RADC's own
pathology-adjusted domain slopes. A cohort holding donors whose cognitive impairment has a KNOWN
non-AD cause tests the same claim with a different instrument: a model that reads resilience to
Alzheimer pathology should track the residual in AD donors and fail in schizophrenia donors.

THE HAZARD. The residual is CDR minus what Braak and CERAD predict. A schizophrenia donor is impaired
without AD pathology, so the residual scores them non-resilient for a reason that has nothing to do
with resilience. Pooling every diagnosis into one transport mixes two meanings and a null would be
uninterpretable.

WHAT THIS DECIDES, and none of it needs snRNA:

  1. IDENTIFIABILITY, first, because a correlation is not estimable inside a group whose target
     barely varies. Per diagnosis this reports the residual's spread, its distinct-value count and
     the effect that group's own n could resolve. **It issues no verdict.** Every diagnosis in a
     brain bank is a partial sample of that disorder, which is the normal condition of the data
     rather than a defect, so each group is reported on its own donors and against its own bound.
  2. THE STUDY CONFOUND. Diagnosis is confounded with the contributing study (all 89 DLBD and 50 of
     51 SCZ come from NPS-AD), so every contrast is also computed WITHIN NPS-AD alone.
  3. WHAT DIFFERENCE IS DETECTABLE. A specificity test is a question about the DIFFERENCE between two
     correlations, and "significant here, not there" is not an answer to it. This reports the
     difference in Fisher z that each contrast could resolve at 80 percent power, so an
     underpowered contrast is known to be underpowered before it is run rather than after.
  4. WHAT THE TARGET ALREADY CARRIES. AD polygenic risk (Bellenguez, 717 donors) and APOE (758)
     against the residual. If genetic AD risk predicts the residual, then any later claim that the
     model reads acquired resilience has to clear that first.

RUN: .venv/bin/python -u scripts/audit/psychad_cross_disorder_prerequisites.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

META = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata")
IND = META / "NPS-AD_individual_metadata.csv"
NEURO = META / "NPS-AD_neuropathology_and_diagnosis_metadata.csv"
OUT = ROOT / "outputs/canonical/psychad_cross_disorder_prerequisites.json"

SENTINEL = "missing|unknown"
CERAD = {"None/No AD/C0": 0, "Sparse/Possible/C1": 1,
         "Moderate/Probable/C2": 2, "Frequent/Definite/C3": 3}
BRAAK = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def scored(frame: pd.DataFrame, col: str) -> pd.Series:
    return (frame[col].notna()
            & ~frame[col].astype(str).str.contains(SENTINEL, case=False, na=False))


def detectable_r(n: int) -> float:
    return float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n - 3)))


def detectable_z_difference(n1: int, n2: int) -> float:
    """Difference in Fisher z two groups could resolve at 80 percent power.

    This is the quantity a specificity claim rests on. Reporting it beside the contrast is what
    stops "the arm reached significance and the control did not" from being offered as a test of
    the difference between them.
    """
    se = np.sqrt(1.0 / (n1 - 3) + 1.0 / (n2 - 3))
    return float((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * se)


def build() -> pd.DataFrame:
    """The 762 usable donors, their residual, diagnosis, study and genetics, on one frame."""
    ind = pd.read_csv(IND, low_memory=False)
    usable = ind["CDR"].notna() & scored(ind, "Braak") & scored(ind, "amyCerad")
    d = ind[usable].copy()
    d["braak_n"] = (d["Braak"].astype(str).str.extract(r"Stage\s+(I{1,3}|IV|V|VI)")[0].map(BRAAK))
    d["cerad_n"] = d["amyCerad"].astype(str).map(CERAD)
    d["cdr_n"] = pd.to_numeric(d["CDR"], errors="coerce")
    d = d[d["braak_n"].notna() & d["cerad_n"].notna() & d["cdr_n"].notna()].copy()

    # The residual, exactly as EXP-337 defined it: CDR minus what Braak and CERAD predict.
    P = d[["braak_n", "cerad_n"]].to_numpy(float)
    y = d["cdr_n"].to_numpy(float)
    fit = LinearRegression().fit(P, y)
    d["residual"] = y - fit.predict(P)
    d["_pathology_r2"] = float(fit.score(P, y))

    neuro = pd.read_csv(NEURO, low_memory=False)
    d = d.merge(neuro, left_on="individualID", right_on="IndividualID", how="left")
    # APOE IS NOT NUMERIC AND to_numeric FAILS SILENTLY. `apoe4Status` holds 'yes'/'no'/'missing or
    # unknown', so coercing it produced all-NaN and the arm vanished from the output without an
    # error. The genotype string is used instead, as an e4 ALLELE DOSAGE, which is the more
    # informative encoding anyway.
    geno = d["apoeGenotype"].astype(str)
    dose = geno.str.count("4").where(geno.str.fullmatch(r"[2-4]{2}"), np.nan)
    d["apoe4_dose"] = pd.to_numeric(dose, errors="coerce")
    if d["apoe4_dose"].notna().sum() < 400:
        raise RuntimeError(f"only {int(d['apoe4_dose'].notna().sum())} donors got an APOE e4 dosage "
                           f"from {geno.value_counts().head(6).to_dict()}; the encoding changed")
    return d


def group_table(d: pd.DataFrame, by: str) -> dict:
    """Per group, on its own donors: spread, distinct values, and what its n resolves."""
    out = {}
    for g, sub in d.groupby(by):
        r = sub["residual"].to_numpy(float)
        out[str(g)] = {
            "n": int(len(sub)),
            "residual_mean": round(float(r.mean()), 4),
            "residual_sd": round(float(r.std()), 4),
            "residual_range": [round(float(r.min()), 3), round(float(r.max()), 3)],
            "n_distinct_residual_values": int(len(np.unique(np.round(r, 6)))),
            "cdr_mean": round(float(sub["cdr_n"].mean()), 3),
            "braak_mean": round(float(sub["braak_n"].mean()), 3),
            # NO BOOLEAN VERDICT. An earlier version stamped `can_carry_a_correlation: no` against
            # an invented n >= 25 and sd > 0.25, which disqualifies a group instead of saying what
            # it can resolve. Partial coverage is the normal condition of a brain bank, not a
            # defect, so every group is reported on its own donors with its own bound and the
            # reader decides. FTD's detectable r of 0.96 is the informative statement; "no" is not.
            "detectable_r_80pct": (round(detectable_r(len(sub)), 4) if len(sub) > 4 else None),
            "resolves_only_effects_at_or_above": (
                round(detectable_r(len(sub)), 4) if len(sub) > 4
                else "n below 5; no correlation is defined"),
        }
    return out


def main() -> None:
    d = build()
    n_all = len(d)
    print(f"usable donors: {n_all}; pathology explains R2 "
          f"{d['_pathology_r2'].iloc[0]:.4f} of CDR")
    print(f"residual over all donors: sd {d['residual'].std():.4f}, "
          f"{len(np.unique(np.round(d['residual'], 6)))} distinct values\n")

    by_dx = group_table(d, "Tier1_crossDis_dx")
    print("PER DIAGNOSIS, all studies pooled:")
    print(f"  {'group':12s} {'n':>4s} {'resid sd':>9s} {'distinct':>9s} {'CDR':>6s} "
          f"{'Braak':>6s} {'resolves >=':>12s}")
    for g, s in sorted(by_dx.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {g:12s} {s['n']:4d} {s['residual_sd']:9.4f} "
              f"{s['n_distinct_residual_values']:9d} {s['cdr_mean']:6.2f} {s['braak_mean']:6.2f} "
              f"{(s['detectable_r_80pct'] or float('nan')):12.4f}")

    nps = d[d["individualMetadataSource"].astype(str) == "NPS-AD"]
    by_dx_nps = group_table(nps, "Tier1_crossDis_dx")
    print(f"\nWITHIN NPS-AD ONLY ({len(nps)} donors), which removes the study confound:")
    for g, s in sorted(by_dx_nps.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {g:12s} {s['n']:4d} sd {s['residual_sd']:.4f}  "
              f"resolves >= {(s['detectable_r_80pct'] or float('nan')):.4f}")

    # What DIFFERENCE could each candidate contrast resolve?
    contrasts = {}
    for pool, table, label in ((d, by_dx, "all_studies"), (nps, by_dx_nps, "nps_ad_only")):
        for other in ("SCZ", "DLBD", "Vascular", "Tauopathy", "CTRL"):
            if "AD" not in table or other not in table:
                continue
            n1, n2 = table["AD"]["n"], table[other]["n"]
            if min(n1, n2) < 5:
                continue
            dz = detectable_z_difference(n1, n2)
            contrasts[f"{label}:AD_vs_{other}"] = {
                "n_ad": n1, "n_other": n2,
                "detectable_fisher_z_difference": round(dz, 4),
                "example_if_AD_reaches_0.40": round(float(np.tanh(np.arctanh(0.40) - dz)), 4),
                "reading": "the other group's correlation must fall BELOW that value before the "
                           "difference is resolvable at 80 percent power",
            }
    # POOLED COMPARATORS. Every single-disorder contrast is too weak to resolve anything but an
    # all-or-nothing specificity, so the non-AD groups are pooled on the property that defines the
    # estimand: cognitive impairment whose primary cause is not Alzheimer pathology. That trades
    # which-disorder resolution for the ability to answer the question at all.
    POOLS = {
        "any_non_AD_disorder": ["DLBD", "SCZ", "Vascular", "Tauopathy", "FTD", "PD"],
        "low_AD_pathology_disorders": ["SCZ", "Vascular", "Tauopathy"],
    }
    for pool_name, members in POOLS.items():
        sub = d[d["Tier1_crossDis_dx"].isin(members)]
        n_ad = int((d["Tier1_crossDis_dx"] == "AD").sum())
        if len(sub) < 5 or n_ad < 5:
            continue
        dz = detectable_z_difference(n_ad, len(sub))
        contrasts[f"pooled:AD_vs_{pool_name}"] = {
            "n_ad": n_ad, "n_other": int(len(sub)), "members": members,
            "other_residual_sd": round(float(sub["residual"].std()), 4),
            "other_braak_mean": round(float(sub["braak_n"].mean()), 3),
            "detectable_fisher_z_difference": round(dz, 4),
            "example_if_AD_reaches_0.40": round(float(np.tanh(np.arctanh(0.40) - dz)), 4),
            "why_pooled": "single-disorder contrasts resolve only an all-or-nothing specificity; "
                          "pooling on 'impairment not primarily driven by AD pathology' trades "
                          "which-disorder resolution for a test that can answer the question",
        }

    print("\nWHAT DIFFERENCE EACH CONTRAST COULD RESOLVE (Fisher z, 80% power):")
    for k, v in contrasts.items():
        print(f"  {k:28s} n {v['n_ad']:4d} vs {v['n_other']:4d}   dz {v['detectable_fisher_z_difference']:.4f}"
              f"   if AD reaches 0.40, the other must fall below "
              f"{v['example_if_AD_reaches_0.40']:+.4f}")

    # What does the target already carry, before any model touches it?
    genetics = {}
    for name, col in (("ad_polygenic_risk_Bellenguez", "prs_scaled_AD_Bellenguez"),
                      ("apoe4_allele_dosage", "apoe4_dose")):
        sub = d[d[col].notna()]
        if len(sub) < 20:
            continue
        rho = stats.spearmanr(sub[col].to_numpy(float), sub["residual"].to_numpy(float))
        genetics[name] = {"n": int(len(sub)), "spearman": round(float(rho.statistic), 4),
                          "p": float(rho.pvalue),
                          "detectable_r_80pct": round(detectable_r(len(sub)), 4)}
        # A control: the same predictor against CDR itself, which it SHOULD track.
        rho_cdr = stats.spearmanr(sub[col].to_numpy(float), sub["cdr_n"].to_numpy(float))
        genetics[name]["against_cdr_itself"] = round(float(rho_cdr.statistic), 4)
    print("\nWHAT THE TARGET ALREADY CARRIES, no snRNA involved:")
    for k, v in genetics.items():
        print(f"  {k:28s} n {v['n']:4d}  vs residual {v['spearman']:+.4f} (p {v['p']:.4g}, "
              f"detects {v['detectable_r_80pct']:.4f})   vs CDR itself {v['against_cdr_itself']:+.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether PsychAD can carry a cross-disorder specificity test of the resilience "
                    "signal, and what its target already contains before any model reads it.",
        "residual": {"definition": "CDR minus what Braak and CERAD predict, as EXP-337 defined it",
                     "n": n_all, "pathology_r2_on_cdr": round(float(d["_pathology_r2"].iloc[0]), 4),
                     "sd": round(float(d["residual"].std()), 4)},
        "identifiability_note": "a correlation is not estimable inside a group whose target "
                                "barely varies, so each group carries its residual spread and the "
                                "effect its own n resolves. NO group is issued a pass/fail verdict: "
                                "a partial sample of a disorder is the normal condition of a brain "
                                "bank, not a defect.",
        "per_diagnosis_all_studies": by_dx,
        "per_diagnosis_nps_ad_only": by_dx_nps,
        "study_confound": "all 89 DLBD, 45 of 47 vascular and 50 of 51 SCZ come from NPS-AD, so "
                          "every cross-disorder contrast is also computed within NPS-AD alone",
        "contrasts": contrasts,
        "why_the_difference_and_not_two_p_values": "a specificity claim is a statement about the "
                                                   "DIFFERENCE between two correlations; 'the arm "
                                                   "reached significance and the control did not' "
                                                   "is not a test of it",
        "what_the_target_already_carries": genetics,
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
