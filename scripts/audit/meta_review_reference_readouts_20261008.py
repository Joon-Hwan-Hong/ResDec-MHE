"""Reference scales for three existing manuscript claims, from saved predictions and metadata only.

No model is fitted and no tabular-base prediction of any kind is read. Each readout puts a
non-molecular reference predictor through exactly the estimator, donors and resampling of the
claim it scales.

1. SEA-AD staging reference. Per region, on the donors that region's five frozen ROSMAP models
   score (finite harmonized last-visit composite), Spearman of negated Braak stage, negated CERAD
   score and negated ADNC with the composite, a 2,000-resample donor bootstrap (seed 42, one
   index matrix per region shared by every reading), and the paired difference
   (mean of the five per-model Spearmans minus the staging Spearman) on those same resamples.
2. PsychAD demographic reference. On the 762 scored donors and the two outcomes of
   meta_review_psychad_specificity_20261008.py, Spearman of negated age at death and the
   point-biserial (Pearson) correlation of sex with each outcome, with that script's bootstrap
   convention (2,000 resamples, generator seeded 20261008, a fresh index draw per reading,
   percentile 2.5/97.5).
3. Earlier-cognition partial correlation reference. The producer
   scripts/connection/temporal/brain_signal_in_time.py (artifact
   outputs/canonical/brain_signal_in_time.json) is reproduced through its own functions, then
   its within-fold, Fisher-z-aggregated partial correlation of a donor score with the composite
   at a lag bin, holding the death composite fixed, is computed with negated gpath and negated
   age at death in place of the nested tissue prediction, on the same donors, visits, bins and
   folds.

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
         scripts/audit/meta_review_reference_readouts_20261008.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs/canonical/meta_review_20261008/reference_readouts"
OUT_JSON = OUT_DIR / "reference_readouts.json"
OUT_MD = OUT_DIR / "REPORT.md"

# --- readout 1 --------------------------------------------------------------------------------
SEAAD_PRED = ROOT / "outputs/replication/seaad/whole_model/composite_predictions"
SEAAD_REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
SEAAD_DONOR_XLSX = Path("/host/milan/tank/Joon/__datasets/SEA-AD/metadata/portal/"
                        "sea-ad_cohort_donor_metadata_072524.xlsx")
SEAAD_SHEET = "SEA-AD_Cohort_Metadata"   # the sheet src/data/cohorts/seaad.py reads
N_FOLD_MODELS = 5
SEAAD_B, SEAAD_SEED = 2000, 42
# Ordinal levels in their neuropathological order (higher = more burden). Each is negated before
# correlation so that, like the composite, higher means better.
STAGING = {
    "braak": {"column": "Braak",
              "levels": {"Braak 0": 0, "Braak I": 1, "Braak II": 2, "Braak III": 3,
                         "Braak IV": 4, "Braak V": 5, "Braak VI": 6}},
    "cerad": {"column": "CERAD score",
              "levels": {"Absent": 0, "Sparse": 1, "Moderate": 2, "Frequent": 3}},
    "adnc": {"column": "Overall AD neuropathological Change",
             "levels": {"Not AD": 0, "Low": 1, "Intermediate": 2, "High": 3}},
}

# --- readout 2 --------------------------------------------------------------------------------
PSY_TARGETS = ROOT / "outputs/canonical/psychad_repair_20261007/targets/external_targets.npz"
PSY_CONTRACT = ROOT / "outputs/canonical/psychad_repair_20261007/targets/target_contract.json"
PSY_SPEC = ROOT / "outputs/canonical/meta_review_20261008/psychad_specificity.json"
PSY_SPEC_SCRIPT = ROOT / "scripts/audit/meta_review_psychad_specificity_20261008.py"
# The target contract's identity.metadata_sha256 names this file: it is the source of the CDR,
# Braak and CERAD behind both outcomes, so age and sex are read from the same rows.
PSY_META = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata/NPS-AD_individual_metadata.csv")
PSY_B, PSY_SEED = 2000, 20261008
PSY_TOP_AGE = "90+"
PSY_SEX = {"male": 1.0, "female": 0.0}

# --- readout 3 --------------------------------------------------------------------------------
TIME_SCRIPT = ROOT / "scripts/connection/temporal/brain_signal_in_time.py"
TIME_JSON = ROOT / "outputs/canonical/brain_signal_in_time.json"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def rho(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(a, b).statistic)


def q95(v: np.ndarray) -> dict:
    ok = np.isfinite(v)
    return {"ci95": [float(np.quantile(v[ok], 0.025)), float(np.quantile(v[ok], 0.975))],
            "n_draws_finite": int(ok.sum()), "n_draws": int(v.size)}


# ============================== readout 1: SEA-AD staging =======================================
def seaad_staging(inputs: dict) -> dict:
    dm = pd.read_excel(SEAAD_DONOR_XLSX, sheet_name=SEAAD_SHEET).set_index("Donor ID")
    dm.index = dm.index.astype(str)
    inputs[rel(SEAAD_DONOR_XLSX)] = sha(SEAAD_DONOR_XLSX)
    coded = {}
    for name, spec in STAGING.items():
        raw = dm[spec["column"]]
        unknown = sorted({str(x) for x in raw.dropna().unique()} - set(spec["levels"]))
        if unknown:
            raise RuntimeError(f"{spec['column']!r} carries levels outside the coding: {unknown}")
        coded[name] = raw.map(spec["levels"]).astype(float)

    out = {"definition": {
        "outcome": "y_true stored in each region's predictions_fold{0..4}.npz (harmonized last-visit "
                   "cognitive composite, higher = better); donors with a finite y_true",
        "five_model_value": "mean over the five frozen ROSMAP fold models of Spearman(y_pred, y_true)",
        "staging_source": {k: {"file": str(SEAAD_DONOR_XLSX), "sheet": SEAAD_SHEET,
                               "column": v["column"], "coding": v["levels"],
                               "direction": "coded higher = more pathology, then NEGATED so "
                                            "higher = less pathology, matching the composite"}
                           for k, v in STAGING.items()},
        "bootstrap": {"resamples": SEAAD_B, "seed": SEAAD_SEED,
                      "scheme": "np.random.default_rng(42) per region, one (2000 x n) donor index "
                                "matrix per region shared by the five models and every staging "
                                "measure; percentile 2.5/97.5; draws with an undefined Spearman "
                                "(constant resampled vector) are dropped and counted"},
        "paired_difference": "per resample: mean of the five per-model Spearmans minus the staging "
                             "Spearman, on the same donor indices"},
        "regions": {}}
    for region in SEAAD_REGIONS:
        files = [SEAAD_PRED / region / f"predictions_fold{f}.npz" for f in range(N_FOLD_MODELS)]
        zs = [np.load(p, allow_pickle=True) for p in files]
        for p in files:
            inputs[rel(p)] = sha(p)
        ids = zs[0]["subject_ids"].astype(str)
        y = np.asarray(zs[0]["y_true"], float)
        for z in zs[1:]:
            if not ((z["subject_ids"].astype(str) == ids).all()
                    and np.array_equal(np.asarray(z["y_true"], float), y, equal_nan=True)):
                raise RuntimeError(f"{region}: fold models disagree on donors or y_true")
        ok = np.isfinite(y)
        ids, y = ids[ok], y[ok]
        P = np.stack([np.asarray(z["y_pred"], float)[ok] for z in zs])
        missing = sorted(set(ids) - set(dm.index))
        if missing:
            raise RuntimeError(f"{region}: {len(missing)} scored donor(s) absent from the donor "
                               f"workbook, first {missing[0]}")
        S = {k: -v.reindex(ids).to_numpy(float) for k, v in coded.items()}
        n = len(ids)
        per_model = [rho(P[m], y) for m in range(N_FOLD_MODELS)]
        five = float(np.mean(per_model))

        rng = np.random.default_rng(SEAAD_SEED)
        idx = rng.integers(0, n, size=(SEAAD_B, n))
        b_five = np.array([np.mean([rho(P[m][i], y[i]) for m in range(N_FOLD_MODELS)])
                           for i in idx])
        reg = {"n_scored_donors": n,
               "n_rows_in_predictions": int(ok.size),
               "per_model_spearman": per_model,
               "five_model_mean_spearman": five,
               "five_model_mean_spearman_boot": q95(b_five),
               "staging": {}}
        for k, s in S.items():
            finite = int(np.isfinite(s).sum())
            if finite != n:
                raise RuntimeError(f"{region}: {k} is missing for {n - finite} scored donors")
            point = rho(s, y)
            b_s = np.array([rho(s[i], y[i]) for i in idx])
            reg["staging"][k] = {
                "spearman_negated_vs_outcome": point,
                "boot": q95(b_s),
                "n": n,
                "level_counts": {str(int(-v)): int(c) for v, c in
                                 zip(*np.unique(s, return_counts=True))},
                "paired_difference_five_model_minus_staging": five - point,
                "paired_difference_boot": q95(b_five - b_s),
            }
        out["regions"][region] = reg
        print(f"[seaad] {region} n {n} five-model {five:+.4f} "
              + " ".join(f"{k} {v['spearman_negated_vs_outcome']:+.4f} "
                         f"diff {v['paired_difference_five_model_minus_staging']:+.4f} "
                         f"{[round(x, 4) for x in v['paired_difference_boot']['ci95']]}"
                         for k, v in reg["staging"].items()))
    return out


# ============================== readout 2: PsychAD demographics =================================
def psychad_demographics(inputs: dict) -> dict:
    for p in (PSY_TARGETS, PSY_CONTRACT, PSY_SPEC, PSY_SPEC_SCRIPT, PSY_META):
        inputs[rel(p)] = sha(p)
    contract = json.loads(PSY_CONTRACT.read_text())
    if contract["identity"]["metadata_sha256"] != sha(PSY_META):
        raise RuntimeError("PsychAD target contract names a different metadata file than "
                           f"{PSY_META.name}; age and sex would come from other rows")
    t = np.load(PSY_TARGETS, allow_pickle=True)
    ids = t["val_subject_ids"].astype(str)
    if len(ids) != 762 or list(ids) != contract["identity"]["donor_ids"]:
        raise RuntimeError("PsychAD donor roster differs from the target contract")
    outcomes = {"raw_negative_cdr": np.asarray(t["raw"], float),
                "adjusted_negative_cdr": np.asarray(t["copath"], float)}

    # Reproduce the stored staging references so the donor alignment is the specificity script's.
    spec = json.loads(PSY_SPEC.read_text())["scale_reference"]
    repro = {}
    for o, y in outcomes.items():
        for s in ("braak", "cerad"):
            key = f"{o}__vs__negative_{s}"
            mine = rho(-np.asarray(t[s], float), y)
            if abs(mine - spec[key]["spearman"]) > 1e-12:
                raise RuntimeError(f"cannot reproduce stored {key}: {mine} vs {spec[key]['spearman']}")
            repro[key] = {"stored": spec[key]["spearman"], "recomputed": mine}

    meta = pd.read_csv(PSY_META, low_memory=False)
    if meta["individualID"].duplicated().any():
        raise RuntimeError("duplicate individualID in PsychAD individual metadata")
    meta = meta.set_index("individualID").reindex(ids)
    age_txt = meta["ageDeath"].astype(str)
    units = set(meta["ageDeathUnits"].astype(str))
    if units != {"years"}:
        raise RuntimeError(f"ageDeathUnits not uniformly years: {units}")
    exact = pd.to_numeric(meta["ageDeath"], errors="coerce")
    top = age_txt == PSY_TOP_AGE
    if (exact.isna() & ~top).any():
        raise RuntimeError("ageDeath carries a value that is neither numeric nor '90+'")
    if exact[~top].max() >= 90:
        raise RuntimeError("a numeric ageDeath is 90 or more beside the censored '90+' code")
    # Ranks only: every '90+' donor is older than every numeric donor (max 89) and unordered among
    # themselves, so they share the top rank. The value 90 carries no spacing into a Spearman.
    age_rank = exact.fillna(90.0).to_numpy(float)
    sex = meta["sex"].map(PSY_SEX).to_numpy(float)
    if not np.isfinite(sex).all():
        raise RuntimeError(f"sex outside {PSY_SEX}: {sorted(set(meta['sex'].astype(str)))}")

    rng = np.random.default_rng(PSY_SEED)

    def reading(fn, a, b):
        n = len(a)
        idx = rng.integers(0, n, size=(PSY_B, n))
        vals = np.array([fn(a[i], b[i]) for i in idx])
        return {"estimate": fn(a, b), "boot": q95(vals), "n": int(n)}

    pear = lambda a, b: float(pearsonr(a, b).statistic)  # noqa: E731
    res = {}
    for o, y in outcomes.items():
        res[f"negative_age_at_death__vs__{o}__spearman"] = reading(rho, -age_rank, y)
        res[f"sex_male1__vs__{o}__point_biserial_pearson"] = reading(pear, sex, y)
    sens = {}
    m = ~top.to_numpy()
    for o, y in outcomes.items():
        sens[f"negative_age_at_death__vs__{o}__spearman_exact_age_only"] = reading(
            rho, -exact.to_numpy(float)[m], y[m])
    for k, v in {**res, **sens}.items():
        print(f"[psychad] {k} {v['estimate']:+.4f} {[round(x, 4) for x in v['boot']['ci95']]} n {v['n']}")
    return {"definition": {
        "donors": "the 762 val_subject_ids of external_targets.npz, identical to the target "
                  "contract roster and to psychad_specificity.json",
        "outcomes": {"raw_negative_cdr": "external_targets.npz 'raw' (negated CDR)",
                     "adjusted_negative_cdr": "external_targets.npz 'copath' (negated CDR minus its "
                                              "LinearRegression on numeric Braak and CERAD)"},
        "age_source": {"file": str(PSY_META), "column": "ageDeath", "units": "years",
                       "coding": "numeric ages as given (49-89); '90+' (censored) assigned the tied "
                                 "top rank; NEGATED so higher = younger",
                       "n_censored_90_plus": int(top.sum())},
        "sex_source": {"file": str(PSY_META), "column": "sex", "coding": PSY_SEX,
                       "counts": {k: int((meta["sex"] == k).sum()) for k in PSY_SEX}},
        "metadata_identity": "sha256 equals target_contract.json identity.metadata_sha256",
        "bootstrap": {"resamples": PSY_B, "seed": PSY_SEED,
                      "scheme": "one np.random.default_rng(20261008) drawn sequentially, a fresh "
                                "(2000 x n) index matrix per reading, percentile 2.5/97.5, as in "
                                "meta_review_psychad_specificity_20261008.py; the draws are not the "
                                "same index matrices that script drew"}},
        "staging_reference_reproduced": repro,
        "readings": res,
        "sensitivity_exact_numeric_age_only": sens}


# ============================== readout 3: earlier cognition ====================================
def earlier_cognition(inputs: dict) -> dict:
    sys.path.insert(0, str(ROOT))
    from scripts.connection.temporal import brain_signal_in_time as bst  # producer, no write on import

    for p in (TIME_SCRIPT, TIME_JSON, bst.META, bst.LONG, bst.CLIN):
        inputs[rel(p)] = sha(p)
    for seed in bst.SEEDS:
        for f in range(bst.N_FOLDS):
            p = bst.NESTED / seed / f"fold{f}" / "val_predictions_best.npz"
            inputs[rel(p)] = sha(p)
    stored = json.loads(TIME_JSON.read_text())

    md = pd.read_csv(bst.META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    death_cog = pd.to_numeric(md["cogn_global"], errors="coerce")
    pred, fold = bst.oof_predictions()
    donors = set(pred)
    vis = bst.visits(donors)
    if len(donors) != stored["n_donors_with_a_prediction"] or len(vis) != stored["n_visits"]:
        raise RuntimeError(f"donors {len(donors)} / visits {len(vis)} differ from the stored "
                           f"{stored['n_donors_with_a_prediction']} / {stored['n_visits']}")
    ids_all = sorted(donors)
    gpath = pd.to_numeric(md.loc[ids_all, "gpath"], errors="coerce")
    age = pd.to_numeric(md.loc[ids_all, "age_death"], errors="coerce")
    if gpath.isna().any() or age.isna().any():
        raise RuntimeError(f"gpath missing {int(gpath.isna().sum())}, age_death missing "
                           f"{int(age.isna().sum())} of {len(ids_all)}; same-donor reading impossible")
    scores = {"tissue_nested_prediction": pred,
              "negative_gpath": {i: -float(gpath[i]) for i in ids_all},
              "negative_age_at_death": {i: -float(age[i]) for i in ids_all}}

    bins = []
    for (lo, hi), srow in zip(bst.BINS, stored["bins"]):
        if srow["years_before_death"] != [lo, hi]:
            raise RuntimeError(f"stored bin order differs at {[lo, hi]}")
        pick = bst.bin_pick(vis, lo, hi)
        ids_b = pick["ID"].tolist()
        y = pick["composite"].to_numpy(float)
        f = np.array([fold[i] for i in ids_b])
        yd = death_cog.loc[ids_b].to_numpy(float)
        row = {"years_before_death": [lo, hi], "n_donors": len(ids_b),
               "median_lag": round(float(pick["lag"].median()), 2), "predictors": {}}
        for name, sc in scores.items():
            x = np.array([sc[i] for i in ids_b])
            d = bst.partial_r_detail(x, y, yd, f)
            r_raw, _ = bst.fold_scored(x, y, f)
            row["predictors"][name] = {"partial_r_holding_death_composite": d["r"],
                                       "ci95_fisher_z": d["ci95"], "n_per_fold": d["n_per_fold"],
                                       "raw_r_vs_composite_at_lag": r_raw}
        t = row["predictors"]["tissue_nested_prediction"]
        if (len(ids_b) != srow["n_donors"]
                or round(t["partial_r_holding_death_composite"], 4)
                != srow["partial_r_holding_the_death_composite_fixed"]
                or t["n_per_fold"] != srow["partial_r_interval"]["n_per_fold"]
                or round(t["raw_r_vs_composite_at_lag"], 4)
                != srow["r_prediction_vs_composite_at_this_lag"]):
            raise RuntimeError(f"cannot reproduce stored bin {[lo, hi]}: {t} vs stored")
        row["stored_tissue_partial"] = srow["partial_r_holding_the_death_composite_fixed"]
        row["stored_tissue_raw_r"] = srow["r_prediction_vs_composite_at_this_lag"]
        bins.append(row)
        print(f"[earlier] {lo:>4.1f}-{hi:<4.1f} n {len(ids_b):3d} "
              + " ".join(f"{k} {v['partial_r_holding_death_composite']:+.4f}"
                         for k, v in row["predictors"].items()))
    return {"definition": {
        "producer": rel(TIME_SCRIPT), "artifact": rel(TIME_JSON),
        "estimator": "producer's partial_r_detail: within each of the 5 model folds, residualize the "
                     "score and the composite at the lag-bin visit on [1, composite at death], "
                     "Pearson of the residuals, mean Fisher z over folds; CI from "
                     "sqrt(sum_f 1/(n_f-4))/F",
        "visits_and_bins": "producer's visits() and bin_pick(): dataset_810_long cogn_global, lag = "
                           "age_death - age_at_visit, the visit nearest each bin centre from inside "
                           "the bin, bins " + str(bst.BINS),
        "death_composite": "cogn_global in data/metadata_ROSMAP/metadata.csv",
        "folds": "each donor's held-out fold in outputs/audit_nested_v2 (identical for seeds 21 and 42)",
        "predictors": {
            "tissue_nested_prediction": "outputs/audit_nested_v2 val_predictions_best.npz, mean of "
                                        "seeds 21 and 42 (the stored artifact's score)",
            "negative_gpath": "-gpath from data/metadata_ROSMAP/metadata.csv (global AD pathology "
                              "at death; negated so higher = less pathology)",
            "negative_age_at_death": "-age_death from data/metadata_ROSMAP/metadata.csv"},
        "reproduction": "tissue n, n_per_fold, raw r and partial r match the stored artifact to its "
                        "4-decimal rounding in every bin (asserted)",
        "n_donors": len(donors), "n_visits": int(len(vis))},
        "bins": bins}


# ============================== report ==========================================================
def f4(v: float) -> str:
    return f"{v:+.4f}"


def ci(d: dict) -> str:
    return f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"


def report_md(res: dict) -> str:
    L = ["# Reference readouts for three manuscript claims (2026-10-08)", "",
         f"Producer: `{res['provenance']['script']}`. Created {res['provenance']['created_utc']}. "
         "No model fitting and no tabular-base prediction was read.", "",
         "## 1. SEA-AD per-region staging reference", "",
         "Outcome: harmonized last-visit composite (`y_true` in each region's prediction files), "
         "donors with a finite outcome. Staging from "
         f"`{SEAAD_DONOR_XLSX}` sheet `{SEAAD_SHEET}`: Braak (`Braak`, 0-VI to 0-6), CERAD "
         "(`CERAD score`, Absent/Sparse/Moderate/Frequent to 0-3), ADNC "
         "(`Overall AD neuropathological Change`, Not AD/Low/Intermediate/High to 0-3), each "
         "negated. Five-model value = mean of the five per-model Spearmans. Bootstrap 2,000 donor "
         "resamples, seed 42, one index matrix per region shared by every reading; difference = "
         "five-model minus staging on the same resamples.", "",
         "| Region | n | Five-model ρ [95%] | −Braak ρ [95%] | diff [95%] | −CERAD ρ [95%] | diff [95%] "
         "| −ADNC ρ [95%] | diff [95%] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r, d in res["seaad_staging"]["regions"].items():
        cells = [r, str(d["n_scored_donors"]),
                 f"{f4(d['five_model_mean_spearman'])} {ci(d['five_model_mean_spearman_boot'])}"]
        for k in ("braak", "cerad", "adnc"):
            s = d["staging"][k]
            cells += [f"{f4(s['spearman_negated_vs_outcome'])} {ci(s['boot'])}",
                      f"{f4(s['paired_difference_five_model_minus_staging'])} "
                      f"{ci(s['paired_difference_boot'])}"]
        L.append("| " + " | ".join(cells) + " |")
    drops = {(r, k): v["boot"]["n_draws"] - v["boot"]["n_draws_finite"]
             for r, d in res["seaad_staging"]["regions"].items() for k, v in d["staging"].items()}
    L += ["", "Undefined bootstrap draws dropped: "
          + (", ".join(f"{r} {k} {n}" for (r, k), n in drops.items() if n) or "none"), ""]

    p = res["psychad_demographics"]
    L += ["## 2. PsychAD demographic reference", "",
          f"762 donors of `{rel(PSY_TARGETS)}`. Age and sex from `{PSY_META}` (its sha256 is the "
          "target contract's `metadata_sha256`). Age: `ageDeath` years, negated; "
          f"{p['definition']['age_source']['n_censored_90_plus']} donors coded `90+` share the "
          "top rank. Sex: male 1, female 0 "
          f"({p['definition']['sex_source']['counts']}). Bootstrap 2,000 resamples, generator "
          "seeded 20261008, fresh draw per reading, percentile interval.", "",
          "Stored staging references reproduced exactly: "
          + ", ".join(f"{k} {v['recomputed']:.4f}" for k, v in p["staging_reference_reproduced"].items()),
          "", "| Reading | Estimate | 95% | n |", "|---|---|---|---|"]
    for k, v in {**p["readings"], **p["sensitivity_exact_numeric_age_only"]}.items():
        L.append(f"| {k} | {f4(v['estimate'])} | {ci(v['boot'])} | {v['n']} |")

    e = res["earlier_cognition"]
    L += ["", "## 3. Earlier-cognition partial correlation reference", "",
          f"Producer `{e['definition']['producer']}`, artifact `{e['definition']['artifact']}`; "
          f"{e['definition']['n_donors']} donors, {e['definition']['n_visits']} visits. Tissue values "
          "reproduced from the producer's own functions and asserted equal to the stored artifact. "
          "Partial r holds the death composite fixed, within fold, Fisher-z mean; interval is the "
          "producer's Fisher-z form. Same donors, visits, bins and folds for all three predictors.",
          "", "| Bin (y) | n | Tissue partial [95%] | −gpath partial [95%] | −age partial [95%] |",
          "|---|---|---|---|---|"]
    for b in e["bins"]:
        cells = [f"{b['years_before_death'][0]:g}-{b['years_before_death'][1]:g}", str(b["n_donors"])]
        for k in ("tissue_nested_prediction", "negative_gpath", "negative_age_at_death"):
            v = b["predictors"][k]
            cells.append(f"{f4(v['partial_r_holding_death_composite'])} "
                         f"[{v['ci95_fisher_z'][0]:+.4f}, {v['ci95_fisher_z'][1]:+.4f}]")
        L.append("| " + " | ".join(cells) + " |")
    L += ["", "Raw within-fold r with the composite at the lag visit:", "",
          "| Bin (y) | Tissue | −gpath | −age |", "|---|---|---|---|"]
    for b in e["bins"]:
        L.append(f"| {b['years_before_death'][0]:g}-{b['years_before_death'][1]:g} | "
                 + " | ".join(f4(b["predictors"][k]["raw_r_vs_composite_at_lag"])
                              for k in ("tissue_nested_prediction", "negative_gpath",
                                        "negative_age_at_death")) + " |")
    L += ["", "## Inputs (sha256)", ""]
    L += [f"- `{k}` {v}" for k, v in sorted(res["provenance"]["inputs"].items())]
    return "\n".join(L) + "\n"


def main() -> None:
    inputs: dict[str, str] = {}
    res = {"seaad_staging": seaad_staging(inputs),
           "psychad_demographics": psychad_demographics(inputs),
           "earlier_cognition": earlier_cognition(inputs)}
    res["provenance"] = {"created_utc": datetime.now(timezone.utc).isoformat(),
                         "script": rel(Path(__file__).resolve()),
                         "script_sha256": sha(Path(__file__).resolve()),
                         "inputs": inputs}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=1) + "\n")
    OUT_MD.write_text(report_md(res))
    print(f"[WROTE] {OUT_JSON}\n[WROTE] {OUT_MD}")


if __name__ == "__main__":
    main()
