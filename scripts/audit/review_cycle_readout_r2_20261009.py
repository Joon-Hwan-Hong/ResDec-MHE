"""R2: does the transported tissue score rank SEA-AD cognition beyond neuropathological staging?
Pre-registered in outputs/canonical/review_cycle_20261009/readouts/PLAN.md.

Per region, on the donors that region's five frozen ROSMAP fold models score with a finite
harmonized last-visit composite (the donors and outcome of meta_review_reference_readouts_20261008.py
readout 1, whose five-model Spearman and staging Spearmans are reproduced first):

1. Partial Spearman of each model's prediction with the composite holding staging fixed: Pearson
   correlation of the OLS residuals of the ranks of prediction and outcome on [1, ranks of the
   covariates]. Covariate sets: Braak; ADNC; Braak + CERAD + ADNC. Five-model value = mean of the
   five per-model partials. Reference: the same partial for CERAD holding Braak (how much a second
   staging measure adds beyond the first).
2. Spearman of the same predictions with the pipeline's co-pathology-adjusted composite
   (SeaadCohort 'harmonized_composite_copath': the harmonized composite residualized, over every
   workbook donor with a composite, on ADNC plus seven co-pathology axes with indicator-plus-fill),
   with negated Braak against that target as the staging reference and the paired difference.
3. Donor overlap between regions: pairwise shared donors and distinct donors overall.

Bootstrap: 2,000 donor resamples, np.random.default_rng(42) per region, one index matrix per region
shared by every reading, percentile 2.5/97.5; draws with an undefined statistic dropped and
counted. Ranks are recomputed inside each resample. No model is fitted.

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
    scripts/audit/review_cycle_readout_r2_20261009.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.audit import meta_review_reference_readouts_20261008 as ref  # noqa: E402  (no write on import)
from src.data.cohorts.seaad import SeaadCohort  # noqa: E402

CONFIG = ROOT / "configs/cohorts/seaad.yaml"
REF_JSON = ROOT / "outputs/canonical/meta_review_20261008/reference_readouts/reference_readouts.json"
OUT = ROOT / "outputs/canonical/review_cycle_20261009/readouts/r2_seaad_beyond_staging.json"
B, SEED = 2000, 42
COVSETS = {"braak": ("braak",), "adnc": ("adnc",), "braak_cerad_adnc": ("braak", "cerad", "adnc")}


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def partial_spearman(x: np.ndarray, y: np.ndarray, covs: list[np.ndarray]) -> float:
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in covs])
    bx, *_ = np.linalg.lstsq(Z, rx, rcond=None)
    by, *_ = np.linalg.lstsq(Z, ry, rcond=None)
    ex, ey = rx - Z @ bx, ry - Z @ by
    if ex.std() < 1e-12 or ey.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def rho(a, b) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def q95(v) -> dict:
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return {"ci95": [float(np.quantile(v[ok], 0.025)), float(np.quantile(v[ok], 0.975))],
            "n_draws_finite": int(ok.sum()), "n_draws": int(v.size)}


def main() -> None:
    inputs: dict[str, str] = {}
    stored = json.loads(REF_JSON.read_text())["seaad_staging"]["regions"]
    inputs[ref.rel(REF_JSON)] = sha(REF_JSON)
    dm = pd.read_excel(ref.SEAAD_DONOR_XLSX, sheet_name=ref.SEAAD_SHEET).set_index("Donor ID")
    dm.index = dm.index.astype(str)
    inputs[ref.rel(ref.SEAAD_DONOR_XLSX)] = sha(ref.SEAAD_DONOR_XLSX)
    coded = {k: dm[s["column"]].map(s["levels"]).astype(float) for k, s in ref.STAGING.items()}

    out = {"definition": {
        "donors_and_outcome": "each region's predictions_fold{0..4}.npz under "
                              "outputs/replication/seaad/whole_model/composite_predictions, donors with "
                              "finite y_true (harmonized last-visit composite, higher = better)",
        "partial_spearman": "Pearson of OLS residuals of rank(prediction) and rank(outcome) on "
                            "[1, rank(covariates)]; five-model value = mean of five per-model partials",
        "covariate_sets": {k: list(v) for k, v in COVSETS.items()},
        "staging_coding": {k: v["levels"] for k, v in ref.STAGING.items()},
        "copath_target": "SeaadCohort(configs/cohorts/seaad.yaml).outcome('harmonized_composite_copath'): "
                         "harmonized composite residualized over all workbook donors with a composite on "
                         "ADNC, CAA, Lewy body, two microinfarct counts, atherosclerosis, "
                         "arteriolosclerosis and LATE, ordinal codes plus missingness indicators "
                         "(Methods [147] target)",
        "bootstrap": f"{B} donor resamples, np.random.default_rng({SEED}) per region, one index matrix "
                     "per region shared by every reading; ranks recomputed per resample; percentile",
        "independence": "regions share donors and the five models score the same donors; regions are "
                        "reported separately and never pooled or counted as independent"},
        "regions": {}}
    donor_sets: dict[str, set[str]] = {}
    for region in ref.SEAAD_REGIONS:
        files = [ref.SEAAD_PRED / region / f"predictions_fold{f}.npz" for f in range(ref.N_FOLD_MODELS)]
        zs = [np.load(p, allow_pickle=True) for p in files]
        for p in files:
            inputs[ref.rel(p)] = sha(p)
        ids = zs[0]["subject_ids"].astype(str)
        y = np.asarray(zs[0]["y_true"], float)
        ok = np.isfinite(y)
        ids, y = ids[ok], y[ok]
        P = np.stack([np.asarray(z["y_pred"], float)[ok] for z in zs])
        n = len(ids)
        donor_sets[region] = set(ids)
        S = {k: -v.reindex(ids).to_numpy(float) for k, v in coded.items()}

        # reproduce the stored reference readout for this region
        per_model = [rho(P[m], y) for m in range(ref.N_FOLD_MODELS)]
        st = stored[region]
        if n != st["n_scored_donors"] or abs(np.mean(per_model) - st["five_model_mean_spearman"]) > 1e-12:
            raise RuntimeError(f"{region}: five-model Spearman not reproduced")
        for k in S:
            if abs(rho(S[k], y) - st["staging"][k]["spearman_negated_vs_outcome"]) > 1e-12:
                raise RuntimeError(f"{region}: {k} Spearman not reproduced")

        cohort = SeaadCohort.from_config(CONFIG, region=region)
        hc = cohort.outcome("harmonized_composite").reindex(ids).to_numpy(float)
        if not np.allclose(hc, y, rtol=0, atol=1e-6):
            raise RuntimeError(f"{region}: cohort harmonized_composite differs from stored y_true "
                               f"(max |d| {np.nanmax(np.abs(hc - y))})")
        yc = cohort.outcome("harmonized_composite_copath").reindex(ids).to_numpy(float)
        okc = np.isfinite(yc)

        rng = np.random.default_rng(SEED)
        idx = rng.integers(0, n, size=(B, n))
        reg = {"n_scored_donors": n, "five_model_mean_spearman": float(np.mean(per_model)),
               "partial": {}, "copath_target": {}}
        for name, cov in COVSETS.items():
            covs = [S[c] for c in cov]
            pm = [partial_spearman(P[m], y, covs) for m in range(ref.N_FOLD_MODELS)]
            bt = np.array([np.mean([partial_spearman(P[m][i], y[i], [c[i] for c in covs])
                                    for m in range(ref.N_FOLD_MODELS)]) for i in idx])
            reg["partial"][name] = {"per_model": pm, "five_model_mean": float(np.mean(pm)),
                                    "boot": q95(bt), "n": n}
        # reference: CERAD beyond Braak, the same estimator on a staging measure
        bt = np.array([partial_spearman(S["cerad"][i], y[i], [S["braak"][i]]) for i in idx])
        reg["reference_cerad_holding_braak"] = {
            "estimate": partial_spearman(S["cerad"], y, [S["braak"]]), "boot": q95(bt), "n": n}

        # co-pathology-adjusted target on donors with a finite adjusted value
        nc = int(okc.sum())
        Pc, ycc, brc = P[:, okc], yc[okc], S["braak"][okc]
        rngc = np.random.default_rng(SEED)
        idc = rngc.integers(0, nc, size=(B, nc))
        pm = [rho(Pc[m], ycc) for m in range(ref.N_FOLD_MODELS)]
        b5 = np.array([np.mean([rho(Pc[m][i], ycc[i]) for m in range(ref.N_FOLD_MODELS)]) for i in idc])
        bb = np.array([rho(brc[i], ycc[i]) for i in idc])
        reg["copath_target"] = {
            "n": nc, "per_model_spearman": pm, "five_model_mean_spearman": float(np.mean(pm)),
            "five_model_boot": q95(b5),
            "negated_braak_spearman": rho(brc, ycc), "negated_braak_boot": q95(bb),
            "five_model_minus_braak": float(np.mean(pm)) - rho(brc, ycc),
            "five_model_minus_braak_boot": q95(b5 - bb),
            "pearson_copath_vs_raw_composite": float(np.corrcoef(ycc, y[okc])[0, 1])}
        out["regions"][region] = reg
        pr = reg["partial"]
        print(f"{region:4s} n {n:2d} raw {reg['five_model_mean_spearman']:+.4f} | partial|braak "
              f"{pr['braak']['five_model_mean']:+.4f} {np.round(pr['braak']['boot']['ci95'], 4)} "
              f"|adnc {pr['adnc']['five_model_mean']:+.4f} {np.round(pr['adnc']['boot']['ci95'], 4)} "
              f"|all3 {pr['braak_cerad_adnc']['five_model_mean']:+.4f} "
              f"{np.round(pr['braak_cerad_adnc']['boot']['ci95'], 4)} | cerad|braak "
              f"{reg['reference_cerad_holding_braak']['estimate']:+.4f} | copath n {nc} "
              f"{reg['copath_target']['five_model_mean_spearman']:+.4f} "
              f"{np.round(reg['copath_target']['five_model_boot']['ci95'], 4)} braak "
              f"{reg['copath_target']['negated_braak_spearman']:+.4f}")

    regions = list(donor_sets)
    out["donor_overlap"] = {
        "distinct_donors_all_regions": len(set().union(*donor_sets.values())),
        "per_region_n": {r: len(s) for r, s in donor_sets.items()},
        "pairwise_shared": {f"{a}|{b}": len(donor_sets[a] & donor_sets[b])
                            for a, b in itertools.combinations(regions, 2)},
        "identical_donor_sets": [[a, b] for a, b in itertools.combinations(regions, 2)
                                 if donor_sets[a] == donor_sets[b]]}
    # regions whose partial interval excludes zero, stated as a count of overlapping samples
    out["summary"] = {k: {"regions_ci_excludes_zero_positive":
                          [r for r, d in out["regions"].items() if d["partial"][k]["boot"]["ci95"][0] > 0],
                          "regions_point_positive":
                          [r for r, d in out["regions"].items() if d["partial"][k]["five_model_mean"] > 0],
                          "range_five_model_mean": [min(d["partial"][k]["five_model_mean"] for d in out["regions"].values()),
                                                    max(d["partial"][k]["five_model_mean"] for d in out["regions"].values())]}
                      for k in COVSETS}
    out["summary"]["copath_target"] = {
        "regions_ci_excludes_zero_positive": [r for r, d in out["regions"].items()
                                              if d["copath_target"]["five_model_boot"]["ci95"][0] > 0],
        "range_five_model_mean": [min(d["copath_target"]["five_model_mean_spearman"] for d in out["regions"].values()),
                                  max(d["copath_target"]["five_model_mean_spearman"] for d in out["regions"].values())]}
    out["provenance"] = {"created_utc": datetime.now(timezone.utc).isoformat(),
                         "script": ref.rel(Path(__file__).resolve()),
                         "script_sha256": sha(Path(__file__).resolve()),
                         "seed": SEED, "resamples": B, "inputs": inputs,
                         "reproduced": "n, five-model Spearman and the three staging Spearmans equal the "
                                       "stored reference readout to 1e-12 in every region; cohort "
                                       "harmonized_composite equals stored y_true to 1e-6"}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["donor_overlap"], indent=1)[:1500])
    print(json.dumps(out["summary"], indent=1))
    print(f"[WROTE] {OUT}")


if __name__ == "__main__":
    main()
