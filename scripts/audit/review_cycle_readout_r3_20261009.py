"""Readout R3 (review cycle 9 October 2026): the serum 67-protein screen with age at death and
post-mortem interval added to its sex adjustment.

The producer, scripts/connection/modalities/serum_predicts_brain_proteins.py, with ADJUST_SEX set:
  * donors carrying both serum metabolome and SRM brain proteins; training = modelling-cohort donors
    (the copath_all residual-target roster), scoring = the remaining donors;
  * serum features: half-minimum fill, log, training-only QC (detection >= 0.50, SD >= 0.10);
  * adjustment: an OLS of every serum feature on msex fitted on TRAINING donors, its prediction
    subtracted from training and scoring features; per protein, an OLS of the protein on msex fitted
    on that protein's training donors and subtracted from training and scoring protein values;
    msex missing is mean-filled within each donor set;
  * per protein: shared inner-CV ridge (`fitpred`), Pearson r on the scoring donors, analytic p,
    200 permuted correlations from one np.random.default_rng(42) drawn in protein order (cross-check
    only), Benjamini-Hochberg over the analytic p of all tested proteins; q < 0.05 decides.

This script runs that procedure three ways:
  1. the producer's own `main` with ADJUST_SEX=1 into a subdirectory here (never the canonical
     snapshot), asserted equal to the stored canonical artifact at its rounding;
  2. a generalised copy of the producer's body with the covariate list ["msex"], asserted equal to
     (1) row by row, which certifies the copy;
  3. the same copy with ["msex", "age_death", "pmi"]. age_death and pmi come from the same metadata
     file the producer reads msex from. Where either is missing, the missing-indicator method of
     src/data/residualization.py: an indicator column (emitted when any training donor is missing
     that axis) plus a fill at the training-donor mean, so a scoring donor missing an axis whose
     training donors are complete receives the training mean (the producer's own mean-fill rule).

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
         scripts/audit/review_cycle_readout_r3_20261009.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
from scripts.connection.modalities import serum_predicts_brain_proteins as prod  # noqa: E402  no write on import

OUT_DIR = ROOT / "outputs/canonical/review_cycle_20261009/readouts"
OUT_JSON = OUT_DIR / "r3_serum_age_pmi.json"
PROD_RERUN = OUT_DIR / "r3_producer_rerun_sexadj"
STORED = ROOT / "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
SEED = 42
Q = 0.05


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_inputs() -> dict:
    """The producer's data preparation, verbatim apart from returning its objects."""
    B, CACHE = prod.B, prod.CACHE
    coh = set(str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"])
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    mb = pd.read_csv(B / "serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv", low_memory=False)
    bs = pd.read_csv(B / "serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv", low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    mb["ID"] = mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb = mb[mb["ID"].notna()].drop_duplicates("ID").set_index("ID")
    met = [c for c in mb.select_dtypes(include=[np.number]).columns]
    sr = pd.read_csv(B / "brain_proteomics_srm/srm_data_1226.txt", sep="\t", low_memory=False)
    sr = sr[sr["isControl"] != True].copy()  # noqa: E712  (producer's expression)
    sr["ID"] = sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot = [c for c in sr.columns if c not in prod.SRM_META]
    shared = [i for i in mb.index if i in sr.index]
    tr = [i for i in shared if i in coh]
    te = [i for i in shared if i not in coh]
    R1 = mb.loc[tr, met].to_numpy(float)
    R2 = mb.loc[te, met].to_numpy(float)
    det = np.array([np.mean(np.isfinite(R1[:, j]) & (R1[:, j] > 0)) for j in range(R1.shape[1])])
    hm = np.empty(R1.shape[1])
    for j in range(R1.shape[1]):
        g = R1[:, j][np.isfinite(R1[:, j]) & (R1[:, j] > 0)]
        hm[j] = (g.min() / 2.0) if g.size else 1.0

    def prep(A):
        A = A.copy()
        for j in range(A.shape[1]):
            bad = (~np.isfinite(A[:, j])) | (A[:, j] <= 0)
            if bad.any():
                A[bad, j] = hm[j]
        return np.log(A)

    L1, L2 = prep(R1), prep(R2)
    ok = np.isfinite(L1).all(0) & np.isfinite(L2).all(0) & (det >= 0.50) & (L1.std(0) >= 0.10)
    return {"tr": tr, "te": te, "sr": sr, "prot": prot, "L1": L1[:, ok], "L2": L2[:, ok]}


def covariates(tr: list[str], te: list[str], names: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    md = pd.read_csv(META, low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")
    cols_tr, cols_te, info = [], [], {}
    for c in names:
        def raw(ids):
            return np.array([float(md.at[i, c]) if (i in md.index and pd.notna(md.at[i, c])) else np.nan
                             for i in ids], dtype=float)
        a, b = raw(tr), raw(te)
        info[c] = {"missing_train": int(np.isnan(a).sum()), "missing_scoring": int(np.isnan(b).sum())}
        if c == "msex":
            # The producer's rule exactly: mean-fill within each donor set.
            a[np.isnan(a)] = np.nanmean(a)
            b[np.isnan(b)] = np.nanmean(b)
            cols_tr.append(a); cols_te.append(b)
            info[c]["handling"] = "producer rule: mean-fill within each donor set"
            continue
        fill = float(np.nanmean(a))
        ind_tr, ind_te = np.isnan(a).astype(float), np.isnan(b).astype(float)
        a[np.isnan(a)] = fill
        b[np.isnan(b)] = fill
        cols_tr.append(a); cols_te.append(b)
        info[c]["fill_training_mean"] = fill
        if ind_tr.any():
            cols_tr.append(ind_tr); cols_te.append(ind_te)
            info[c]["handling"] = "missing indicator + training-mean fill"
        else:
            info[c]["handling"] = ("training donors complete: no indicator; any scoring donor missing "
                                   "receives the training mean")
        info[c]["train_mean_sd"] = [float(a.mean()), float(a.std())]
    return np.column_stack(cols_tr), np.column_stack(cols_te), info


def screen(d: dict, names: list[str]) -> dict:
    """The producer's ADJUST_SEX body with `msex` generalised to the covariate list `names`."""
    rng = np.random.default_rng(SEED)
    tr, te, sr = d["tr"], d["te"], d["sr"]
    S1, S2, info = covariates(tr, te, names)
    lr = LinearRegression().fit(S1, d["L1"])
    L1 = d["L1"] - lr.predict(S1)
    L2 = d["L2"] - lr.predict(S2)
    rows = []
    for c in d["prot"]:
        y1 = pd.to_numeric(sr.loc[tr, c], errors="coerce").to_numpy(float)
        y2 = pd.to_numeric(sr.loc[te, c], errors="coerce").to_numpy(float)
        m1, m2 = np.isfinite(y1), np.isfinite(y2)
        if m1.sum() < 60 or m2.sum() < 40:
            continue
        lp = LinearRegression().fit(S1[m1], y1[m1])
        y1 = y1.copy(); y2 = y2.copy()
        y1[m1] = y1[m1] - lp.predict(S1[m1])
        y2[m2] = y2[m2] - lp.predict(S2[m2])
        p = prod.fitpred(L1[m1], y1[m1], L2[m2])
        r, p_an = stats.pearsonr(y2[m2], p)
        r = float(r)
        nr = np.array([float(stats.pearsonr(rng.permutation(y2[m2]), p)[0]) for _ in range(prod.N_NULL)])
        rows.append({"protein": c, "n_train": int(m1.sum()), "n_scoring": int(m2.sum()),
                     "r": r, "z_vs_permuted": float((r - nr.mean()) / nr.std(ddof=1)),
                     "p_analytic": float(p_an),
                     "p_permuted_floored": (int((nr >= r).sum()) + 1) / (prod.N_NULL + 1)})
    q = prod.bh([x["p_analytic"] for x in rows])
    for i, x in enumerate(rows):
        x["q_BH"] = float(q[i])
        x["survives"] = bool(q[i] < Q)
    rows.sort(key=lambda x: -x["z_vs_permuted"])
    return {"covariates": names, "covariate_handling": info,
            "n_train_donors": len(tr), "n_scoring_donors": len(te), "n_serum_features": int(L1.shape[1]),
            "n_proteins_tested": len(rows), "n_surviving_BH": sum(x["survives"] for x in rows),
            "chance_expectation_at_alpha_0.05": 0.05 * len(rows),
            "surviving": sorted(x["protein"] for x in rows if x["survives"]), "rows": rows}


def diagnostics(d: dict, proteins: list[str]) -> dict:
    """Descriptive, not a screen: how age at death and PMI relate to each side on TRAINING donors.

    Per protein: Pearson of the measured protein with age_death and with pmi. For the serum block:
    mean over QC-passing features of the R^2 from a univariate OLS on age_death, and on pmi.
    """
    S1, _, _ = covariates(d["tr"], d["te"], ["msex", "age_death", "pmi"])
    age, pmi = S1[:, 1], S1[:, 2]
    L1 = d["L1"]

    def r2(v):
        vc = v - v.mean()
        Lc = L1 - L1.mean(0)
        r = (vc @ Lc) / np.sqrt((vc @ vc) * (Lc ** 2).sum(0))
        return float(np.mean(r ** 2)), float(np.median(np.abs(r)))
    out = {"serum_mean_R2_and_median_abs_r_on_age_death": r2(age),
           "serum_mean_R2_and_median_abs_r_on_pmi": r2(pmi),
           "age_pmi_pearson_training": float(stats.pearsonr(age, pmi)[0]), "proteins": {}}
    for c in proteins:
        y = pd.to_numeric(d["sr"].loc[d["tr"], c], errors="coerce").to_numpy(float)
        m = np.isfinite(y)
        out["proteins"][c] = {"n_train": int(m.sum()),
                              "r_with_age_death": float(stats.pearsonr(y[m], age[m])[0]),
                              "r_with_pmi": float(stats.pearsonr(y[m], pmi[m])[0])}
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stored = json.loads(STORED.read_text())

    # 1. the producer itself, into a non-canonical directory
    os.environ["ADJUST_SEX"] = "1"
    prod.main(PROD_RERUN)
    del os.environ["ADJUST_SEX"]
    rerun = json.loads((PROD_RERUN / "serum_predicts_brain_proteins_sexadj.json").read_text())
    sr_ = {x["protein"]: x for x in stored["rows"]}
    rr_ = {x["protein"]: x for x in rerun["rows"]}
    assert set(sr_) == set(rr_) and rerun["n_surviving_BH"] == stored["n_surviving_BH"] == 10
    for k, x in sr_.items():
        y = rr_[k]
        for f in ("n_train", "n_heldout", "r", "q_BH", "p_permuted_floored"):
            assert x[f] == y[f], (k, f, x[f], y[f])
        assert abs(x["p"] - y["p"]) <= 1e-12 * max(1.0, abs(x["p"])), (k, x["p"], y["p"])

    # 2. the generalised copy with sex only must equal the producer
    d = load_inputs()
    sex = screen(d, ["msex"])
    for x in sex["rows"]:
        y = rr_[x["protein"]]
        assert (x["n_train"], x["n_scoring"]) == (y["n_train"], y["n_heldout"]), x["protein"]
        assert round(x["r"], 4) == y["r"] and round(x["q_BH"], 5) == y["q_BH"], x["protein"]
        assert round(x["p_permuted_floored"], 5) == y["p_permuted_floored"], x["protein"]
        assert abs(x["p_analytic"] - y["p"]) <= 1e-9 * max(1.0, y["p"]), x["protein"]
    stored_hits = sorted(k for k, x in sr_.items() if x["q_BH"] < Q)
    assert sex["surviving"] == stored_hits, (sex["surviving"], stored_hits)

    # 3. sex + age at death + PMI
    full = screen(d, ["msex", "age_death", "pmi"])

    by = {x["protein"]: x for x in full["rows"]}
    comparison = []
    for k in sorted(set(stored_hits) | set(full["surviving"]), key=lambda k: -by[k]["r"]):
        a = {x["protein"]: x for x in sex["rows"]}[k]
        b = by[k]
        comparison.append({"protein": k, "sex_only": {f: a[f] for f in ("r", "p_analytic", "q_BH", "survives")},
                           "sex_age_pmi": {f: b[f] for f in ("r", "p_analytic", "q_BH", "survives", "n_scoring")}})
        print(f"{k:8s} sex r {a['r']:+.4f} q {a['q_BH']:.4f} | +age+pmi r {b['r']:+.4f} q {b['q_BH']:.4f}"
              f"{' *' if b['survives'] else ''}")
    print(f"surviving: sex-only {sex['n_surviving_BH']}, sex+age+PMI {full['n_surviving_BH']} "
          f"of {full['n_proteins_tested']} (chance {full['chance_expectation_at_alpha_0.05']:.2f})")

    me = Path(__file__).resolve()
    inputs = [STORED, META, prod.CACHE / "residual_target_fold0.npz",
              prod.B / "metadata/synapse_canonical/ROSMAP_clinical.csv",
              prod.B / "serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",
              prod.B / "serum_metabolomics_metabolon/ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
              prod.B / "brain_proteomics_srm/srm_data_1226.txt",
              ROOT / "scripts/connection/modalities/serum_predicts_brain_proteins.py",
              ROOT / "scripts/connection/modalities/serum_heldout_corrected.py"]
    out = {"readout": "R3", "claim_served": "[57] ten of 67 brain proteins predicted from serum after sex "
                                            "adjustment and Benjamini-Hochberg correction",
           "estimand": "per protein, Pearson r between the inner-CV ridge serum prediction and the measured "
                       "protein on out-of-cohort scoring donors, both sides residualised on the covariates "
                       "by a training-donor OLS; analytic p; BH over all tested proteins, q < 0.05",
           "seed": SEED, "permutations_per_protein": prod.N_NULL,
           "reproduction": {"producer_rerun_dir": str(PROD_RERUN.relative_to(ROOT)),
                            "stored_artifact": str(STORED.relative_to(ROOT)),
                            "producer_rerun_equals_stored": True,
                            "generalised_copy_sex_only_equals_producer": True,
                            "stored_surviving": stored_hits},
           "sex_only": sex, "sex_age_pmi": full, "comparison_surviving_union": comparison,
           "diagnostics_training_donors": diagnostics(d, [x["protein"] for x in comparison]),
           "provenance": {"script": str(me.relative_to(ROOT)), "script_sha256": sha(me),
                          "created_utc": datetime.now(timezone.utc).isoformat(),
                          "inputs_sha256": {str(p): sha(p) for p in inputs}}}
    OUT_JSON.write_text(json.dumps(out, indent=1) + "\n")
    print(f"[WROTE] {OUT_JSON}")


if __name__ == "__main__":
    main()
