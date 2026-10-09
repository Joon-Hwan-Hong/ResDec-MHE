"""R4: tissue-history partial correlations under an education adjustment and a two-visit terminal
comparator. Pre-registered in outputs/canonical/review_cycle_20261009/readouts/PLAN.md.

Everything runs through the producer's own functions (scripts/connection/temporal/
brain_signal_in_time.py: oof_predictions, visits, bin_pick, partial_r_detail): within each of the
five model folds, residualize the score and the composite at the bin visit on [1, comparator,
extra covariates], Pearson of the residuals, mean Fisher z over folds, interval from
sqrt(sum_f 1/(n_f - k - 3))/F; a fold with fewer than (columns + 5) donors is skipped by the
producer and the folds used are reported. Readings per lag bin:

  stored    death composite (metadata cogn_global) as comparator; reproduced against the artifact
  educ      + education (metadata educ, the producer's mean-fill for missing values)
  eas       + education, age at death and sex (the producer's stored demographic arm), reproduced
  last2     comparator = mean of the donor's two most recent dated composites (visits() rows,
            smallest lag), on donors whose bin visit is NOT one of those two (primary)
  last2_all the same comparator on every donor in the bin (secondary: where the bin visit is one of
            the two, the comparator contains the outcome)
  stored_on_last2_donors  the death-composite partial on the primary last2 donors, so the
            comparator change is read on fixed donors

The tissue score is the nested raw-cognition prediction (mean of seeds 21 and 42) and the same
reference predictors as the reference readout (negated gpath, negated age at death) are carried
for the last2 primary reading. No model is fitted.

RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
    scripts/audit/review_cycle_readout_r4_20261009.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.connection.temporal import brain_signal_in_time as bst  # noqa: E402  (no write on import)

OUT = ROOT / "outputs/canonical/review_cycle_20261009/readouts/r4_tissue_history_partials.json"
TIME_JSON = ROOT / "outputs/canonical/brain_signal_in_time.json"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p: Path) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def reading(d: dict) -> dict:
    return {"partial_r": d["r"], "ci95": d["ci95"], "n_per_fold": d["n_per_fold"],
            "folds_used": len(d["n_per_fold"]), "n_used": int(sum(d["n_per_fold"]))}


def main() -> None:
    inputs = {rel(p): sha(p) for p in (Path(bst.__file__), TIME_JSON, bst.META, bst.LONG, bst.CLIN)}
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
    ids_all = sorted(donors)
    vis = bst.visits(donors)
    if len(donors) != stored["n_donors_with_a_prediction"] or len(vis) != stored["n_visits"]:
        raise RuntimeError("donor or visit count differs from the stored artifact")

    # producer's demographic block, built exactly as arm_report builds it
    demo = md.loc[ids_all, ["educ", "age_death", "msex"]].apply(pd.to_numeric, errors="coerce")
    n_missing = {c: int(demo[c].isna().sum()) for c in demo}
    demo = demo.fillna(demo.mean())
    gpath = pd.to_numeric(md.loc[ids_all, "gpath"], errors="coerce")

    # terminal comparator: mean of the two most recent dated composites
    vs = vis.sort_values(["ID", "lag"])
    last2 = vs.groupby("ID").head(2)
    n_term = last2.groupby("ID").size()
    term_mean = last2.groupby("ID")["composite"].mean()
    last2_keys = set(zip(last2["ID"], last2["fu_year"], last2["lag"]))
    last1 = vs.groupby("ID").head(1).set_index("ID")
    agree = pd.concat([last1["composite"], death_cog.reindex(last1.index)], axis=1).dropna()
    death_vs_last_visit = {
        "n": int(len(agree)),
        "pearson": float(np.corrcoef(agree.iloc[:, 0], agree.iloc[:, 1])[0, 1]),
        "n_equal_1e-6": int((np.abs(agree.iloc[:, 0] - agree.iloc[:, 1]) < 1e-6).sum()),
        "median_lag_of_last_visit": float(last1["lag"].median()),
        "median_gap_between_last_two_visits_y": float(
            vs.groupby("ID")["lag"].apply(lambda s: s.iloc[1] - s.iloc[0] if len(s) > 1 else np.nan).median())}

    bins = []
    for (lo, hi), srow in zip(bst.BINS, stored["bins"]):
        pick = bst.bin_pick(vis, lo, hi)
        ids_b = pick["ID"].tolist()
        y = pick["composite"].to_numpy(float)
        f = np.array([fold[i] for i in ids_b])
        x = np.array([pred[i] for i in ids_b])
        yd = death_cog.loc[ids_b].to_numpy(float)
        E = demo.loc[ids_b]
        base = bst.partial_r_detail(x, y, yd, f)
        if round(base["r"], 4) != srow["partial_r_holding_the_death_composite_fixed"]:
            raise RuntimeError(f"bin {[lo, hi]}: stored partial not reproduced")
        eas = bst.partial_r_detail(x, y, yd, f, extra=E[["educ", "age_death", "msex"]].to_numpy(float))
        if round(eas["r"], 4) != srow["same_also_holding_education_age_and_sex_fixed"]:
            raise RuntimeError(f"bin {[lo, hi]}: stored education/age/sex partial not reproduced")
        edu = bst.partial_r_detail(x, y, yd, f, extra=E[["educ"]].to_numpy(float))

        in_last2 = np.array([(r.ID, r.fu_year, r.lag) in last2_keys for r in pick.itertuples()])
        two = np.array([n_term.get(i, 0) >= 2 for i in ids_b])
        zt = term_mean.reindex(ids_b).to_numpy(float)
        prim = (~in_last2) & two
        row = {"years_before_death": [lo, hi], "n_donors_bin": len(ids_b),
               "n_bin_visit_is_one_of_last_two": int(in_last2.sum()),
               "n_with_two_terminal_visits": int(two.sum()),
               "stored": reading(base), "educ": reading(edu), "educ_age_sex": reading(eas)}
        if prim.sum() >= 10:
            row["last2"] = reading(bst.partial_r_detail(x[prim], y[prim], zt[prim], f[prim]))
            row["stored_on_last2_donors"] = reading(
                bst.partial_r_detail(x[prim], y[prim], yd[prim], f[prim]))
            row["last2_reference_negative_gpath"] = reading(bst.partial_r_detail(
                -gpath.loc[np.array(ids_b)[prim]].to_numpy(float), y[prim], zt[prim], f[prim]))
            row["last2_plus_educ"] = reading(bst.partial_r_detail(
                x[prim], y[prim], zt[prim], f[prim], extra=E[["educ"]].to_numpy(float)[prim]))
        else:
            row["last2"] = None
        row["last2_all"] = reading(bst.partial_r_detail(x[two], y[two], zt[two], f[two]))
        bins.append(row)
        g = lambda k: (f"{row[k]['partial_r']:+.4f} [{row[k]['ci95'][0]:+.4f},{row[k]['ci95'][1]:+.4f}] "
                       f"n{row[k]['n_used']}/f{row[k]['folds_used']}") if row.get(k) else "NA"
        print(f"{lo:>4.1f}-{hi:<4.1f} stored {g('stored')} | educ {g('educ')} | eas {g('educ_age_sex')} | "
              f"last2 {g('last2')} | same-donor death {g('stored_on_last2_donors')} | last2all {g('last2_all')}")

    out = {"definition": {
        "producer": rel(Path(bst.__file__)), "artifact": rel(TIME_JSON),
        "estimator": "producer partial_r_detail: within-fold OLS residualization on [1, comparator, extra], "
                     "Pearson, mean Fisher z over folds; interval sqrt(sum_f 1/(n_f-k-3))/F; folds with "
                     "fewer than columns+5 donors skipped by the producer",
        "tissue_score": "outputs/audit_nested_v2 val_predictions_best.npz, mean of seeds 21 and 42",
        "education": "data/metadata_ROSMAP/metadata.csv educ, mean-filled as the producer does",
        "missing_before_fill": n_missing,
        "last2_comparator": "mean of the composite at the donor's two smallest-lag rows of the producer's "
                            "visits() table; primary donors: bin visit not one of those two rows and at "
                            "least two dated visits",
        "death_composite_vs_last_dated_visit": death_vs_last_visit},
        "bins": bins,
        "provenance": {"created_utc": datetime.now(timezone.utc).isoformat(),
                       "script": rel(Path(__file__).resolve()),
                       "script_sha256": sha(Path(__file__).resolve()), "inputs": inputs,
                       "seed": "none (closed-form Fisher-z intervals; no resampling)",
                       "reproduced": "stored partial and stored education/age/sex partial equal the "
                                     "artifact to its 4-decimal rounding in every bin"}}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["definition"]["death_composite_vs_last_dated_visit"]), n_missing)
    print(f"[WROTE] {OUT}")


if __name__ == "__main__":
    main()
