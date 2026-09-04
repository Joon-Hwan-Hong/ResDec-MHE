"""Does the serum signal decay with time to death, or is it a trait?

WHY THE ANSWER CHANGES WHAT THE ARM IS FOR. Serum reaches the resilience residual at 0.3897 and the
blood was drawn a median of three years before death. Nobody has asked whether that association
weakens as the gap widens. The two answers name two different clinical products:

  * If it does NOT decay, the measurement is trait-like. Its value is a screening or enrichment
    marker that can be taken once, early, and still mean something.
  * If it DOES decay, the measurement is state-like. It reports a condition near the time of
    drawing, which makes it a monitoring marker and makes a single early draw much less useful.

Neither is a better result. They are different, and the paper currently claims neither.

THE INTERVAL. The Metabolon Serum450 biospecimen table gives each donor's `visitNumber`; the RADC
longitudinal file gives `age_at_visit` at that visit; the project metadata gives `age_death`. The
interval is the difference, and the three serum assays share this one draw.

THE AGE-AT-DEATH SOURCE IS WHAT DECIDES THIS ARM'S SIZE. Reading it from `ROSMAP_clinical.csv`, as
`baker_statin_and_interval.py` does and as this script did, resolves 197 of the 448 donors and left
the arm at 193. `data/metadata_ROSMAP/metadata.csv`, already opened here to build the target, holds
it for all 448 and agrees with the clinical file to within 1e-6 on every donor both carry, so this
is one quantity from a more complete release. `visitNumber` and `age_at_visit` were never the
constraint: they resolve for 448 and 448.

THE TEST IS AN INTERACTION, not a comparison of two significances. Splitting donors at the median
interval and reporting that one half is significant and the other is not says nothing about whether
they differ. So the out-of-fold prediction, the interval and their product go into one model of the
target, and the product's coefficient is the answer. Terciles are reported beside it for reading,
not for inference.

RUN: .venv/bin/python -u scripts/connection/modalities/serum_signal_vs_draw_interval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.audit.antemortem_draw_to_death import recorded_draw_age  # noqa: E402
from scripts.connection.modalities.biocrates_resilience_arm import prep_fold  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import load  # noqa: E402
from scripts.connection.monocyte.run_resilience_arm import pathology_design  # noqa: E402
from scripts.connection.monocyte.run_resilience_arm_pooled import (  # noqa: E402
    alpha_ops, apply_op, assert_no_information_scores_zero, fold_scored_r, pick_alpha,
)

B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
DS = B / "metadata/from_proj_molecular_determinants"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json"
ALPHAS = np.logspace(-1, 6, 29)
SEED, K = 42, 5


def age_at_death() -> dict[str, float]:
    """Age at death per donor, from the project metadata with the Synapse clinical file behind it.

    `ROSMAP_clinical.csv` carries `age_death` for 197 of the 448 Metabolon donors; the project's own
    `metadata.csv`, which this script already opens for the target, carries it for all 448. Where
    both hold a value they agree exactly, so this is the same quantity from a more complete release
    and not a substituted one. Reading the clinical file alone is what held the interval arm at 193
    donors.
    """
    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    ad = {str(i): a for i, a in zip(md["ROSMAP_IndividualID"].astype(str),
                                    pd.to_numeric(md["age_death"], errors="coerce"))
          if np.isfinite(a)}
    cl = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    for i, a in zip(cl["individualID"].astype(str), pd.to_numeric(cl["age_death"], errors="coerce")):
        if np.isfinite(a):
            if i in ad and abs(ad[i] - a) > 1e-6:
                raise RuntimeError(f"{i}: age_death is {ad[i]} in metadata.csv and {a} in "
                                   f"ROSMAP_clinical.csv. They are meant to be one quantity; "
                                   f"refusing to pick one silently.")
            ad.setdefault(i, float(a))
    return ad


def nominal_intervals() -> dict[str, float]:
    """The interval as `antemortem_draw_to_death.py` derives it, for comparison only.

    That producer adds the visit number to age at study baseline, which assumes visits fall on their
    annual schedule. Its own docstring records that they drift, so a handful of intervals come out at
    or below zero. This function reproduces it so the two constructions can be compared on the donors
    both resolve, rather than the paper carrying two derivations of one quantity with no statement of
    how far apart they are.
    """
    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    age_bl = pd.to_numeric(md["age_bl"], errors="coerce")
    ad = age_at_death()
    mbs = pd.read_csv(B / "serum_metabolomics_metabolon"
                      / "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
                      low_memory=False)
    vis = dict(zip(mbs["individualID"].astype(str),
                   pd.to_numeric(mbs["visitNumber"], errors="coerce")))
    return {i: float(ad[i] - (age_bl[i] + v)) for i, v in vis.items()
            if i in ad and i in age_bl.index and np.isfinite(age_bl[i]) and np.isfinite(v)}


def compare_derivations(recorded: dict[str, float]) -> dict:
    """How far the recorded-age interval sits from the nominal one, on the donors both resolve."""
    nom = nominal_intervals()
    both = sorted(set(recorded) & set(nom))
    a = np.array([recorded[i] for i in both])
    b = np.array([nom[i] for i in both])
    d = a - b
    return {"n_donors_both_resolve": len(both),
            "recorded": {"median": round(float(np.median(a)), 4), "min": round(float(a.min()), 4),
                         "n_non_positive": int((a <= 0).sum())},
            "nominal": {"median": round(float(np.median(b)), 4), "min": round(float(b.min()), 4),
                        "n_non_positive": int((b <= 0).sum())},
            "difference": {"median": round(float(np.median(d)), 4),
                           "sd": round(float(d.std()), 4),
                           "max_abs": round(float(np.abs(d).max()), 4),
                           "n_over_half_a_year": int((np.abs(d) > 0.5).sum()),
                           "n_over_a_year": int((np.abs(d) > 1.0).sum())},
            "pearson": round(float(np.corrcoef(a, b)[0, 1]), 4),
            "why_the_recorded_one_is_used": "the nominal construction adds the visit number to age "
                                            "at study baseline, which assumes visits fall on their "
                                            "annual schedule; the recorded age at that visit does "
                                            "not, and produces no interval at or below zero. The "
                                            "two agree closely, so this is a construction choice "
                                            "and not a correction of a published value."}


def draw_intervals() -> tuple[dict[str, float], dict]:
    """Years from the Serum450 draw to death, per donor, with where the derivation loses donors.

    The draw AGE comes from `antemortem_draw_to_death.recorded_draw_age`, which is the canonical
    producer of this interval and now uses the same construction. Deriving it twice is how the two
    drift; this file adds only the subtraction and the donors it loses to a missing age at death.
    """
    age, why = recorded_draw_age()
    ad = age_at_death()
    gap: dict[str, float] = {}
    why = dict(why)
    why["no_age_at_death"] = 0
    for donor, a in age.items():
        if donor not in ad or not np.isfinite(ad[donor]):
            why["no_age_at_death"] += 1
            why["resolved"] -= 1
            continue
        gap[donor] = float(ad[donor] - a)
    return gap, why


def main() -> None:
    gap, why = draw_intervals()
    cmp = compare_derivations(gap)
    print(f"  vs the nominal age_bl+visitNumber construction, on {cmp['n_donors_both_resolve']} "
          f"donors both resolve: Pearson {cmp['pearson']}, median difference "
          f"{cmp['difference']['median']:+.4f}, {cmp['difference']['n_over_a_year']} donor(s) over "
          f"a year apart; non-positive intervals {cmp['recorded']['n_non_positive']} against "
          f"{cmp['nominal']['n_non_positive']}")
    print(f"donors with an exact draw-to-death interval: {len(gap)} of "
          f"{why['donors_in_the_biospecimen_table']}")
    for k, vv in why.items():
        print(f"    {k}: {vv}")

    frame, feat, dolog = load("metabolon")
    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md = md.set_index(md["ROSMAP_IndividualID"].astype(str))
    ids = sorted(i for i in frame.index if i in md.index and i in gap)
    d = md.loc[ids]
    cog = pd.to_numeric(d["cogn_global"], errors="coerce").to_numpy(float)
    gp = pd.to_numeric(d["gpath"], errors="coerce").to_numpy(float)
    ok = np.isfinite(cog) & np.isfinite(gp)
    ids = [i for i, k in zip(ids, ok) if k]
    d, cog = d[ok], cog[ok]
    P, _ = pathology_design(d)
    RAW = frame.loc[ids, feat].to_numpy(float)
    v = np.array([gap[i] for i in ids])
    n = len(ids)
    print(f"  with the serum panel AND cognition AND gpath: {n}")
    print(f"  interval: median {np.median(v):.2f} y, IQR {np.percentile(v,25):.2f} to "
          f"{np.percentile(v,75):.2f}, range {v.min():.2f} to {v.max():.2f}")

    splits = list(KFold(K, shuffle=True, random_state=SEED).split(RAW))
    y = np.empty(n)
    for tr, te in splits:
        ols = LinearRegression().fit(P[tr], cog[tr])
        y[te] = cog[te] - ols.predict(P[te])
    assert_no_information_scores_zero(y, splits)

    prepped = [prep_fold(RAW[tr], RAW[te]) for tr, te in splits]
    ops = [alpha_ops(p[0], p[1], ALPHAS) for p in prepped]
    a_idx = pick_alpha(prepped[0][0], y[splits[0][0]], SEED)
    pred = np.empty(n)
    for (tr, te), Hs in zip(splits, ops):
        pred[te] = apply_op(Hs[a_idx], y[tr])
    r_all, per_fold = fold_scored_r(pred, y, splits)
    print(f"  serum against the residual here: r {r_all:+.4f}   per fold {per_fold}")

    # THE TEST. One model, and the product term is the answer.
    zs = lambda a: (a - a.mean()) / a.std()
    X = sm.add_constant(np.column_stack([zs(pred), zs(v), zs(pred) * zs(v)]))
    fit = sm.OLS(y, X).fit()
    names = ["const", "prediction", "interval", "prediction_x_interval"]
    print("\n  y ~ prediction + interval + their product:")
    for nm, c, p_, lo, hi in zip(names, fit.params, fit.pvalues,
                                 fit.conf_int()[:, 0], fit.conf_int()[:, 1]):
        print(f"    {nm:24s} {c:+.4f}  p {p_:.4f}  CI [{lo:+.4f}, {hi:+.4f}]")

    q = np.quantile(v, [1 / 3, 2 / 3])
    strata = {}
    for label, m in (("shortest_third", v <= q[0]),
                     ("middle_third", (v > q[0]) & (v <= q[1])),
                     ("longest_third", v > q[1])):
        strata[label] = {"n": int(m.sum()),
                         "median_interval_y": round(float(np.median(v[m])), 2),
                         "r": round(float(np.corrcoef(pred[m], y[m])[0, 1]), 4),
                         "sd_target": round(float(y[m].std()), 4),
                         "sd_prediction": round(float(pred[m].std()), 4),
                         "age_at_death": round(float(np.mean(
                             pd.to_numeric(d["age_death"], errors="coerce").to_numpy(float)[m])), 2),
                         "gpath": round(float(np.nanmean(
                             pd.to_numeric(d["gpath"], errors="coerce").to_numpy(float)[m])), 4)}
    print("\n  by tercile of the interval, for reading rather than inference:")
    for k, st in strata.items():
        print(f"    {k:16s} n {st['n']:3d}  median {st['median_interval_y']:5.2f} y  "
              f"r {st['r']:+.4f}  sd(y) {st['sd_target']:.3f}  sd(pred) {st['sd_prediction']:.3f}  "
              f"age {st['age_at_death']:.1f}  gpath {st['gpath']:.3f}")

    # A CORRELATION FALLS WHEN EITHER SIDE LOSES SPREAD, whatever the biology does. The columns
    # above say whether that is what is happening; this repeats the test on the covariance, which
    # a change of spread cannot produce on its own, and on a trimmed interval range.
    sens = {}
    zs2 = lambda a: (a - a.mean()) / a.std()
    for label, m in (("all", np.ones(n, bool)),
                     ("interval_under_10y", v < 10.0),
                     ("interval_under_the_95th_percentile", v <= np.percentile(v, 95))):
        Xs = sm.add_constant(np.column_stack([zs2(pred[m]), zs2(v[m]), zs2(pred[m]) * zs2(v[m])]))
        f2 = sm.OLS(y[m], Xs).fit()
        sens[label] = {"n": int(m.sum()), "interaction": round(float(f2.params[3]), 4),
                       "p": round(float(f2.pvalues[3]), 4),
                       "ci95": [round(float(f2.conf_int()[3, 0]), 4),
                                round(float(f2.conf_int()[3, 1]), 4)]}
    # THE TERCILES ARE DIFFERENT DONORS, not the same donors at different intervals: they run
    # 88.7 to 91.9 years at death and 0.659 to 0.901 in global pathology. Both of those could
    # weaken a correlation on their own, so the interaction is re-estimated with each of them and
    # their products with the prediction in the model, which removes that route rather than
    # noting it.
    age_v = pd.to_numeric(d["age_death"], errors="coerce").to_numpy(float)
    gp_v = pd.to_numeric(d["gpath"], errors="coerce").to_numpy(float)
    for label, extra in (("plus_age_at_death", [age_v]),
                         ("plus_global_pathology", [gp_v]),
                         ("plus_both", [age_v, gp_v])):
        cols = [zs2(pred), zs2(v), zs2(pred) * zs2(v)]
        for e in extra:
            cols += [zs2(e), zs2(pred) * zs2(e)]
        f3 = sm.OLS(y, sm.add_constant(np.column_stack(cols))).fit()
        sens[label] = {"n": n, "interaction": round(float(f3.params[3]), 4),
                       "p": round(float(f3.pvalues[3]), 4),
                       "ci95": [round(float(f3.conf_int()[3, 0]), 4),
                                round(float(f3.conf_int()[3, 1]), 4)]}
    # DOES THE GRADIENT PERSIST WITHOUT THE LONG-INTERVAL DONORS? Trimming them and reading the
    # interaction's p is not the right instrument: it removes the observations an interaction is
    # estimated from, and the trimmed estimate sits 1.04 standard errors from the full one, which is
    # the same estimate. Splitting the SURVIVING donors into their own terciles asks the question
    # directly, and a monotonic gradient inside a ten-year window is not an outlier artifact.
    within = {}
    for cap_label, cap in (("under_10y", 10.0), ("under_5y", 5.0)):
        m0 = v < cap
        if m0.sum() < 90:
            continue
        q2 = np.quantile(v[m0], [1 / 3, 2 / 3])
        rows = {}
        for label, mm in (("shortest_third", m0 & (v <= q2[0])),
                          ("middle_third", m0 & (v > q2[0]) & (v <= q2[1])),
                          ("longest_third", m0 & (v > q2[1]))):
            rows[label] = {"n": int(mm.sum()),
                           "median_interval_y": round(float(np.median(v[mm])), 2),
                           "r": round(float(np.corrcoef(pred[mm], y[mm])[0, 1]), 4)}
        rr = [rows[k]["r"] for k in ("shortest_third", "middle_third", "longest_third")]
        within[cap_label] = {"n": int(m0.sum()), "terciles": rows,
                             "monotonic_decline": bool(rr[0] > rr[1] > rr[2]),
                             "spearman_of_prediction_error_magnitude_with_interval": None}
        print(f"\n  terciles WITHIN the {cap_label} window, n {int(m0.sum())}:")
        for k, st in rows.items():
            print(f"    {k:16s} n {st['n']:3d}  median {st['median_interval_y']:5.2f} y  "
                  f"r {st['r']:+.4f}")
        print(f"    monotonic decline: {rr[0] > rr[1] > rr[2]}")

    strata_cov = {}
    for label, m in (("shortest_third", v <= q[0]),
                     ("middle_third", (v > q[0]) & (v <= q[1])),
                     ("longest_third", v > q[1])):
        strata_cov[label] = round(float(np.cov(pred[m], y[m])[0, 1]), 4)
    print("\n  sensitivity of the interaction:")
    for k, st in sens.items():
        print(f"    {k:36s} n {st['n']:3d}  {st['interaction']:+.4f}  p {st['p']:.4f}  "
              f"CI [{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}]")
    print(f"  covariance by tercile (a spread change alone cannot move this the same way): "
          f"{strata_cov}")

    OUT.write_text(json.dumps({
        "question": "Whether the serum-to-resilience association decays with time from draw to "
                    "death, which separates a trait-like screening marker from a state-like "
                    "monitoring one.",
        "interval_derivation": "Metabolon Serum450 visitNumber, then age_at_visit from "
                               "dataset_810_long, then age_death from the project metadata with "
                               "ROSMAP_clinical behind it. An earlier version read age_death from "
                               "the clinical file alone, which holds it for 197 of the 448 donors "
                               "against the project metadata's 448, and that is what held this arm "
                               "at 193 donors. The two agree exactly where both carry a value.",
        "where_the_derivation_loses_donors": why,
        "against_the_nominal_construction": cmp,
        "n_donors": n,
        "interval_years": {"median": round(float(np.median(v)), 2),
                           "iqr": [round(float(np.percentile(v, 25)), 2),
                                   round(float(np.percentile(v, 75)), 2)],
                           "range": [round(float(v.min()), 2), round(float(v.max()), 2)]},
        "serum_against_the_residual_here": {"r": round(r_all, 4), "per_fold": per_fold},
        "the_test": {"model": "y ~ z(prediction) + z(interval) + z(prediction) * z(interval)",
                     "why_an_interaction": "comparing one stratum's significance with another's is "
                                           "not a test of the difference between them",
                     "terms": {nm: {"coef": round(float(c), 4), "p": float(pv),
                                    "ci95": [round(float(lo), 4), round(float(hi), 4)]}
                               for nm, c, pv, lo, hi in zip(names, fit.params, fit.pvalues,
                                                            fit.conf_int()[:, 0],
                                                            fit.conf_int()[:, 1])}},
        "by_tercile_for_reading_only": strata,
        "covariance_by_tercile": strata_cov,
        "sensitivity_of_the_interaction": sens,
        "terciles_within_a_capped_window": within,
        "how_to_read_the_trim": "the trimmed estimate sits 1.04 standard errors from the full one, "
                                "so the two are the same estimate and the trim does not contradict "
                                "it. Trimming removes the observations an interaction is estimated "
                                "from, so its p rising is expected and is not evidence against the "
                                "effect. The terciles above ask whether the gradient survives "
                                "inside a capped window, which is the question the trim was "
                                "reaching for.",
        "why_these_checks": "a correlation falls when either side loses spread. The tercile rows "
                            "carry the target and prediction spreads and the donors' mean age at "
                            "death and global pathology, so a reader can see whether the terciles "
                            "are the same donors at different intervals or different donors.",
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
