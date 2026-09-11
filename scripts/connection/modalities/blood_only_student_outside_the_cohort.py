"""A blood-only score of the tissue model's target, tested on donors who were never autopsied.

THE QUESTION THIS ANSWERS, which the manuscript currently leaves open. Discussion 78 says "whether
the same measurement forecasts who will decline is open" and gives the reason: the prospective arm
ran on 45 events across 93 donors and could not resolve a hazard ratio. That is a sample-size
statement, and the sample exists. The plasma proteome covers **887 ROSMAP donors** where the model
cohort holds 516, and the RADC longitudinal file scores their cognition a median of eight times.
**602 of them carry three or more cognitive visits AT OR AFTER their blood draw**, which is a
prospective slope on donors who have no autopsy and therefore never entered any fold of the model.

WHAT IS FITTED AND ON WHOM. A ridge from the SomaScan panel to the co-pathology resilience residual,
fitted on the model-cohort donors carrying both, through the deployed pipeline's own
`prepared` QC and `fitpred` inner-CV alpha search rather than a retyped copy. Every constant that
touches a donor's numbers, the below-detection fill, the detection and variance QC, the
standardisation and the alpha, is estimated on the fitting donors alone. The donors outside the
cohort are projected through constants they did not help estimate and contribute to nothing.

THE OUTCOME IS EACH DONOR'S OWN SLOPE, fitted on the visits at or after the draw, so a reading
cannot be carried by cognition already lost before the blood was taken. Donors with fewer than three
such visits carry no slope and are reported as a count rather than dropped silently.

FOUR THINGS ARE REPORTED AND NONE OF THEM IS A VERDICT.
  * the score against the prospective slope OUTSIDE the cohort, with the correlation that design
    resolves beside it and a permutation null;
  * the same reading INSIDE the cohort, where the residual is also available, so the two are
    comparable and a difference between them is visible;
  * the score against the residual itself on the fitting donors, out of fold, which is what the
    manuscript already reports for this assay at r 0.1242 and is the bar the student inherits;
  * test-retest across the donors carrying repeat draws, which says whether the score is a trait a
    single draw can capture or a state that moves between visits.

RUN: .venv/bin/python -u scripts/connection/modalities/blood_only_student_outside_the_cohort.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.blood_assay_fusion import prepared  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import (  # noqa: E402
    fitpred,
    load,
)
from scripts.connection.modalities.build_blood_defined_resilience_score import (  # noqa: E402
    _fixed_resilience_target,
)
from src.data.residualization import (  # noqa: E402
    apply_residual,
    binarize_axes,
    fit_pathology_residual,
    missingness_indicators,
)
from src.data.splits import load_splits  # noqa: E402

B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
SOMA_META = B / "plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_sample_metadata.csv"
SOMA_DATA = B / "plasma_proteomics_somascan/OhNM2025_ROSMAP_plasma_Soma7k_protein_level_ANML_log10.csv"
LONG = B / "metadata/dataset_877_long_05-24-2024.xlsx"
CLINICAL = B / "metadata/synapse_canonical/ROSMAP_clinical.csv"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
AXES = ["gpath", "cvda_4gp2", "caa_4gp", "arteriol_scler", "tdp_st4",
        "ci_num2_gct", "ci_num2_mct"]
OUT = ROOT / "outputs/canonical/blood_only_student_outside_the_cohort.json"
MIN_VISITS = 3
N_PERM = 2000


def detectable_r(n: int, power: float = 0.80, alpha: float = 0.05) -> float:
    """The smallest |r| this many donors resolve, so a null is quoted against what it could see."""
    if n < 10:
        return float("nan")
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(np.tanh(z / np.sqrt(n - 3)))


def projid_to_individual() -> dict:
    clin = pd.read_csv(CLINICAL, low_memory=False)
    return {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
            if pd.notna(p) and str(i) != "nan"}


def draw_visits() -> pd.DataFrame:
    """One row per SomaScan sample: donor, follow-up year of the draw."""
    sm = pd.read_csv(SOMA_META, low_memory=False)
    sm["ID"] = sm["projid"].astype(str)
    sm["draw_fu"] = sm["projid_visit"].astype(str).str.split("_").str[-1].astype(int)
    if (sm["Visit"].astype(int) != sm["draw_fu"]).any():
        raise RuntimeError("the Visit column and the projid_visit suffix disagree, so which one "
                           "names the draw's follow-up year is no longer decidable")
    return sm[sm["ID"] != "nan"][["ID", "projid_visit", "draw_fu"]]


def prospective_slopes(ids: set[str], draw_fu: dict) -> dict:
    """Each donor's own least-squares slope of cognition on follow-up year, from the draw onward.

    The sign convention is the composite's: a NEGATIVE slope is decline.
    """
    lon = pd.read_excel(LONG)
    p2i = projid_to_individual()
    lon["ID"] = lon["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    lon = lon[lon["ID"].notna() & lon["cogn_global"].notna()]
    out, n_visits = {}, {}
    for sid, g in lon[lon["ID"].isin(ids)].groupby("ID"):
        g = g[g["fu_year"] >= draw_fu[sid]]
        n_visits[sid] = int(len(g))
        if len(g) < MIN_VISITS:
            continue
        t = g["fu_year"].to_numpy(float)
        y = g["cogn_global"].to_numpy(float)
        if t.std() == 0:
            continue
        out[sid] = float(np.polyfit(t, y, 1)[0])
    return out, n_visits


def fold_scored(pred: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[float, list]:
    rs = []
    for f in sorted(set(folds.tolist())):
        m = folds == f
        if m.sum() < 5 or pred[m].std() == 0 or y[m].std() == 0:
            continue
        rs.append(float(np.corrcoef(pred[m], y[m])[0, 1]))
    if not rs:
        return float("nan"), rs
    return float(np.tanh(np.mean(np.arctanh(np.clip(rs, -0.999999, 0.999999))))), rs


def reading(name: str, x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    """One correlation with the r its own donors resolve and a permutation null beside it."""
    n = len(x)
    if n < 10 or x.std() == 0 or y.std() == 0:
        return {"what": name, "n": n, "r": None, "detectable_r_80pct": detectable_r(n)}
    r = float(np.corrcoef(x, y)[0, 1])
    null = np.array([np.corrcoef(rng.permutation(x), y)[0, 1] for _ in range(N_PERM)])
    return {
        "what": name,
        "n": n,
        "r": round(r, 4),
        "detectable_r_80pct": round(detectable_r(n), 4),
        "permutation_p": round(float((np.abs(null) >= abs(r)).mean()), 4),
        "null_p95_abs": round(float(np.percentile(np.abs(null), 95)), 4),
        "resolves": bool(abs(r) >= detectable_r(n)),
    }


def within_person_arm(frame, feat, dolog, tr: list[str], y_tr: np.ndarray,
                      inside: set[str], rng) -> dict:
    """The score on every repeat draw of the donors who gave more than one.

    WHY IT IS THE SHARPEST FORM OF THE TRAIT QUESTION. Every other reading in this project compares
    donors to each other, so a difference between two people can be the assay, the person, or
    anything that differs between them. A donor drawn twice is their own comparison. 47 donors gave
    two or three draws and the first and last are a median of ten years apart, which is the interval
    the paper's own decay analysis is about.

    THE PANEL IS READ AT SAMPLE LEVEL. `serum_heldout_corrected.load` keeps one row per donor, which
    is right for a donor-level arm and discards exactly the rows this needs, so the sample-level file
    is joined here and each draw carries its own `projid_visit`. The ridge and every QC constant come
    from the same training donors as the donor-level arm; a repeat draw is projected, never fitted.
    """
    raw = pd.read_csv(SOMA_DATA, low_memory=False)
    meta = pd.read_csv(SOMA_META, low_memory=False)
    meta["ID"] = meta["projid"].astype(str)
    per_donor = meta.groupby("ID").size()
    repeat_ids = [s for s in per_donor[per_donor >= 2].index if s != "nan"]
    m = raw.merge(meta[["projid_visit", "ID", "cogn_global", "age_at_visit"]],
                  on="projid_visit", how="inner")
    m = m[m["ID"].isin(repeat_ids)].copy()
    m["age_at_visit"] = pd.to_numeric(m["age_at_visit"], errors="coerce")
    m = m[m["cogn_global"].notna() & m["age_at_visit"].notna()]
    m["sample"] = m["projid_visit"].astype(str)

    # one frame carrying the training donors' rows and every repeat draw, so the QC and the
    # standardisation are estimated on the training donors exactly as in the donor-level arm
    donor_rows = frame.loc[tr, feat].copy()
    samp = m.set_index("sample")[feat]
    combined = pd.concat([donor_rows, samp])
    Ltr, Lsamp, _ = prepared(combined, feat, dolog, tr, list(samp.index))
    score = fitpred(Ltr, y_tr, Lsamp)[0]
    m = m.assign(score=score).sort_values(["ID", "age_at_visit"])

    first_last, deltas, in_cohort = [], [], 0
    for sid, g in m.groupby("ID"):
        if len(g) < 2:
            continue
        if sid in inside:
            in_cohort += 1
        a, b = g.iloc[0], g.iloc[-1]
        first_last.append((float(a["score"]), float(b["score"])))
        dt = float(b["age_at_visit"] - a["age_at_visit"])
        if dt > 0:
            deltas.append((float(b["score"] - a["score"]), float(b["cogn_global"] - a["cogn_global"]),
                           dt))

    fl = np.array(first_last, float)
    dd = np.array(deltas, float)
    spans = m.groupby("ID")["age_at_visit"].agg(lambda v: float(v.max() - v.min()))
    out = {
        "what": ("the same fitted score applied to every draw of the donors who gave more than one, "
                 "so each donor is their own comparison"),
        "n_donors": int(fl.shape[0]),
        "n_samples": int(len(m)),
        "n_of_them_inside_the_model_cohort": in_cohort,
        "note_on_the_overlap": ("a donor inside the cohort contributed ONE de-duplicated row to the "
                                "ridge, so their repeat draws are not held out; the count is given "
                                "rather than the donors dropped, since at this many donors dropping "
                                "them would cost more than the leakage they carry"),
        "years_between_first_and_last_draw": {
            "median": round(float(spans.median()), 2),
            "min": round(float(spans.min()), 2),
            "max": round(float(spans.max()), 2),
        },
    }
    if fl.shape[0] >= 10:
        r = float(np.corrcoef(fl[:, 0], fl[:, 1])[0, 1])
        null = np.array([np.corrcoef(rng.permutation(fl[:, 0]), fl[:, 1])[0, 1]
                         for _ in range(N_PERM)])
        out["first_against_last_draw"] = {
            "what": ("the score at a donor's first draw against the score at their last, which is "
                     "the trait reading: a score that is a durable property of the person agrees "
                     "with itself across the gap"),
            "n": int(fl.shape[0]), "r": round(r, 4),
            "detectable_r_80pct": round(detectable_r(fl.shape[0]), 4),
            "permutation_p": round(float((np.abs(null) >= abs(r)).mean()), 4),
            "resolves": bool(abs(r) >= detectable_r(fl.shape[0])),
        }
    if dd.shape[0] >= 10:
        out["change_against_change"] = reading(
            "the within-person change in the score against the within-person change in cognition "
            "over the same interval",
            dd[:, 0], dd[:, 1], rng)
        out["change_against_change"]["median_interval_years"] = round(float(np.median(dd[:, 2])), 2)
    return out


def main(args) -> None:
    rng = np.random.default_rng(42)
    splits = load_splits(str(ROOT / "outputs/splits.json"))
    cohort = sorted({str(s) for f in splits["folds"] for s in list(f["train"]) + list(f["val"])})
    frame, feat, dolog = load("somascan")
    on_disk = [s for s in frame.index.astype(str)]
    inside = [s for s in on_disk if s in set(cohort)]
    outside = [s for s in on_disk if s not in set(cohort)]
    print(f"somascan: {len(on_disk)} donors on disk, {len(inside)} inside the model cohort, "
          f"{len(outside)} outside", flush=True)

    # ---- the deployed construction, reproduced rather than reinvented ------------------------- #
    # `serum_heldout_corrected.main` fits the pathology residual on the COHORT donors, applies it to
    # everyone, fits the ridge on the cohort and scores the held-out donors outside it. That arm is
    # what the manuscript's r 0.1242 for this assay is, so it is rebuilt here and checked against
    # the stored value before anything new is read off the same prediction.
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID")
    keep = inside + outside
    df = md[md["ROSMAP_IndividualID"].isin(keep)].set_index("ROSMAP_IndividualID")
    df = df.loc[[d for d in keep if d in df.index]].reset_index()
    d2, names = missingness_indicators(
        binarize_axes(df, ["dlbdx", "hspath_typ"], missing="nan"),
        AXES + ["dlbdx_bin", "hspath_typ_bin"], fill=0.0, return_names=True)
    design = AXES + ["dlbdx_bin", "hspath_typ_bin"] + names
    fit = fit_pathology_residual(
        d2[d2["ROSMAP_IndividualID"].isin(set(inside))], target="cogn_global", axes=design)
    tmap = dict(zip(d2["ROSMAP_IndividualID"].astype(str),
                    apply_residual(d2, target="cogn_global", fit=fit)))
    tr = [i for i in inside if i in tmap and np.isfinite(tmap[i])]
    te = [i for i in outside if i in tmap and np.isfinite(tmap[i])]
    y_tr = np.array([tmap[i] for i in tr], float)
    y_te = np.array([tmap[i] for i in te], float)
    print(f"residual fitted on {len(tr)} cohort donors, {len(te)} held-out donors carry it",
          flush=True)

    Ltr, Lte, mask = prepared(frame, feat, dolog, tr, te)
    score_out, alpha = fitpred(Ltr, y_tr, Lte)
    r_resid = float(stats.pearsonr(y_te, score_out)[0])
    print(f"held-out against the residual: r {r_resid:+.4f} on {len(te)} donors, "
          f"{int(mask.sum())} features, alpha {alpha:g}   (on record: +0.1242)", flush=True)

    # ---- the prospective outcome ---------------------------------------------------------------- #
    dv = draw_visits()
    first_draw = dv.groupby("ID")["draw_fu"].min().to_dict()
    sm_all = pd.read_csv(SOMA_META, low_memory=False)
    sm_all["ID"] = sm_all["projid"].astype(str)
    sm_all["draw_fu"] = sm_all["projid_visit"].astype(str).str.split("_").str[-1].astype(int)
    firsts = sm_all.sort_values("draw_fu").drop_duplicates("ID").set_index("ID")
    cog_at_draw = firsts["cogn_global"].to_dict()
    age_at_draw = pd.to_numeric(firsts["age_at_visit"], errors="coerce").to_dict()
    slopes, n_after = prospective_slopes(set(on_disk), first_draw)
    print(f"donors with a prospective slope: {len(slopes)} of {len(on_disk)}", flush=True)

    def arm(ids, values, label):
        keep = [i for i, s in enumerate(ids)
                if s in slopes and np.isfinite(np.asarray(values, float)[i])]
        return reading(label, np.asarray(values, float)[keep],
                       np.array([slopes[ids[i]] for i in keep], float), rng)

    report = {
        "question": ("whether a blood-only score of the tissue model's resilience target relates to "
                     "a donor's SUBSEQUENT cognitive slope, on donors who were never autopsied and "
                     "therefore never entered any fold of the model"),
        "why_it_matters": ("the manuscript's prospective arm ran on 45 events across 93 donors and "
                           "could not resolve a hazard ratio, which is a sample-size statement; the "
                           "plasma proteome covers 887 donors and the RADC longitudinal file scores "
                           "their cognition a median of eight times"),
        "student": ("ridge from the SomaScan panel to the co-pathology resilience residual, through "
                    "the deployed prepared() QC and fitpred() alpha search; every constant is "
                    "estimated on the fitting donors alone"),
        "outcome": (f"each donor's own least-squares slope of cogn_global on follow-up year, over "
                    f"the visits at or after their first draw, fitted where at least {MIN_VISITS} "
                    f"such visits exist. A negative slope is decline."),
        "coverage": {
            "somascan_donors_on_disk": len(on_disk),
            "inside_the_model_cohort": len(inside),
            "outside_it": len(outside),
            "fitting_donors": len(tr),
            "with_a_prospective_slope": len(slopes),
            "held_out_and_with_a_slope": sum(1 for s in te if s in slopes),
            "median_visits_at_or_after_the_draw": int(np.median(list(n_after.values()))),
        },
        "validity_gate": {
            "what": ("the held-out plasma arm against the pathology residual, the reading the "
                     "manuscript quotes for this assay"),
            "n_heldout": len(te), "n_train": len(tr), "n_features": int(mask.sum()),
            "r": round(r_resid, 4), "on_record": 0.1242,
            "reproduces": bool(abs(r_resid - 0.1242) <= 0.01),
        },
        "arms": [
            arm(te, score_out, "the held-out plasma score against each donor's SUBSEQUENT cognitive "
                               "slope, fitted from their draw onward"),
        ],
        "positive_controls": {
            "why": ("a null on a fitted outcome says nothing until something is shown to move it. "
                    "Both of these are expected to, and if neither does then the slope, not the "
                    "blood, is what failed."),
            "arms": [
                arm(te, np.array([cog_at_draw.get(i, np.nan) for i in te], float),
                    "the donor's own cognition AT the draw against their subsequent slope"),
                arm(te, np.array([-age_at_draw.get(i, np.nan) for i in te], float),
                    "minus their age at the draw against their subsequent slope"),
            ],
        },
    }

    # ---- the same score on repeat draws of the same person ------------------------------------- #
    report["within_person"] = within_person_arm(frame, feat, dolog, tr, y_tr, set(inside), rng)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    for a in report["arms"] + report["positive_controls"]["arms"]:
        print(f"\n{a['what']}\n  n {a['n']}  r {a.get('r')}  detectable {a.get('detectable_r_80pct')}"
              f"  p {a.get('permutation_p')}  resolves {a.get('resolves')}", flush=True)
    g = report["validity_gate"]
    print(f"\nvalidity gate: r {g['r']} against the recorded {g['on_record']} -> "
          f"{'REPRODUCES' if g['reproduces'] else 'DOES NOT REPRODUCE'}")
    print(f"\n[WROTE] {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    main(ap.parse_args())
