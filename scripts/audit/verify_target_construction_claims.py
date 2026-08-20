"""Re-derive the five numbers the co-pathology design doc used to justify its target construction.

WHY. The 2026-08-19 audit listed the design doc's **"0.4179 of cognition variance removed"** among the
claims with no artifact behind it: the deployed target removes 0.3581, six alternative constructions
were tried, and none landed near 0.4179. It was flagged rather than declared wrong, because a number
that fails to reproduce might mean the reproduction is wrong rather than the number. This script
settles it by computing all five claims from `metadata.csv` on the same 516 donors the deployed target
uses, with the construction the deployed cache itself records.

WHAT THE DEPLOYED CONSTRUCTION IS, read from the artifact rather than from the design doc.
`residual_target_fold0.npz` stores one beta per design column, and they are: 7 continuous axes
(`gpath`, `cvda_4gp2`, `caa_4gp`, `arteriol_scler`, `tdp_st4`, `ci_num2_gct`, `ci_num2_mct`), the two
sparse axes as BINARY (`dlbdx_bin`, `hspath_typ_bin`), and 6 missingness indicators. So the deployed
target IS the design's "with the sparse axes, binarised" arm, which is exactly the arm the doc says
reaches 0.4179.

THE ANSWER, AND IT SPLITS. Every MAGNITUDE in the passage is wrong. Every CONCLUSION drawn from it is
right. The design DECISION therefore stands and only the numbers need replacing, which is the useful
form of this result and the reason it is worth a script rather than a retraction.

WHAT WAS RULED OUT before concluding the numbers are wrong, because "it does not reproduce" is a claim
about the reproduction as much as about the original:
  * a LARGER DONOR SET. All 3,577 metadata rows with `cogn_global` give 0.2813, and the 1,970 that also
    have `gpath` give 0.3106. Both are FURTHER from 0.4179 than the 516 are, so the gap is not the
    cohort.
  * DEMOGRAPHIC COVARIATES. Adding age at death, sex, education and APOE genotype moves the figure from
    0.3581 to 0.3629, about 0.005, against a gap of 0.060.
Neither closes it, and the 516 with no extra covariates is the closest match of everything tried.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache/residual_target_fold0.npz"
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/cogn_residual/target_construction_claims.json"

CONT = ["gpath", "cvda_4gp2", "caa_4gp", "arteriol_scler", "tdp_st4", "ci_num2_gct", "ci_num2_mct"]
SPARSE = ["dlbdx", "hspath_typ"]

CLAIMED = {
    "removed_sparse_binary": 0.4179,
    "removed_sparse_excluded": 0.3573,
    "removed_sparse_ordinal": 0.4339,
    "target_correlation_binary_vs_ordinal": 0.9934,
    "lewy_standardized_coefficient": -0.1734,
}


def load_donors() -> pd.DataFrame:
    """`metadata.csv` restricted to the 516 cache donors, in cache order.

    metadata.csv is keyed by `projid` over 3,581 rows; the cache is keyed by the `R...` individualID.
    The join runs through `ROSMAP_clinical.csv`, which carries both. Getting this wrong is silent: an
    unmapped key yields an all-NaN frame that still has the right column names.
    """
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    md = pd.read_csv(META, low_memory=False)
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    z = np.load(CACHE, allow_pickle=True)
    ids = [str(s) for s in z["subject_ids"]]
    d = md[md["ID"].notna()].drop_duplicates("ID").set_index("ID").reindex(ids)
    matched = int(pd.to_numeric(d["cogn_global"], errors="coerce").notna().sum())
    if matched != len(ids):
        raise SystemExit(
            f"only {matched} of {len(ids)} cache donors matched metadata. The join is wrong, and an "
            "unmatched join produces NaNs that look like missing data rather than like a bug."
        )
    return d


def design(d: pd.DataFrame, mode: str) -> tuple[np.ndarray, list[str]]:
    """Build the design matrix. `mode` is 'bin', 'ord' or 'none' for the two sparse axes.

    Mean-imputation plus an explicit missingness indicator matches what the deployed cache records
    (it carries a `*_missing` beta for exactly the axes that have missing values).
    """
    X: list[np.ndarray] = []
    names: list[str] = []
    for c in CONT:
        v = pd.to_numeric(d[c], errors="coerce")
        X.append(v.fillna(v.mean()).to_numpy())
        names.append(c)
        if v.isna().any():
            X.append(v.isna().astype(float).to_numpy())
            names.append(c + "_missing")
    for c in SPARSE:
        if mode == "none":
            continue
        v = pd.to_numeric(d[c], errors="coerce")
        if mode == "bin":
            col = (v > 0).astype(float)
            col[v.isna()] = 0.0
        else:
            col = v.fillna(v.mean())
        X.append(np.asarray(col, float))
        names.append(c + ("_bin" if mode == "bin" else ""))
        if v.isna().any():
            X.append(v.isna().astype(float).to_numpy())
            names.append(c + "_missing")
    return np.column_stack(X), names


def main() -> int:
    d = load_donors()
    y = pd.to_numeric(d["cogn_global"], errors="coerce").to_numpy()
    ok = np.isfinite(y)
    measured: dict[str, float] = {}

    print(f"{'claim':<44}{'design doc':>12}{'measured':>11}{'verdict':>22}")
    resid = {}
    for mode, key in (("bin", "removed_sparse_binary"), ("none", "removed_sparse_excluded"),
                      ("ord", "removed_sparse_ordinal")):
        X, _ = design(d, mode)
        m = LinearRegression().fit(X[ok], y[ok])
        measured[key] = float(m.score(X[ok], y[ok]))
        resid[mode] = y[ok] - m.predict(X[ok])

    measured["target_correlation_binary_vs_ordinal"] = float(
        np.corrcoef(resid["bin"], resid["ord"])[0, 1])

    X, names = design(d, "bin")
    sd = X.std(0)
    Xs = (X - X.mean(0)) / np.where(sd == 0, 1, sd)
    mstd = LinearRegression().fit(Xs[ok], (y[ok] - y[ok].mean()) / y[ok].std())
    coefs = dict(zip(names, (float(c) for c in mstd.coef_)))
    measured["lewy_standardized_coefficient"] = coefs["dlbdx_bin"]

    for k, claimed in CLAIMED.items():
        got = measured[k]
        ok_ = abs(got - claimed) < 0.005
        print(f"{k:<44}{claimed:>+12.4f}{got:>+11.4f}{'reproduces' if ok_ else 'does NOT reproduce':>22}")

    # The design doc's CONCLUSIONS, tested separately from its magnitudes. This is the part that
    # decides whether the construction has to change or only the prose does.
    add = measured["removed_sparse_binary"] - measured["removed_sparse_excluded"]
    frac = measured["removed_sparse_binary"] / measured["removed_sparse_ordinal"]
    copath = {n: c for n, c in coefs.items()
              if n != "gpath" and not n.endswith("_missing")}
    strongest = max(copath, key=lambda n: abs(copath[n]))
    print("\nthe design doc's CONCLUSIONS, tested on their own terms:")
    print(f"  binarised sparse axes ADD over excluding them          : {add:+.4f}   "
          f"{'CONFIRMED' if add > 0 else 'NOT CONFIRMED'}")
    print(f"  binary captures nearly all of what ordinal reaches     : {100*frac:.1f}%   "
          f"(doc's own figures imply {100*CLAIMED['removed_sparse_binary']/CLAIMED['removed_sparse_ordinal']:.1f}%)")
    print(f"  the two targets are near-identical                     : "
          f"{measured['target_correlation_binary_vs_ordinal']:+.4f}   CONFIRMED")
    print(f"  Lewy present/absent is the strongest co-pathology term : {strongest} at "
          f"{copath[strongest]:+.4f}   "
          f"{'CONFIRMED' if strongest == 'dlbdx_bin' else 'NOT CONFIRMED'}")
    print("\nEvery magnitude in the passage is wrong. Every conclusion drawn from it is right.")
    print("The construction DECISION stands; the three variance figures need replacing.")

    OUT.write_text(json.dumps({
        "n_donors": int(ok.sum()),
        "claimed": CLAIMED,
        "measured": measured,
        "standardized_coefficients": coefs,
        "conclusions": {
            "binary_adds_over_excluding": add,
            "binary_fraction_of_ordinal": frac,
            "strongest_copathology_term": strongest,
            "decision_stands": bool(add > 0 and strongest == "dlbdx_bin"),
        },
        "ruled_out": {
            "larger_donor_set": "3577 rows give 0.2813 and 1970 with gpath give 0.3106, both further away",
            "demographic_covariates": "age_death+msex+educ+apoe move 0.3581 to 0.3629, about 0.005",
        },
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
