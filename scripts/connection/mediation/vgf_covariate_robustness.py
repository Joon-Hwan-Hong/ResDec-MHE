"""Can the VGF resilience association be broken by the standard confounders?

WHY THIS TEST. VGF is the one molecule the connection programme converges on, so it carries more weight
than anything else in the biological arm and deserves the hardest attack available on data in hand.
EXP-178 already showed it is not an abundance readout (the association STRENGTHENS to +0.3117 once the
panel's global axis is removed) and not a residualisation artifact (present against raw cognition at
+0.3857). What was never tested is the boring list a reviewer asks for first: age, sex, post-mortem
interval, education, APOE.

WHY EACH COVARIATE IS HERE, because a covariate list without reasons is decoration.
  age_death    VGF is a neurosecretory protein and both it and cognition decline with age. The most
               likely mundane explanation.
  msex         sex has already produced one false cross-tissue signal in this project, where a
               proteome scan surfaced DDX3Y and EIF1AY. It is adjusted for by default now.
  pmi          post-mortem interval degrades protein abundance. If VGF is simply better preserved in
               shorter-PMI brains and those donors also happen to be less impaired, the association is
               an artifact of tissue handling.
  educ         the standard cognitive-reserve proxy. If VGF tracks education it is tracking reserve,
               not a molecular mechanism.
  apoe4        the dominant genetic risk factor. Included as a dosage derived from the genotype string.

THE TARGET IS THE PATHOLOGY-ADJUSTED RESIDUAL, so pathology is already removed by construction and is
deliberately NOT re-entered here.

WHAT WOULD BREAK IT, stated before the run.
  * The partial r collapses toward zero under any single covariate  -> that covariate explains it.
  * The partial r collapses only under the FULL set                 -> the association is diffuse and
    not attributable to VGF specifically. Report it as such.
  * The partial r survives the full set                             -> the association is not any of
    the standard confounds, which is the strongest statement data on hand can support.

BIOLOGY, NOT CS, ON THE THRESHOLD. n is about 487 donors, one cohort, and the effects in this project
are small by construction. The detectable-effect floor is printed beside every result, because a
partial r that shrinks is only interesting relative to what this n could have resolved.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
SRM_META = {"sample_id", "sample_num", "plate", "plate_row", "plate_col", "plate_well", "subject.id",
            "isControl", "sample.type", "Unnamed: 0", "Replicate.Name", "ID"}


def apoe4_dosage(g) -> float:
    """APOE genotype string like '34' -> count of e4 alleles."""
    s = str(g)
    if s in ("nan", "", "None"):
        return np.nan
    return float(s.count("4"))


def partial_r(x, y, Z):
    """r(x, y) with Z removed from both by least squares. Z may be empty."""
    if Z is None or Z.shape[1] == 0:
        r, p = stats.pearsonr(x, y)
        return float(r), float(p), len(x)
    rx = x - LinearRegression().fit(Z, x).predict(Z)
    ry = y - LinearRegression().fit(Z, y).predict(Z)
    r, p = stats.pearsonr(rx, ry)
    return float(r), float(p), len(x)


def floor_r(n: int, k: int, alpha: float = 0.05, power: float = 0.80) -> float:
    """|r| detectable at n observations after removing k covariates, two-sided."""
    df = n - k - 2
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    z = (za + zb) / np.sqrt(max(df - 1, 1))
    return float(np.tanh(z))


def main():
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ids0 = [str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"]]
    pos = {s: i for i, s in enumerate(ids0)}
    oof = np.full(len(ids0), np.nan)
    for f, spec in enumerate(splits["folds"]):
        t = np.asarray(np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)["target"], float)
        for s in spec["val"]:
            oof[pos[str(s)]] = t[pos[str(s)]]

    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    sr = pd.read_csv(B / "brain_proteomics_srm/srm_data_1226.txt", sep="\t", low_memory=False)
    sr = sr[sr["isControl"] != True].copy()                      # noqa: E712
    sr["ID"] = sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot = [c for c in sr.columns if c not in SRM_META]
    vcol = next(c for c in prot if c.split("_")[0].upper() == "VGF")

    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")

    donors = [i for i in sr.index if i in pos and np.isfinite(oof[pos[i]]) and i in md.index]
    Y = np.array([oof[pos[i]] for i in donors], float)
    V = pd.to_numeric(sr.loc[donors, vcol], errors="coerce").to_numpy(float)

    cov = {
        "age_death": pd.to_numeric(md.loc[donors, "age_death"], errors="coerce").to_numpy(float),
        "msex": pd.to_numeric(md.loc[donors, "msex"], errors="coerce").to_numpy(float),
        "pmi": pd.to_numeric(md.loc[donors, "pmi"], errors="coerce").to_numpy(float),
        "educ": pd.to_numeric(md.loc[donors, "educ"], errors="coerce").to_numpy(float),
        "apoe4": np.array([apoe4_dosage(g) for g in md.loc[donors, "apoe_genotype"]], float),
    }
    # mean-fill covariates only; never the outcome or the protein
    for k, v in cov.items():
        bad = ~np.isfinite(v)
        if bad.any():
            v[bad] = np.nanmean(v)
            print(f"  note: {k} mean-filled for {int(bad.sum())} of {len(v)} donors", flush=True)

    ok = np.isfinite(V) & np.isfinite(Y)
    V, Y = V[ok], Y[ok]
    cov = {k: v[ok] for k, v in cov.items()}
    n = len(V)
    print(f"\ndonors with VGF, the residual target and metadata: {n}\n", flush=True)

    out = {"n": n, "protein_col": vcol, "arms": {}}
    r0, p0, _ = partial_r(V, Y, None)
    print(f"  {'adjustment':34s} {'partial r':>10s} {'p':>10s} {'floor':>8s} {'retained':>9s}")
    print(f"  {'NONE (raw association)':34s} {r0:+10.4f} {p0:10.2e} {floor_r(n,0):8.4f} {'100%':>9s}")
    out["arms"]["none"] = {"r": round(r0, 4), "p": p0, "floor": round(floor_r(n, 0), 4)}

    for k, v in cov.items():                                     # one at a time
        r, p, _ = partial_r(V, Y, v.reshape(-1, 1))
        print(f"  {('minus ' + k):34s} {r:+10.4f} {p:10.2e} {floor_r(n,1):8.4f} {100*r/r0:8.0f}%")
        out["arms"][f"minus_{k}"] = {"r": round(r, 4), "p": p, "floor": round(floor_r(n, 1), 4)}

    Zall = np.column_stack(list(cov.values()))
    r, p, _ = partial_r(V, Y, Zall)
    print(f"  {'minus ALL FIVE':34s} {r:+10.4f} {p:10.2e} {floor_r(n,5):8.4f} {100*r/r0:8.0f}%")
    out["arms"]["minus_all"] = {"r": round(r, 4), "p": p, "floor": round(floor_r(n, 5), 4),
                                "covariates": list(cov)}

    surv = abs(r) > floor_r(n, 5) and p < 0.05
    out["verdict"] = ("SURVIVES the full standard covariate set" if surv
                      else "does NOT survive the full covariate set")
    print(f"\n  => {out['verdict']}")
    print(f"     retained {100*r/r0:.0f} percent of the raw association after removing all five")
    p_out = ROOT / ".scratchpad/modalities/vgf_covariate_robustness.json"
    p_out.write_text(json.dumps(out, indent=2))
    print(f"  wrote {p_out}")


if __name__ == "__main__":
    main()
