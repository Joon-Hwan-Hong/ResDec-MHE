"""Shared loaders for Build D, brain as the DISCOVERY INSTRUMENT.

Every helper here is READ-ONLY against the main checkout and the dataset tree. Nothing in this
module touches the serum matrix and the resilience residual at the same time, so importing it
cannot create the circularity the build exists to avoid.

SCALE, per dataset and never per assay family:
  * Metabolon serum peak areas are RAW and get a log;
  * the SRM brain panel is ALREADY log-scale and must not be logged again.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.residualization import (  # noqa: E402
    apply_residual,
    binarize_axes,
    fit_pathology_residual,
    missingness_indicators,
)

DATA = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
RESULTS = Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/discovery")
KEGG_DIR = RESULTS / "kegg"

# copath_all, taken from the build command in the head comment of
# configs/resdec_mhe/cogn_residual/copath_all.yaml. The axes list is a contract there, not a comment.
AXES = ["gpath", "cvda_4gp2", "caa_4gp", "arteriol_scler", "tdp_st4", "ci_num2_gct", "ci_num2_mct"]
BINARIZE = ["dlbdx", "hspath_typ"]

SRM_META = {
    "sample_id", "sample_num", "plate", "plate_row", "plate_col", "plate_well", "subject.id",
    "isControl", "sample.type", "Unnamed: 0", "Replicate.Name",
}

ALPHAS = np.logspace(-1, 6, 29)
SEED = 42
MIN_DETECT = 0.50
MIN_SD = 0.10


def cohort_ids() -> set[str]:
    """The 516 donors the snRNA model was fitted on. Everyone else is held out."""
    npz = np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)
    return {str(s) for s in npz["subject_ids"]}


def metadata() -> pd.DataFrame:
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    return md.drop_duplicates("ROSMAP_IndividualID")


def residual_target(donor_ids: list[str], train_ids: set[str]) -> dict[str, float]:
    """copath_all resilience residual, fitted on TRAINING donors only and applied to all.

    donor_ids fixes the row order handed to the residualizer; train_ids is the subset whose rows
    the regression coefficients are estimated from.
    """
    md = metadata()
    df = md[md["ROSMAP_IndividualID"].isin(set(donor_ids))].set_index("ROSMAP_IndividualID")
    df = df.loc[[d for d in donor_ids if d in df.index]].reset_index()
    d2, ind_names = missingness_indicators(
        binarize_axes(df, BINARIZE, missing="nan"),
        AXES + ["dlbdx_bin", "hspath_typ_bin"],
        fill=0.0,
        return_names=True,
    )
    design = AXES + ["dlbdx_bin", "hspath_typ_bin"] + ind_names
    fit = fit_pathology_residual(
        d2[d2["ROSMAP_IndividualID"].isin(train_ids)], target="cogn_global", axes=design
    )
    values = apply_residual(d2, target="cogn_global", fit=fit)
    return dict(zip(d2["ROSMAP_IndividualID"].astype(str), values))


def load_srm() -> tuple[pd.DataFrame, list[str]]:
    """SRM brain panel indexed by individualID. Values are already log-scale, so no transform."""
    clin = pd.read_csv(DATA / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {
        int(p): str(i)
        for p, i in zip(clin["projid"], clin["individualID"].astype(str))
        if pd.notna(p) and str(i) != "nan"
    }
    sr = pd.read_csv(DATA / "brain_proteomics_srm/srm_data_1226.txt", sep="\t", low_memory=False)
    sr = sr[sr["isControl"] != True].copy()  # noqa: E712
    sr["ID"] = sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    proteins = [c for c in sr.columns if c not in SRM_META]
    return sr, proteins


def load_serum() -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    """Metabolon serum panel indexed by individualID, plus the chemical annotation sheet.

    Returns the RAW peak-area frame. Logging and QC happen downstream, on training donors only.
    """
    P = DATA / "serum_metabolomics_metabolon"
    mb = pd.read_csv(
        P / "SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025 PEAK AREA DATA.csv",
        low_memory=False,
    )
    bs = pd.read_csv(
        P / "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv", low_memory=False
    )
    ann = pd.read_excel(
        P / "DATA DICTIONARY SERUM DUKE-0308-19ML+ Data Tables_RECURATED Aug2025.xlsx",
        sheet_name="Chemical Annotation",
    )
    ann["CHEM_ID"] = ann["CHEM_ID"].astype(str).str.strip()
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    mb["ID"] = mb["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    mb = mb[mb["ID"].notna()].drop_duplicates("ID")
    mb = mb.set_index(mb["ID"].astype(str))
    feat = [str(c) for c in mb.select_dtypes(include=[np.number]).columns]
    return mb, feat, ann


def serum_matrices(mb: pd.DataFrame, feat: list[str], train: list[str], test: list[str]):
    """Log + training-only below-detection imputation + training-only QC.

    Identical to the pipeline behind the registered whole-panel figure so the comparator in this
    build is the same quantity: half of the smallest positive TRAINING value stands in for a
    missing or non-positive reading, the log follows, and the QC mask is estimated on training
    donors and applied unchanged to the held-out donors.
    """
    raw_tr = mb.loc[train, feat].to_numpy(float)
    raw_te = mb.loc[test, feat].to_numpy(float)
    detect = np.array(
        [np.mean(np.isfinite(raw_tr[:, j]) & (raw_tr[:, j] > 0)) for j in range(raw_tr.shape[1])]
    )
    halfmin = np.empty(raw_tr.shape[1])
    for j in range(raw_tr.shape[1]):
        g = raw_tr[:, j][np.isfinite(raw_tr[:, j]) & (raw_tr[:, j] > 0)]
        halfmin[j] = (g.min() / 2.0) if g.size else 1.0

    def prep(X):
        X = X.copy()
        for j in range(X.shape[1]):
            bad = (~np.isfinite(X[:, j])) | (X[:, j] <= 0)
            if bad.any():
                X[bad, j] = halfmin[j]
        return np.log(X)

    L_tr, L_te = prep(raw_tr), prep(raw_te)
    ok = np.isfinite(L_tr).all(0) & np.isfinite(L_te).all(0) & (detect >= MIN_DETECT) & (L_tr.std(0) >= MIN_SD)
    return L_tr, L_te, ok


def bh(ps) -> np.ndarray:
    ps = np.asarray(ps, dtype=float)
    m = len(ps)
    order = np.argsort(ps)
    q = np.empty(m)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        prev = min(prev, ps[i] * m / (m - rank))
        q[i] = prev
    return q


def _ridge_path_coef(A: np.ndarray, y: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    """Ridge coefficients for every alpha at once. A and y must already be centred. Returns p x n_alpha."""
    U, d, Vt = np.linalg.svd(A, full_matrices=False)
    Uy = U.T @ y
    scale = d[:, None] / (d[:, None] ** 2 + alphas[None, :])
    return Vt.T @ (scale * Uy[:, None])


def fitpred(Ztr: np.ndarray, ytr: np.ndarray, Zte: np.ndarray, seed: int = SEED):
    """Inner-CV alpha on training donors, then one prediction of the held-out donors.

    An SVD ridge path rather than a loop of sklearn fits, because the size-matched random control
    needs thousands of these and a loop of separate fits is not affordable. This is a REASSOCIATION
    of fitpred_sklearn below, not a method change, and step 3 asserts the two agree on the real arms
    before it trusts this one for the control.
    """
    inner = list(KFold(5, shuffle=True, random_state=seed).split(Ztr))
    err = np.zeros(len(ALPHAS))
    for itr, iva in inner:
        A = Ztr[itr]
        mu = A.mean(0)
        ymu = ytr[itr].mean()
        coef = _ridge_path_coef(A - mu, ytr[itr] - ymu, ALPHAS)
        pred = (Ztr[iva] - mu) @ coef + ymu
        err += ((pred - ytr[iva][:, None]) ** 2).sum(0)
    best = float(ALPHAS[int(np.argmin(err))])
    mu = Ztr.mean(0)
    ymu = ytr.mean()
    coef = _ridge_path_coef(Ztr - mu, ytr - ymu, np.array([best]))[:, 0]
    return (Zte - mu) @ coef + ymu, best


def fitpred_sklearn(Ztr: np.ndarray, ytr: np.ndarray, Zte: np.ndarray, seed: int = SEED):
    """The registered serum arms' exact code path, kept as the reference fitpred is checked against."""
    inner = list(KFold(5, shuffle=True, random_state=seed).split(Ztr))
    best_a, best = ALPHAS[0], np.inf
    for al in ALPHAS:
        s = 0.0
        for itr, iva in inner:
            m = Ridge(alpha=al).fit(Ztr[itr], ytr[itr] - ytr[itr].mean())
            s += float(((m.predict(Ztr[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
        if s < best:
            best, best_a = s, al
    ymu = ytr.mean()
    return Ridge(alpha=best_a).fit(Ztr, ytr - ymu).predict(Zte) + ymu, float(best_a)
