"""Cognitive resilience read from chromatin accessibility, in the 92 PFC donors who carry it.

WHY THIS LAYER AND WHY NOW. EXP-406 established that the model's reading of the pathology-adjusted
residual holds from the last year of life back past ten years among the donors carrying most
pathology. A decade-durable property is a claim about something stable, and expression measured at
death is the least stable layer this project has. Chromatin accessibility is the regulatory state
underneath it, and ROSMAP assayed it in the SAME people: 111 donors in the multiome resource, every
one of them inside the 516-donor modelling cohort, and 92 of them in prefrontal cortex.

WHAT PARTIAL COVERAGE MEANS HERE. 92 of 516 is the sample this assay has, not a defect in it. Every
figure below is computed on those 92 donors and reported beside the correlation 92 donors resolve,
which is about 0.288 at eighty percent power. Nothing is read against the full-cohort denominator.

THE PIPELINE, and every constant in it is estimated on training donors alone. PFC nuclei are summed
per donor over the 1,010,153 cCREs, converted to counts per million and log-transformed, then passed
through the deployed `prepared` detection and variance filter and the deployed `fitpred` inner-CV
ridge, so this arm is scored by the same apparatus as every blood arm rather than a new one.

THE POSITIVE CONTROL IS NOT OPTIONAL. A null on 92 donors says nothing until the block is shown to
carry something. Global pathology burden is read from the same block on the same donors and on the
same folds, and it is the reading any claim about the residual has to be placed beside.

RUN: .venv/bin/python -u scripts/connection/modalities/chromatin_resilience_arm.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.blood_assay_fusion import prepared  # noqa: E402
from scripts.connection.modalities.build_blood_defined_resilience_score import (  # noqa: E402
    _fixed_resilience_target,
)
from scripts.connection.modalities.serum_heldout_corrected import fitpred  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

ATAC = ("/host/milan/tank/Joon/__datasets/ROSMAP/multiome_xiong2025/"
        "snATAC_cCRE_Matrix.1217165_Cells×1010153_cCREs_July7_2025.h5ad")
META = ROOT / "data/metadata_ROSMAP/metadata.csv"
OUT = ROOT / "outputs/canonical/chromatin_resilience_arm.json"
CHUNK = 25000
N_PERM = 2000


def detectable_r(n: int, power: float = 0.80, alpha: float = 0.05) -> float:
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(np.tanh(z / np.sqrt(n - 3)))


def pseudobulk(region: str) -> pd.DataFrame:
    """One row per donor, summed over that donor's nuclei in `region`, then CPM and log1p."""
    a = ad.read_h5ad(ATAC, backed="r")
    obs = a.obs[["ROSMAP_IndividualID", "BrainRegion"]].astype(str)
    take = np.flatnonzero((obs["BrainRegion"] == region).to_numpy())
    donors = obs["ROSMAP_IndividualID"].to_numpy()[take]
    ids = sorted(set(donors))
    pos = {d: i for i, d in enumerate(ids)}
    out = np.zeros((len(ids), a.shape[1]), dtype=np.float64)
    for start in range(0, len(take), CHUNK):
        idx = take[start:start + CHUNK]
        X = a[idx].X
        X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)
        rows = np.array([pos[d] for d in donors[start:start + CHUNK]])
        # one scatter-add per chunk: a [n_donor, n_chunk] indicator times the chunk
        M = sp.csr_matrix((np.ones(len(rows)), (rows, np.arange(len(rows)))),
                          shape=(len(ids), len(rows)))
        out += np.asarray((M @ X).todense())
        print(f"  summed {min(start + CHUNK, len(take)):>7} of {len(take)} {region} nuclei",
              flush=True)
    tot = out.sum(1, keepdims=True)
    tot[tot == 0] = 1.0
    return pd.DataFrame(np.log1p(out / tot * 1e6), index=ids)


def reading(label: str, pred: np.ndarray, y: np.ndarray, rng) -> dict:
    n = len(y)
    if n < 10 or pred.std() == 0 or y.std() == 0:
        return {"what": label, "n": n, "r": None, "detectable_r_80pct": round(detectable_r(n), 4)}
    r = float(np.corrcoef(pred, y)[0, 1])
    null = np.array([np.corrcoef(rng.permutation(pred), y)[0, 1] for _ in range(N_PERM)])
    return {
        "what": label, "n": n, "r": round(r, 4),
        "detectable_r_80pct": round(detectable_r(n), 4),
        "permutation_p": round(float((np.abs(null) >= abs(r)).mean()), 4),
        "null_p95_abs": round(float(np.percentile(np.abs(null), 95)), 4),
        "resolves": bool(abs(r) >= detectable_r(n)),
    }


def out_of_fold(frame: pd.DataFrame, feat: list, ids: list, y: np.ndarray,
                folds: np.ndarray) -> tuple:
    pred = np.full(len(ids), np.nan)
    n_feat = []
    for f in sorted(set(folds.tolist())):
        te = folds == f
        tr = ~te
        if te.sum() < 3 or tr.sum() < 10:
            continue
        Xtr, Xte, mask = prepared(frame, feat, False,
                                  [ids[i] for i in np.flatnonzero(tr)],
                                  [ids[i] for i in np.flatnonzero(te)])
        n_feat.append(int(mask.sum()))
        pred[te] = fitpred(Xtr, y[tr], Xte)[0]
        print(f"  fold {f}: {int(tr.sum())} train, {int(te.sum())} held out, "
              f"{int(mask.sum())} cCREs survive", flush=True)
    return pred, n_feat


def main(args) -> None:
    rng = np.random.default_rng(42)
    splits = load_splits(str(ROOT / "outputs/splits.json"))
    fold_of = {}
    for i, f in enumerate(splits["folds"]):
        for s in f["val"]:
            fold_of[str(s)] = i

    print(f"summing {args.region} nuclei per donor", flush=True)
    pb = pseudobulk(args.region)
    ids = [d for d in pb.index if d in fold_of]
    print(f"{len(pb)} donors in {args.region}, {len(ids)} of them in the modelling cohort",
          flush=True)

    y, design, n_ols = _fixed_resilience_target(ids)
    y = np.asarray(y, float)
    keep = np.isfinite(y)
    ids = [s for s, k in zip(ids, keep) if k]
    y = y[keep]
    pb = pb.loc[ids]
    feat = list(pb.columns)
    folds = np.array([fold_of[s] for s in ids])
    print(f"{len(ids)} donors carry the residual, fitted over them on {len(design)} design columns",
          flush=True)

    pred, n_feat = out_of_fold(pb, feat, ids, y, folds)
    ok = np.isfinite(pred)

    md = pd.read_csv(META, low_memory=False)
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.drop_duplicates("ROSMAP_IndividualID").set_index("ROSMAP_IndividualID")
    gpath = np.array([float(md.at[s, "gpath"]) if s in md.index
                      and pd.notna(md.at[s, "gpath"]) else np.nan for s in ids])
    gok = np.isfinite(gpath)
    pred_g, _ = out_of_fold(pb, feat, [ids[i] for i in np.flatnonzero(gok)],
                            gpath[gok], folds[gok])
    gfin = np.isfinite(pred_g)

    report = {
        "question": (f"whether cognitive resilience is readable from chromatin accessibility in the "
                     f"{args.region} donors who carry it"),
        "why_this_layer": ("EXP-406 found the model's reading of the residual holds from the last "
                           "year of life back past ten years in the donors carrying most pathology. "
                           "Chromatin is the regulatory layer under expression and is assayed in "
                           "the same people, so it is where a decade-durable property would sit."),
        "coverage": {
            "donors_in_region": int(len(pb)),
            "donors_scored": int(ok.sum()),
            "n_cCREs_offered": len(feat),
            "cCREs_surviving_per_fold": n_feat,
            "residual_ols_fitted_on": n_ols,
            "what_partial_coverage_means": (
                f"{int(ok.sum())} of the 516 modelling donors is the sample this assay has. Every "
                f"figure is computed on those donors and quoted beside what they resolve."),
        },
        "arms": [
            reading("chromatin against cognitive resilience, out of fold",
                    pred[ok], y[ok], rng),
        ],
        "positive_control": reading(
            "the same block against global pathology burden, the reading any null here is placed "
            "beside", pred_g[gfin], gpath[gok][gfin], rng),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    for a in report["arms"] + [report["positive_control"]]:
        print(f"\n{a['what']}\n  n {a['n']}  r {a.get('r')}  detectable "
              f"{a.get('detectable_r_80pct')}  p {a.get('permutation_p')}  "
              f"resolves {a.get('resolves')}", flush=True)
    print(f"\n[WROTE] {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--region", default="PFC")
    main(ap.parse_args())
