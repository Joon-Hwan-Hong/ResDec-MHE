"""Does the SRM brain protein panel add to the snRNA MODEL? 487 in-cohort donors, the best-powered version.

The serum metabolome adds independent information to the model's composite (partial r +0.1399,
z +2.16, p 0.0348 on 253 in-cohort donors, EXP-160). The SRM panel is a much better-powered test of
the same question -- **487 in-cohort donors against 253** -- and it asks something different, because
SRM is the SAME TISSUE the model is built from. A blood assay adding information is unsurprising; a
second brain assay adding information says the model is leaving brain signal on the table.

Both readouts are out-of-fold on the SAME project folds so neither is advantaged:
  * model      = the canonical stacked composite, `val_predictions_best.npz`, verified against
                 `best_vs_tabpfn_summary.json` (NOT `val_predictions_final.npz`, the final-epoch
                 encoder behind the retracted T2 "+0.0757").
  * SRM        = ridge over the panel, alpha by inner 5-fold CV on the training split only, scored
                 out-of-fold on the same folds. No log (the release is already log-scale and centred);
                 NaNs imputed at the FOLD-WISE training column mean, without using scoring-donor
                 values to set that mean -- the leakage discipline of EXP-160/D542.

Asked as a partial correlation rather than a stacked model, for the reason given in EXP-160: stacking
two predictors and quoting the gain invites optimism unless the stack is itself cross-validated, and
the partial correlation answers "is there independent information" directly with the same null
machinery as every other arm.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, tempfile
from pathlib import Path
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.model_selection import KFold
from scripts.connection.modalities.serum_heldout_corrected import fitpred as _fitpred
ROOT=Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0,str(ROOT))
B=Path("/host/milan/tank/Joon/__datasets/ROSMAP"); D=B/"brain_proteomics_srm"
CACHE=ROOT/"outputs/canonical/cogn_residual/copath_all/cache"
PRED=ROOT/"outputs/canonical/cogn_residual/copath_all/p5_seed42"
ALPHAS=np.logspace(-1,6,29); N_NULL=200
META_COLS={"sample_id","sample_num","plate","plate_row","plate_col","plate_well","subject.id",
           "isControl","sample.type","Unnamed: 0","Replicate.Name"}
def fitpred(Xtr, ytr, Xte):
    """The shared inner-CV ridge, kept under this module's own name for its callers."""
    return _fitpred(Xtr, ytr, Xte)[0]

def partial_r(x,y,C):
    C=np.asarray(C).reshape(len(C),-1)
    rx=x-LinearRegression().fit(C,x).predict(C); ry=y-LinearRegression().fit(C,y).predict(C)
    return float(stats.pearsonr(rx,ry)[0])

def prepare_fold(X, tr, va):
    """Use fresh raw rows and the existing mean/eligibility criteria on training rows only.

    Preprocessing belongs to the outer training fold, as in the source procedure;
    the shared ridge helper retains its existing inner-CV preprocessing boundary.
    No half-minimum, detection threshold or additional variance threshold is used.
    """
    Xtr = np.array(X[tr], dtype=float, copy=True)
    Xva = np.array(X[va], dtype=float, copy=True)
    mu = np.nanmean(Xtr, axis=0)
    for block in (Xtr, Xva):
        rows, cols = np.where(~np.isfinite(block))
        block[rows, cols] = mu[cols]
    keep = np.isfinite(Xtr).all(0) & (Xtr.std(0) > 0)
    return Xtr[:, keep], Xva[:, keep], keep, mu

def predict_oof(X, y, folds):
    """Score the supplied frozen folds without carrying imputations between folds."""
    ps = np.full(len(y), np.nan)
    metadata = []
    for f, (tr, va) in enumerate(folds):
        Xtr, Xva, keep, mu = prepare_fold(X, tr, va)
        ps[va] = fitpred(Xtr, y[tr], Xva)
        metadata.append({
            "fold": f,
            "n_train": int(len(tr)),
            "n_scored": int(len(va)),
            "n_feat": int(keep.sum()),
            "training_indices": tr.tolist(),
            "scoring_indices": va.tolist(),
            "retained_feature_indices": np.flatnonzero(keep).tolist(),
            "training_column_means": mu[keep].tolist(),
            "imputed_training_cells_retained_features": int(
                (~np.isfinite(X[tr][:, keep])).sum()),
            "imputed_scoring_cells_retained_features": int(
                (~np.isfinite(X[va][:, keep])).sum()),
        })
    return ps, metadata

def file_provenance(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT/"outputs/canonical/modalities_snapshot/srm_adds_to_brain_model.json",
        help="Result JSON; use a separate candidate path before canonical promotion.")
    return parser

def write_result(path, out):
    """Replace only the requested result after its complete JSON has been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
            delete=False, encoding="utf-8",
        ) as stream:
            temporary = Path(stream.name)
            json.dump(out, stream, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

def main(argv=None):
    args = build_parser().parse_args(argv)
    rng=np.random.default_rng(42)
    splits=json.loads((ROOT/"outputs/splits.json").read_text())
    ids0=[str(s) for s in np.load(CACHE/"residual_target_fold0.npz",allow_pickle=True)["subject_ids"]]
    pos={s:i for i,s in enumerate(ids0)}
    oof=np.full(len(ids0),np.nan); fold_of=np.full(len(ids0),-1,dtype=int)
    for f,spec in enumerate(splits["folds"]):
        t=np.asarray(np.load(CACHE/f"residual_target_fold{f}.npz",allow_pickle=True)["target"],float)
        for s in spec["val"]: oof[pos[str(s)]]=t[pos[str(s)]]; fold_of[pos[str(s)]]=f
    model={}
    for f in range(5):
        z=np.load(PRED/f"fold{f}"/"val_predictions_best.npz",allow_pickle=True)
        for s,p in zip(z["subject_ids"],z["predictions"]): model[str(s)]=float(p)
    clin=pd.read_csv(B/"metadata/synapse_canonical/ROSMAP_clinical.csv",low_memory=False)
    p2i={int(p):str(i) for p,i in zip(clin["projid"],clin["individualID"].astype(str)) if pd.notna(p) and str(i)!="nan"}
    provenance = {
        "producer": file_provenance(__file__),
        "shared_ridge_helper": file_provenance(
            ROOT/"scripts/connection/modalities/serum_heldout_corrected.py"),
        "splits": file_provenance(ROOT/"outputs/splits.json"),
        "clinical_donor_mapping": file_provenance(
            B/"metadata/synapse_canonical/ROSMAP_clinical.csv"),
        "target_caches": [file_provenance(CACHE/f"residual_target_fold{f}.npz")
                          for f in range(5)],
        "model_prediction_caches": [file_provenance(
            PRED/f"fold{f}"/"val_predictions_best.npz") for f in range(5)],
    }
    out={}
    for fn,label in (("srm_data_1226.txt","SRM_round1_67prot"),("final_srm_data.txt","SRM_round2_119pep")):
        d=pd.read_csv(D/fn,sep="\t",low_memory=False)
        d=d[d["isControl"]!=True].copy()
        d["ID"]=d["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
        d=d[d["ID"].notna()].drop_duplicates("ID").set_index("ID")
        feat=[c for c in d.columns if c not in META_COLS]
        donors=[i for i in d.index if i in pos and i in model and np.isfinite(oof[pos[i]])]
        idx=np.array([pos[i] for i in donors]); y=oof[idx]; fs=fold_of[idx]
        X=d.loc[donors,feat].apply(pd.to_numeric,errors="coerce").to_numpy(float)
        folds=[(np.flatnonzero(fs!=f),np.flatnonzero(fs==f)) for f in range(5)]
        ps, fold_preprocessing = predict_oof(X, y, folds)
        feature_counts = [fold["n_feat"] for fold in fold_preprocessing]
        pm=np.array([model[i] for i in donors])
        rm=float(stats.pearsonr(y,pm)[0]); rs=float(stats.pearsonr(y,ps)[0]); rr=float(stats.pearsonr(pm,ps)[0])
        a=partial_r(ps,y,pm.reshape(-1,1)); b=partial_r(pm,y,ps.reshape(-1,1))
        na=np.array([partial_r(ps,rng.permutation(y),pm.reshape(-1,1)) for _ in range(N_NULL)])
        nb=np.array([partial_r(pm,rng.permutation(y),ps.reshape(-1,1)) for _ in range(N_NULL)])
        out[label]={"n":len(donors),
                    "n_feat":feature_counts[0] if len(set(feature_counts)) == 1 else None,
                    "n_feat_per_fold":feature_counts,
                    "model_r":round(rm,4),"srm_r":round(rs,4),"model_vs_srm_r":round(rr,4),
                    "srm_given_model":{"partial_r":round(a,4),"z":round(float((a-na.mean())/na.std(ddof=1)),3),
                        "p":round((int((na>=a).sum())+1)/(N_NULL+1),4)},
                    "model_given_srm":{"partial_r":round(b,4),"z":round(float((b-nb.mean())/nb.std(ddof=1)),3),
                        "p":round((int((nb>=b).sum())+1)/(N_NULL+1),4)},
                    "preprocessing":{
                        "method":"outer-fold training column mean; finite/nonconstant training features",
                        "n_feat_schema":"common fold count when equal; null otherwise; see n_feat_per_fold",
                        "donor_ids":donors,"feature_names":feat,
                        "raw_nonfinite_cells":int((~np.isfinite(X)).sum()),
                        "folds":fold_preprocessing},
                    "protocol":{"seed":42,"n_null_per_direction":N_NULL,
                                "null_order":"srm_given_model then model_given_srm, sequential across panels"},
                    "provenance":{**provenance,"srm_input":file_provenance(D/fn)}}
        o=out[label]
        print(f"{label}: n {o['n']} feats {o['n_feat']}",flush=True)
        print(f"   snRNA model OOF r {o['model_r']:+.4f} | SRM OOF r {o['srm_r']:+.4f} | between {o['model_vs_srm_r']:+.4f}",flush=True)
        print(f"   SRM given MODEL : partial r {o['srm_given_model']['partial_r']:+.4f} z {o['srm_given_model']['z']:+.2f} p {o['srm_given_model']['p']:.4f}",flush=True)
        print(f"   MODEL given SRM : partial r {o['model_given_srm']['partial_r']:+.4f} z {o['model_given_srm']['z']:+.2f} p {o['model_given_srm']['p']:.4f}",flush=True)
    write_result(args.output, out)
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
