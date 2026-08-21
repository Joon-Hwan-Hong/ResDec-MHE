"""Is the model reading a global technical or compositional axis rather than cell-type biology?

WHY THIS IS THE MOST IMPORTANT CONTROL THE PROJECT HAS NOT RUN. The model explains about 42 percent of
out-of-fold variance in a cognitive residual, yet no single cell type carries an equal share of the
signal, no ligand-receptor channel survives FDR, and all five cognitive domains are predictable. That
pattern is consistent with a coordinated tissue-level program. **It is equally consistent with the model
reading a global quality or composition axis that happens to correlate with cognition.** Nothing on disk
currently separates those two readings, and a reviewer will ask.

WHAT IS REGRESSED ON WHAT, AND WHY BOTH DIRECTIONS ARE REPORTED SEPARATELY.

  PREDICTION ~ nuisance   how much of what the MODEL outputs is recoverable from per-donor nuisance.
                          High means the model's output is largely a nuisance axis.
  TARGET     ~ nuisance   how much of the RESIDUAL ITSELF is recoverable from the same block.
                          High means the target is confounded, which is a different and worse problem.

**These are different findings and must never be reported as one.** A model whose prediction tracks
nuisance while the target does not is a modelling failure. A target that itself tracks nuisance is a
design failure. The two call for opposite responses.

THE NUISANCE BLOCK, sourced rather than assumed:

  * `pmi`, post-mortem interval, from `data/metadata_ROSMAP/metadata.csv`.
  * TOTAL NUCLEI per donor, the sum of `cell_counts` in `data/precomputed/<subject>.pt`.
  * COMPOSITION, the 31-length `cell_counts` vector as fractions. Composition is the nuisance the
    structural negative controls were built to hold constant, so it belongs here explicitly.
  * LIBRARY SIZE, the total of the donor's pseudobulk, as a depth proxy.
  * RIN and sequencing BATCH if they exist. They are NOT in `metadata.csv`; this script looks through
    the ROSMAP assay and biospecimen tables and REPORTS what it found rather than assuming absence.

THE PREDICTIONS ARE THE NESTED ONES. `outputs/audit_nested_v2/seed42/fold*/val_predictions_best.npz`
chose the epoch on an inner split carved from the training portion, so they are the honest out-of-fold
outputs. Using the epoch-selected predictions would ask this question of a number that was partly fitted
to the fold being explained.

CROSS-VALIDATED, because the block has 30-plus columns against 516 donors and an in-sample R2 would be
optimistic by construction. Ridge with the penalty chosen on inner folds; the in-sample figure is printed
beside it only to show the gap.

A PERMUTATION REFERENCE, because "the nuisance block explains 8 percent" is unreadable without knowing
what a block of that width explains by chance at this n.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
NESTED = ROOT / "outputs/audit_nested_v2/seed42"
OUT = ROOT / "outputs/canonical/interpretability/nuisance_explains_prediction.json"

ALPHAS = np.logspace(-2, 5, 24)
N_PERM = 200
SEED = 42


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


BATCH_CACHE = ROOT / "outputs/canonical/interpretability/_snrna_library_batch.csv"


def snrna_library_batch() -> pd.Series:
    """Per-donor snRNA libraryBatch, derived from the demultiplexed per-CELL mapping.

    WHY NOT THE RIN COLUMN THE SEARCH FINDS. `ROSMAP_assay_rnaSeq_metadata.csv` does carry RIN,
    rnaBatch, libraryBatch and sequencingBatch, but it is keyed on `specimenID` with
    `libraryPrep = polyAselection`: that is the BULK DLPFC RNA-seq assay, not the single-nucleus
    libraries this model is built on. Joining its RIN would attach one assay's quality metric to
    another assay's donors, which is worse than having no RIN at all.

    The snRNA technical variable that DOES apply is `libraryBatch` in
    `ROSMAP_snRNAseq_demultiplexed_ID_mapping.csv`, which is per CELL BARCODE across 968 MB. Only the
    two columns needed are read, and the result is cached, because a donor's batch does not change.

    A donor can span several library batches, so the MODAL batch is taken and the number of distinct
    batches is returned alongside as its own nuisance column: spanning many batches is itself a
    technical property worth carrying.
    """
    if BATCH_CACHE.exists():
        c = pd.read_csv(BATCH_CACHE)
        return c.set_index("individualID")[["libraryBatch", "n_batches"]]
    f = B / "metadata/synapse_canonical/ROSMAP_snRNAseq_demultiplexed_ID_mapping.csv"
    print(f"  deriving per-donor snRNA libraryBatch from {f.name} (968 MB, two columns)...",
          flush=True)
    m = pd.read_csv(f, usecols=["individualID", "libraryBatch"], low_memory=False)
    g = m.groupby("individualID")["libraryBatch"]
    out = pd.DataFrame({"libraryBatch": g.agg(lambda s: s.mode().iat[0] if len(s.mode()) else None),
                        "n_batches": g.nunique()})
    BATCH_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(BATCH_CACHE, index=False)
    print(f"  cached {len(out)} donors to {BATCH_CACHE.name}", flush=True)
    return out


def find_rin_and_batch() -> dict:
    """Look for RIN and sequencing batch rather than assuming they are absent."""
    found = {}
    for f in sorted(glob.glob(str(B / "metadata/synapse_canonical/*.csv"))):
        try:
            head = pd.read_csv(f, nrows=3, low_memory=False)
        except Exception:
            continue
        hits = [c for c in head.columns
                if any(k in c.lower() for k in ("rin", "batch", "sequencingbatch", "libraryprep"))]
        if hits:
            found[Path(f).name] = hits
    return found


def main() -> int:
    ids, pred, targ = [], [], []
    for k in range(5):
        f = NESTED / f"fold{k}/val_predictions_best.npz"
        if not f.exists():
            raise SystemExit(f"missing nested predictions: {f}")
        z = np.load(f, allow_pickle=True)
        ids.extend([str(s) for s in z["subject_ids"]])
        pred.extend([float(v) for v in z["predictions"]])
        targ.extend([float(v) for v in z["targets"]])
    if len(set(ids)) != len(ids):
        raise SystemExit("a donor appears in more than one outer fold")
    pred, targ = np.array(pred), np.array(targ)
    print(f"nested out-of-fold predictions: {len(ids)} donors, R2 of model = {r2(targ, pred):+.4f}")

    rb = find_rin_and_batch()
    if rb:
        print(f"\nRIN/batch candidate columns FOUND: {json.dumps(rb)}")
        print("  -> the snRNA libraryBatch IS folded in below. The RIN columns are NOT: they belong")
        print("     to the BULK polyA RNA-seq assay (keyed on specimenID), not to these libraries.")
    else:
        print("\nRIN/batch: no candidate column found in the ROSMAP synapse_canonical tables.")
        print("  -> genuinely unavailable here; the block runs without them and says so")

    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p)}
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    pmi = md.dropna(subset=["ID"]).drop_duplicates("ID").set_index("ID")["pmi"]

    rows, keep = [], []
    for sid in ids:
        f = ROOT / f"data/precomputed/{sid}.pt"
        if not f.exists():
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        cc = d["cell_counts"].numpy().astype(float)
        pb = d["pseudobulk"].numpy()
        tot = cc.sum()
        rows.append(np.concatenate([[tot, np.log1p(tot), float(pb.sum())],
                                    cc / tot if tot > 0 else cc]))
        keep.append(sid)
    N = np.asarray(rows)
    idx = {s: i for i, s in enumerate(ids)}
    sel = [idx[s] for s in keep]
    y_pred, y_targ = pred[sel], targ[sel]

    pv = pd.to_numeric(pd.Series([pmi.get(s, np.nan) for s in keep]), errors="coerce")
    n_pmi = int(pv.notna().sum())
    pv = pv.fillna(pv.median()).to_numpy(float).reshape(-1, 1)
    N = np.column_stack([N, pv])

    # snRNA library batch: modal batch one-hot, plus the number of distinct batches a donor spans.
    bt = snrna_library_batch()
    modal = pd.Series([bt["libraryBatch"].get(s, None) for s in keep])
    nbat = pd.to_numeric(pd.Series([bt["n_batches"].get(s, np.nan) for s in keep]), errors="coerce")
    n_batch_known = int(modal.notna().sum())
    dummies = pd.get_dummies(modal.fillna("__missing__"), prefix="batch", dtype=float)
    # drop near-constant columns: a batch with one donor is an indicator for that donor
    keep_cols = [c for c in dummies.columns if dummies[c].sum() >= 5]
    D = dummies[keep_cols].to_numpy(float) if keep_cols else np.zeros((len(keep), 0))
    N = np.column_stack([N, nbat.fillna(nbat.median()).to_numpy(float).reshape(-1, 1), D])
    print(f"\nnuisance block: {N.shape[1]} columns over {N.shape[0]} donors "
          f"(pmi present for {n_pmi}, snRNA libraryBatch for {n_batch_known})")
    print(f"  columns = total nuclei, log1p(total nuclei), library size, 31 composition fractions, "
          f"pmi, n_batches, {len(keep_cols)} batch indicators (batches with >= 5 donors)")
    print("  RIN is NOT included: the only RIN on disk belongs to the BULK polyA RNA-seq assay, "
          "keyed on specimenID, not to these single-nucleus libraries.")

    N = (N - N.mean(0)) / np.where(N.std(0) == 0, 1.0, N.std(0))
    cv = KFold(5, shuffle=True, random_state=SEED)

    res = {"n_donors": int(N.shape[0]), "n_nuisance_columns": int(N.shape[1]),
           "n_pmi_present": n_pmi, "rin_batch_candidates": rb,
           "n_snrna_batch_known": None,
           "model_r2_on_target": r2(targ, pred)}
    print(f"\n{'regression':<28}{'CV R2':>9}{'in-sample R2':>15}{'perm 95th':>12}")
    rng = np.random.default_rng(SEED)
    for name, y in (("PREDICTION ~ nuisance", y_pred), ("TARGET ~ nuisance", y_targ)):
        oof = cross_val_predict(RidgeCV(alphas=ALPHAS), N, y, cv=cv)
        cvr2 = r2(y, oof)
        ins = r2(y, RidgeCV(alphas=ALPHAS).fit(N, y).predict(N))
        null = []
        for _ in range(N_PERM):
            yp = rng.permutation(y)
            null.append(r2(yp, cross_val_predict(RidgeCV(alphas=ALPHAS), N, yp, cv=cv)))
        p95 = float(np.percentile(null, 95))
        print(f"{name:<28}{cvr2:>9.4f}{ins:>15.4f}{p95:>12.4f}")
        res[name] = {"cv_r2": cvr2, "in_sample_r2": ins, "perm_95th": p95,
                     "exceeds_perm_95th": bool(cvr2 > p95),
                     "perm_p": float((np.array(null) >= cvr2).mean())}

    a, b = res["PREDICTION ~ nuisance"], res["TARGET ~ nuisance"]
    print(f"\n  READING (declared in D629 before running, so neither outcome is the expected one):")
    print(f"    the nuisance block recovers {a['cv_r2']:+.4f} of the model's OUTPUT "
          f"and {b['cv_r2']:+.4f} of the TARGET, against a permutation 95th percentile of "
          f"{a['perm_95th']:.4f} / {b['perm_95th']:.4f}.")
    print(f"    Model R2 on the target is {res['model_r2_on_target']:+.4f} for scale.")
    res["note"] = ("PREDICTION~nuisance and TARGET~nuisance are separate findings. A prediction that "
                   "tracks nuisance while the target does not is a modelling failure; a target that "
                   "tracks nuisance is a design failure. Cross-validated because the block is wide; "
                   "the permutation column says what a block of this width recovers by chance at "
                   "this n.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
