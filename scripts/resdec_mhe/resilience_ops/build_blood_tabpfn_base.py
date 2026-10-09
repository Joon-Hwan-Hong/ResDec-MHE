"""A TabPFN base fitted on blood, so the blood encoder's R2 becomes a comparable quantity.

WHY. The deployed model is a TabPFN base on tissue plus an encoder residual, and its headline R2 of
0.4266 is that composite. The blood encoder arm carries no base, so its R2 sits near -0.13 and only
its rank correlation can be quoted. A base fitted on the same blood the encoder reads puts the two
arms on the same footing.

WHAT IS FITTED. TabPFN on the 723 full-rank ante-mortem components against the co-pathology
resilience residual, on the 272 donors carrying two or more platforms, on the encoder's own folds.
The regressor, the sigma extraction and the version pin are the deployed objects, imported rather
than retyped. The out-of-fold half uses an inner K-fold over the training donors, which is what the
encoder trains on; the outer half fits on all training donors and predicts the held-out fold.

RUN: .venv/bin/python scripts/resdec_mhe/resilience_ops/build_blood_tabpfn_base.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.tabpfn._helpers import (  # noqa: E402
    build_regressor, predict_with_sigma,
)

NPZ = ROOT / "outputs/canonical/antemortem_panels_per_fold.npz"
CACHE = ROOT / "outputs/canonical/blood_encoder_residual/cache"
SPLITS = ROOT / "outputs/splits_blood.json"
OUT = ROOT / "outputs/canonical/blood_tabpfn_base"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    z = np.load(NPZ, allow_pickle=True)
    ids = [str(s) for s in z["subject_ids"]]
    index = {s: i for i, s in enumerate(ids)}
    sig = z["signature"]
    comp = np.concatenate([np.arange(x, y) for x, y in z["component_slices"]])

    folds = json.loads(SPLITS.read_text())
    folds = folds["folds"] if isinstance(folds, dict) and "folds" in folds else folds
    folds = folds if isinstance(folds, list) else list(folds.values())

    OUT.mkdir(parents=True, exist_ok=True)
    for f, spec in enumerate(folds):
        tgt = np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)
        y_by = {str(s): float(v) for s, v in zip(tgt["subject_ids"], tgt["target"])}

        def block(subs):
            keep = [s for s in subs if s in index and s in y_by]
            X = np.nan_to_num(sig[f][[index[s] for s in keep]][:, comp], nan=0.0)
            return X, np.array([y_by[s] for s in keep], dtype=np.float32), keep

        Xtr, ytr, tr_ids = block(spec["train"])
        Xte, yte, te_ids = block(spec["val"])

        oof = np.zeros(len(ytr), dtype=np.float32)
        oof_sig = np.zeros(len(ytr), dtype=np.float32)
        kf = KFold(n_splits=a.inner_folds, shuffle=True, random_state=a.seed)
        for itr, ite in kf.split(Xtr):
            reg = build_regressor(a.device, a.seed, ignore_pretraining_limits=True)
            reg.fit(Xtr[itr], ytr[itr])
            m, s = predict_with_sigma(reg, Xtr[ite])
            oof[ite], oof_sig[ite] = m, s
        np.savez(OUT / f"tabpfn_oof_fold{f}.npz",
                 subject_ids=np.array(tr_ids, dtype=object), y_true=ytr,
                 y_tabpfn_oof=oof, sigma_tabpfn_oof=oof_sig,
                 sigma_is_fallback=np.zeros(len(ytr), dtype=bool))

        reg = build_regressor(a.device, a.seed, ignore_pretraining_limits=True)
        reg.fit(Xtr, ytr)
        m, s = predict_with_sigma(reg, Xte)
        np.savez(OUT / f"tabpfn_outer_fold{f}.npz",
                 val_subject_ids=np.array(te_ids, dtype=object), y_true=yte,
                 y_tabpfn=m.astype(np.float32), sigma_tabpfn=s.astype(np.float32),
                 train_n=np.int64(len(ytr)))

        r = float(np.corrcoef(m, yte)[0, 1])
        ss = 1.0 - float(((yte - m) ** 2).sum() / ((yte - yte.mean()) ** 2).sum())
        print(f"  fold {f}: train {len(ytr):>3} val {len(yte):>3}  outer Pearson {r:+.4f}  R2 {ss:+.4f}")

    print(f"[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
