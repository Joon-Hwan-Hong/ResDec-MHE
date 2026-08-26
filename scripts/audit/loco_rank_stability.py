"""Is the LOCO per-cell-type ORDERING stable, or is it a ranking of noise?

WHY THIS IS THE INSTRUMENT THE CLAIM NEEDS. The LOCO ranking was retired on "0 of 31 cell types clear
BH". That is a per-ITEM significance test, and with 31 non-independent cell types at 5 folds it measures
POWER rather than biology: failing it is not evidence of absence. **A ranking's claim is not that each
item is individually significant. It is that the ORDER is reproducible.** The right instrument is a
resampling stability estimate, which this project already used to retire a different claim honestly
(the consensus leader, P(strict lead) 0.3611). It was never pointed at LOCO.

Three facts make the question live rather than rhetorical. LOCO is the ONLY within-cohort ranking that
its abundance-preserving control does NOT reproduce (+0.41, against +0.72 to +0.98 for the attribution
families). Its ordering is not a sampling-depth artifact (thinning abundant cell types up to 94-fold
moves LOCO by under 1 percent of what removing them does). And its aggregate powered null stands
separately: no cell type carries an equal share.

WHAT IS MEASURED. Donors are resampled with replacement WITHIN each fold, so the fold structure and the
train/val separation are preserved; only the scored sample moves. For each resample the whole
per-cell-type delta vector is recomputed and re-ranked. Reported:

  * **P(top-3)** per cell type: how often it lands in the reportable set. This project's own precedent
    is that only the top-3 SET is estimable, never the leader.
  * **P(strict lead)** for the leading cell type, directly comparable to the 0.3611 that retired the
    consensus leader.
  * **Spearman(resample ordering, full-data ordering)**, median and interval.
  * **A NULL FOR THE ORDERING**, because a stability number alone means nothing: the same statistics
    recomputed after PERMUTING the cell-type labels of each donor's delta contributions. If the observed
    ordering is no more reproducible than that, the ranking is noise with a stable-looking mean.

ON THRESHOLDS. This is 516 donors of noisy post-mortem tissue, not a benchmark. A rank correlation of
+0.6 across resamples would be a strong, reportable regularity here; demanding +0.95 would be importing
a standard from a setting with orders of magnitude more power. The comparison that carries the claim is
observed-versus-its-own-null, not observed-versus-an-imported-threshold.

PRECONDITION. The full-data deltas recomputed here must reproduce the recorded per-cell-type values
before any stability number is trusted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/resdec_mhe/interpretability"))
from omegaconf import OmegaConf  # noqa: E402

from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402
from _fold_loader import load_fold_model_and_val_batches  # noqa: E402

REC = ROOT / "outputs/canonical/interpretability/loco_zero_out/loco_per_celltype.json"
COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/loco_rank_stability.json"
PRED = ROOT / "outputs/canonical/interpretability/loco_rank_stability_predictions.npz"
DEFAULT_TAG = "p5_canonical_seed42"   # --pred-root basename that writes the unsuffixed artifacts


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


@torch.no_grad()
def predict(model, batches, device, drop: tuple[int, ...] = ()) -> np.ndarray:
    preds = []
    for b in batches:
        bb = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
        for key in ("pseudobulk", "region_pseudobulk"):
            if key in bb and torch.is_tensor(bb[key]) and drop:
                idx = list(drop)
                if bb[key].dim() == 3:
                    bb[key][:, idx, :] = 0.0
                elif bb[key].dim() == 4:
                    bb[key][:, :, idx, :] = 0.0
        bb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in bb.items()}
        out = model(bb)
        y = out["prediction"] if isinstance(out, dict) and "prediction" in out else out
        if isinstance(y, dict):
            y = y.get("mean", next(iter(y.values())))
        preds.append(np.asarray(y.detach().float().cpu()).ravel())
        del bb
    return np.concatenate(preds)


def collect(args, device) -> dict:
    """Per-donor composite predictions for the canonical arm and each cell-type occlusion."""
    n_ct = 31
    folds = {}
    for fold in range(args.folds):
        cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), OmegaConf.load(args.config))
        OmegaConf.set_struct(cfg, False)
        cfg.model.head.type = "deterministic"
        cfg.data.fold = int(fold)
        cfg.data.metadata_path = str(ROOT / "data/metadata_ROSMAP")
        cfg.data.precomputed_dir = str(ROOT / "data/precomputed")
        ck = pick_max_r2_ckpt(Path(args.pred_root) / f"fold{fold}" / "checkpoints")
        model, dm, batches = load_fold_model_and_val_batches(
            cfg, ck, args.splits_path, fold, device, to_float=True, collect_val_batches=True)
        model.eval()
        sids = [str(s) for b in batches for s in b["subject_ids"]]
        bz = np.load(ROOT / f"data/canonical/tabpfn_outer_fold{fold}.npz", allow_pickle=True)
        bmap = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_tabpfn"])}
        tmap = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_true"])}
        base = np.array([bmap[s] for s in sids])
        y = np.array([tmap[s] for s in sids])
        # THE RECORDED CONVENTION IS THE COMPOSITE (its canonical R2 is 0.4550), so score base+residual.
        canon = base + predict(model, batches, device)
        occ = np.stack([base + predict(model, batches, device, drop=(c,)) for c in range(n_ct)])
        folds[fold] = {"sids": sids, "y": y, "canon": canon, "occ": occ}
        print(f"  fold {fold}: {len(sids)} donors, canonical composite R2 {r2(y, canon):+.4f}",
              flush=True)
        del model, dm, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return folds


def deltas(folds, idx_by_fold=None) -> np.ndarray:
    """Per-cell-type delta R2 (canonical minus occluded), averaged over folds."""
    n_ct = next(iter(folds.values()))["occ"].shape[0]
    out = np.zeros(n_ct)
    for c in range(n_ct):
        vals = []
        for f, d in folds.items():
            i = idx_by_fold[f] if idx_by_fold is not None else np.arange(len(d["y"]))
            vals.append(r2(d["y"][i], d["canon"][i]) - r2(d["y"][i], d["occ"][c][i]))
        out[c] = float(np.mean(vals))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    ap.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42")
    ap.add_argument("--splits-path", default="outputs/splits.json")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    present = [int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1]

    # PATHS ARE DERIVED FROM --pred-root, and the cache carries the root it was built from.
    #
    # Both were module constants until 2026-08-24. That made `--pred-root` a flag that SILENTLY DID
    # NOTHING once a cache existed: a run pointed at a different seed reused the first seed's stored
    # predictions and reported them under the new seed's name, with rc=0 and no warning. The stamp
    # below turns that into a refusal.
    tag = Path(a.pred_root).name
    pred_cache = (PRED if tag == DEFAULT_TAG
                  else PRED.with_name(f"loco_rank_stability_predictions__{tag}.npz"))
    out_path = (OUT if tag == DEFAULT_TAG
                else OUT.with_name(f"loco_rank_stability__{tag}.json"))

    folds = None
    if pred_cache.exists():
        z = np.load(pred_cache, allow_pickle=True)
        stamped = str(z["pred_root"].item()) if "pred_root" in z.files else None
        if stamped is not None and stamped != str(a.pred_root):
            raise SystemExit(
                f"{pred_cache} was built from pred_root {stamped!r} but this run asks for "
                f"{a.pred_root!r}. Refusing to reuse it. Delete the cache or pass a different "
                f"--pred-root.")
        if stamped is None:
            if tag != DEFAULT_TAG:
                raise SystemExit(
                    f"{pred_cache} carries no pred_root stamp and this run is not the default "
                    f"root. Refusing to guess which model produced it. Delete it and re-run.")
            print(f"NOTE: {pred_cache} predates the pred_root stamp. Reusing it because this run "
                  f"asks for the default root it was built from.", flush=True)
        folds = {int(k): z[k].item() for k in z.files if k != "pred_root"}
        print(f"reusing stored per-donor predictions from {pred_cache}", flush=True)
    if folds is None:
        print(f"collecting per-donor predictions from {a.pred_root} "
              f"(canonical + 31 occlusions x folds)", flush=True)
        folds = collect(a, device)
        payload = {str(k): np.array(v, dtype=object) for k, v in folds.items()}
        payload["pred_root"] = np.array(str(a.pred_root), dtype=object)
        np.savez_compressed(pred_cache, **payload)
    print(f"writing to {out_path}", flush=True)

    full = deltas(folds)
    rec = {int(e["cell_type_index"]): float(e["delta_r2_vs_canonical"])
           for e in json.loads(REC.read_text())["per_cell_type"]}
    common = [c for c in rec if c < len(full)]
    # SIGN CONVENTIONS DIFFER AND THAT IS NOT A DISAGREEMENT. The stored artifact records
    # `occluded - canonical`, so a cell type whose removal HURTS carries a NEGATIVE value (Splatter,
    # median 2 cells, is the most important at -0.00332). This script uses `canonical - occluded`, so
    # importance is POSITIVE, which is the readable direction for a ranking. The first run of this
    # precondition returned Spearman -1.0000 across all 31 cell types: a perfect anti-correlation is
    # the signature of a flipped convention, not of a reproduction failure, and |rho| is what tests
    # agreement of the ORDERING. The sign is recorded rather than silently absorbed.
    rho_rec = float(stats.spearmanr([rec[c] for c in common], [full[c] for c in common]).statistic)
    sign = "opposite (stored = occluded - canonical)" if rho_rec < 0 else "same"
    print(f"\nprecondition: recomputed vs recorded per-cell-type deltas, Spearman {rho_rec:+.4f} "
          f"over {len(common)} cell types; sign convention {sign}")
    # THE RECORD BELONGS TO ONE MODEL, so this precondition is only meaningful for that model.
    #
    # `loco_zero_out/loco_per_celltype.json` was produced from the seed-42 checkpoints. Asserting that
    # a DIFFERENT seed reproduces it is asserting that retraining does not move the ordering, which is
    # the question a cross-seed run exists to ASK. On 2026-08-24 four seeds aborted here at |rho| 0.09
    # to 0.39 with the message "stability is not trustworthy", when what they had actually measured was
    # that the ordering is only weakly stable to retraining. The guard fired correctly and its verdict
    # was wrong, because it was comparing against the wrong record.
    if tag == DEFAULT_TAG:
        if abs(rho_rec) < 0.95:
            raise SystemExit(
                "recomputed deltas do not reproduce the record; stability is not trustworthy")
    else:
        print(f"  NOT a precondition for this root: the record is {DEFAULT_TAG}'s. The value above is "
              f"a MEASUREMENT of cross-seed ordering agreement, not a reproduction check.")

    # RESTRICT TO THE PRESENT ROSTER: 15 of 31 have a median of zero cells and sit tied at the bottom of
    # every ordering, which manufactures rank agreement from anatomy rather than from the model.
    P = np.array(present)
    order_full = P[np.argsort(-full[P])]
    print(f"\nfull-data ordering over the {len(P)} present cell types, top 5:")
    for c in order_full[:5]:
        print(f"    {names[c][:38]:<40} delta {full[c]:+.5f}")

    def stability(perm: bool):
        rhos, tops, leads = [], {int(c): 0 for c in P}, 0
        for _ in range(a.n_boot):
            idx = {f: rng.integers(0, len(d["y"]), len(d["y"])) for f, d in folds.items()}
            dv = deltas(folds, idx)
            v = dv[P].copy()
            if perm:
                rng.shuffle(v)                      # break the cell-type <-> delta pairing only
            o = P[np.argsort(-v)]
            rhos.append(float(stats.spearmanr(full[P], v).statistic))
            for c in o[:3]:
                tops[int(c)] += 1
            if o[0] == order_full[0]:
                leads += 1
        return np.array(rhos), tops, leads / a.n_boot

    print(f"\nresampling {a.n_boot} times (donors within fold, structure preserved)", flush=True)
    rho_obs, tops_obs, lead_obs = stability(False)
    rho_nul, tops_nul, lead_nul = stability(True)

    print(f"\n  Spearman(resample ordering, full ordering)")
    print(f"    observed   median {np.median(rho_obs):+.4f}   IQR [{np.percentile(rho_obs,25):+.4f}, "
          f"{np.percentile(rho_obs,75):+.4f}]")
    print(f"    label-permuted null  median {np.median(rho_nul):+.4f}   IQR "
          f"[{np.percentile(rho_nul,25):+.4f}, {np.percentile(rho_nul,75):+.4f}]")
    p_gap = float((1 + (rho_nul >= np.median(rho_obs)).sum()) / (1 + rho_nul.size))
    print(f"    add-one p for the observed median against that null: {p_gap:.4g}")
    print(f"\n  P(strict lead) for {names[order_full[0]][:34]}: {lead_obs:.4f}   "
          f"(null {lead_nul:.4f}; the consensus leader was retired at 0.3611)")
    print(f"\n  P(top-3) per cell type, observed vs null:")
    for c in order_full[:6]:
        print(f"    {names[c][:38]:<40} {tops_obs[int(c)]/a.n_boot:.3f}   null "
              f"{tops_nul[int(c)]/a.n_boot:.3f}")

    verdict = (
        "THE ORDERING IS REPRODUCIBLE ABOVE ITS OWN NULL: resample orderings track the full-data "
        f"ordering at median Spearman {np.median(rho_obs):+.4f} against {np.median(rho_nul):+.4f} for a "
        "label-permuted null. Report the ORDER, with effect sizes beside it; do not report per-item "
        "significance, which this design cannot support."
        if p_gap < 0.05 else
        "NOT DISTINGUISHABLE FROM A RANKING OF NOISE: the observed ordering is no more reproducible "
        "under donor resampling than one whose cell-type labels have been permuted. The retirement "
        "stands, now on the instrument the claim actually needed.")
    print(f"\n  VERDICT: {verdict}")

    out_path.write_text(json.dumps({
        "n_boot": a.n_boot, "n_present": len(P), "precondition_spearman_vs_record": rho_rec,
        "sign_note": ("stored artifact uses occluded-minus-canonical (negative = important); this "
                      "script uses canonical-minus-occluded (positive = important). |rho| = 1 between "
                      "them is exact agreement of the ordering."),
        "full_ordering": [names[int(c)] for c in order_full],
        "full_deltas": {names[int(c)]: float(full[c]) for c in P},
        "spearman_observed": {"median": float(np.median(rho_obs)),
                              "q25": float(np.percentile(rho_obs, 25)),
                              "q75": float(np.percentile(rho_obs, 75))},
        "spearman_label_permuted_null": {"median": float(np.median(rho_nul)),
                                         "q25": float(np.percentile(rho_nul, 25)),
                                         "q75": float(np.percentile(rho_nul, 75))},
        "add_one_p": p_gap,
        "p_strict_lead": {"observed": lead_obs, "null": lead_nul,
                          "consensus_leader_precedent": 0.3611},
        "p_top3": {names[int(c)]: tops_obs[int(c)] / a.n_boot for c in P},
        "verdict": verdict,
        "bounds": ("516 noisy post-mortem donors; the comparison that carries the claim is observed "
                   "against its OWN label-permuted null, not against an imported rank-correlation "
                   "threshold. Restricted to the 16 present cell types because 15 of 31 have a median "
                   "of zero cells and would manufacture rank agreement from anatomy."),
    }, indent=2))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
