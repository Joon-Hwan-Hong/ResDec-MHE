"""Is the signal genuinely REDUNDANT across cell types, or is the design just unable to localise it?

THE QUESTION THIS SETTLES, AND WHY THE PROJECT CANNOT ANSWER IT TODAY. The claim "the signal is
distributed across cell types" rests on the observation that removing any ONE cell type costs almost
nothing: no cell type reaches an equal share of the total. **But "removing one changes nothing" has two
completely different explanations**, and the existing evidence cannot separate them:

  REDUNDANT   many cell types carry overlapping information, so any one is dispensable while the SET
              is not. Removing 2, 4, 8 at once should then degrade the prediction GRACEFULLY and
              progressively.
  FOCAL       one or a few cell types carry the signal through a route the single-cell-type occlusion
              does not block, so nothing looks important individually. Removing random subsets should
              then do little until a carrier happens to be included, giving a flat curve with
              occasional collapses.

**The shapes differ and that is the measurement.**

WHAT "OCCLUDE" MEANS HERE, STATED BECAUSE IT IS NARROWER THAN THE NAME SUGGESTS (D635). Occluding a cell
type zeros ONLY its `pseudobulk` row and its `region_pseudobulk` row. It does NOT touch `cell_data`,
`ccc_edge_*` or `cell_type_mask`, so that cell type's cells persist in the cell-transformer branch and
its cell-cell-communication edges persist. This script inherits exactly that convention rather than
inventing a second one, so its curve is comparable to the existing single-cell-type numbers. **The
consequence is that a FLAT curve here does not prove focality: it is also what a signal routed through
the unblocked branches would produce.** That is stated in the output rather than left for the reader.

WHY THE STORED PER-CELL-TYPE DELTAS CANNOT BE SUMMED. A per-cell-type composite is the canonical
composite plus that cell type's occlusion delta, which is why the single-cell-type arm needs no second
forward pass. **That additivity does not extend to subsets**: the encoder has attention and message
passing, so occluding two cell types together is not the sum of occluding each alone. Every subset needs
a real forward pass, which is what makes this cost real.

THE DESIGN. For each fold, for k in {2, 4, 8}, draw 20 random subsets from the cell types PRESENT in the
tissue (median cells >= 1, which is 16 of 31; the other 15 have a median of zero cells and occluding them
is close to a no-op). Zero those rows, run the encoder forward, add the fold's fixed TabPFN base exactly
as the deployed composite does, and score R2 against the same target. Report the mean and spread of the
R2 DROP at each k, against the single-cell-type drop already on record.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/resdec_mhe/interpretability"))

from _fold_loader import load_fold_model_and_val_batches  # noqa: E402
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/subset_occlusion_redundancy.json"
KS = (1, 2, 4, 8)
N_DRAWS = 20
SEED = 42


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def present_cell_type_indices() -> list[int]:
    """The cell types actually in the sampled tissue: median cells >= 1, 16 of 31."""
    cov = json.loads(COV.read_text())["per_cell_type"]
    return [int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1]


@torch.no_grad()
def residual_predictions(model, batches, device, drop: tuple[int, ...]) -> tuple[list[str], np.ndarray]:
    """Encoder+head forward with the given cell types' pseudobulk rows zeroed."""
    sids, preds = [], []
    for b in batches:
        bb = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
        for key in ("pseudobulk", "region_pseudobulk"):
            if key in bb and torch.is_tensor(bb[key]) and drop:
                idx = list(drop)
                if bb[key].dim() == 3:          # [batch, n_ct, n_genes]
                    bb[key][:, idx, :] = 0.0
                elif bb[key].dim() == 4:        # [batch, n_regions, n_ct, n_genes]
                    bb[key][:, :, idx, :] = 0.0
        bb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in bb.items()}
        out = model(bb)
        y = out["prediction"] if isinstance(out, dict) and "prediction" in out else out
        if isinstance(y, dict):
            y = y.get("mean", next(iter(y.values())))
        preds.append(np.asarray(y.detach().float().cpu()).ravel())
        sids.extend([str(s) for s in b["subject_ids"]])
    return sids, np.concatenate(preds)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    ap.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42")
    ap.add_argument("--splits-path", default="outputs/splits.json")
    ap.add_argument("--folds", default="0")
    ap.add_argument("--device", default="cuda:0")
    # configs/resdec_mhe/canonical.yaml ships PLACEHOLDER data paths
    # ('path/to/your/metadata_dir'), which every driver overrides on the command line. Defaulting
    # them here to the real trees rather than failing deep inside the datamodule loader.
    ap.add_argument("--metadata-path", default="data/metadata_ROSMAP")
    ap.add_argument("--precomputed-dir", default="data/precomputed")
    a = ap.parse_args()

    targets: dict[str, float] = {}
    for k in range(5):
        f = ROOT / f"outputs/audit_nested_v2/seed42/fold{k}/val_predictions_best.npz"
        if f.exists():
            z = np.load(f, allow_pickle=True)
            targets.update({str(s): float(v) for s, v in zip(z["subject_ids"], z["targets"])})
    if not targets:
        raise SystemExit("no nested val_predictions_best.npz found; cannot source per-subject targets")
    print(f"per-subject targets loaded for {len(targets)} donors", flush=True)

    present = present_cell_type_indices()
    print(f"present cell types (median >= 1 cell): {len(present)} of 31 -> {present}", flush=True)
    rng = np.random.default_rng(SEED)
    device = torch.device(a.device)
    report: dict = {"n_present": len(present), "present_indices": present,
                    "n_draws": N_DRAWS, "per_fold": {}}

    for fold in [int(x) for x in a.folds.split()]:
        cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), OmegaConf.load(a.config))
        OmegaConf.set_struct(cfg, False)
        cfg.model.head.type = "deterministic"
        cfg.data.fold = fold
        cfg.data.metadata_path = str(a.metadata_path)
        cfg.data.precomputed_dir = str(a.precomputed_dir)
        # pick_max_r2_ckpt, exactly as the attribution driver does. Globbing and taking the last
        # gives `last.ckpt`, which is the FINAL epoch, not the selected one, and would score a
        # different model than every artifact this is meant to sit beside.
        ckdir = Path(a.pred_root) / f"fold{fold}/checkpoints"
        ck = pick_max_r2_ckpt(ckdir)
        model, dm, batches = load_fold_model_and_val_batches(
            cfg, ck, a.splits_path, fold, device, to_float=True, collect_val_batches=True)
        model.eval()
        print(f"fold {fold}: {len(batches)} val batches, checkpoint {Path(ck).name}", flush=True)

        # THE SCORED QUANTITY IS THE COMPOSITE, NOT THE RESIDUAL HEAD ALONE. The deployed prediction is
        # the fixed TabPFN base PLUS the encoder's residual, and the residual head on its own predicts
        # (target - base), so scoring it against the target gives a large NEGATIVE R2 and every drop
        # would then be a fraction of a meaningless baseline. Caught because the unoccluded value came
        # out at -0.3527 instead of near the checkpoint's own 0.4824.
        bf = ROOT / f"data/canonical/tabpfn_outer_fold{fold}.npz"
        if not bf.exists():
            raise SystemExit(f"missing the fold's fixed TabPFN base: {bf}")
        bz = np.load(bf, allow_pickle=True)
        base_map = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_tabpfn"])}
        true_map = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_true"])}

        sids, resid = residual_predictions(model, batches, device, ())
        missing = [s for s in sids if s not in base_map]
        if missing:
            raise SystemExit(f"{len(missing)} scored donors absent from the base cache, e.g. {missing[:3]}")
        base = np.array([base_map[s] for s in sids], float)
        y = np.array([true_map[s] for s in sids], float)
        canon = r2(y, base + resid)
        base_only = r2(y, base)
        # WHAT OCCLUSION CAN POSSIBLY MOVE. Zeroing pseudobulk rows affects ONLY the encoder's residual
        # head; the TabPFN base is a fixed per-subject cache and is untouched. So the whole measurable
        # effect on the composite is bounded by the residual head's own contribution, which on this fold
        # is composite minus base = a few thousandths of R2. Scoring subset drops on the COMPOSITE
        # therefore measures a difference of differences inside that tiny budget, and the spread across
        # random draws swamps it. The estimand that HAS signal is the residual head against the quantity
        # it actually predicts, y - base, and that is what the drops below are computed on.
        headroom = canon - base_only
        y_resid = y - base
        canon_head = r2(y_resid, resid)
        print(f"  residual head's own R2 against (y - base) = {canon_head:+.4f}", flush=True)
        print(f"  composite headroom over the fixed base = {headroom:+.5f}: occlusion cannot move the "
              f"composite by more than this, which is why the composite is NOT the estimand", flush=True)
        print(f"  unoccluded COMPOSITE R2 = {canon:+.4f} (base alone {base_only:+.4f}) "
              f"over {len(sids)} donors", flush=True)
        # sanity: the composite should land near the checkpoint's own recorded R2, not far from it
        if not (0.2 < canon < 0.8):
            print(f"  WARNING: composite R2 {canon:+.4f} is far from the expected range for this "
                  f"checkpoint; the base/residual composition may be wrong", flush=True)

        # canon_head is STORED, not just printed: the JSON could not otherwise answer the question
        # its own log answers, and a reader would take canonical_r2 (the composite) for it.
        fold_rows = {"canonical_r2": canon, "base_only_r2": base_only,
                     "residual_head_r2_vs_y_minus_base": canon_head,
                     "composite_headroom": headroom,
                     "n_donors": len(sids), "by_k": {}}
        for k in KS:
            drops = []
            for _ in range(N_DRAWS if k > 1 else len(present)):
                s = tuple(rng.choice(present, size=k, replace=False)) if k > 1 else None
                subset = s if s is not None else (present[len(drops) % len(present)],)
                _, rp = residual_predictions(model, batches, device, subset)
                drops.append(canon_head - r2(y_resid, rp))
            d = np.array(drops)
            fold_rows["by_k"][str(k)] = {"mean_drop": float(d.mean()), "sd": float(d.std(ddof=1)),
                                         "min": float(d.min()), "max": float(d.max()),
                                         "n": int(d.size)}
            print(f"  k={k:<2} mean R2 drop {d.mean():+.5f}  sd {d.std(ddof=1):.5f}  "
                  f"range [{d.min():+.5f}, {d.max():+.5f}]  n={d.size}", flush=True)
        report["per_fold"][str(fold)] = fold_rows

    ks = [k for k in KS]
    means = {k: np.mean([report["per_fold"][f]["by_k"][str(k)]["mean_drop"]
                         for f in report["per_fold"]]) for k in ks}
    # The ratio line is printed ONLY after resolvability is established below; printing it
    # unconditionally is how "6.52x" reached a log whose own numbers were all within noise.
    print("\n  mean R2 drop against k:")
    for k in ks:
        print(f"    k={k:<2} {means[k]:+.5f}")
    # A RATIO NEEDS A DENOMINATOR THAT IS DISTINGUISHABLE FROM ZERO. An earlier version divided the
    # k=8 mean drop by the k=1 mean drop and printed "6.52x" from two numbers that were both within
    # noise of zero and both negative. Resolvability is checked FIRST, against each k's own spread.
    sds = {k: np.mean([report["per_fold"][f]["by_k"][str(k)]["sd"] for f in report["per_fold"]])
           for k in ks}
    resolvable = {k: abs(means[k]) > sds[k] for k in ks}
    print("\n  is each k's mean drop even distinguishable from its own spread across draws?")
    for k in ks:
        print(f"    k={k:<2} |mean| {abs(means[k]):.5f} vs sd {sds[k]:.5f} -> "
              f"{'RESOLVABLE' if resolvable[k] else 'within noise'}")
    if not any(resolvable.values()):
        reading = ("UNRESOLVABLE AT THIS DESIGN: no k gives a mean drop larger than its own spread "
                   "across random draws, so the curve has no shape to read and NEITHER redundancy nor "
                   "focality is supported. Do not quote a ratio between these numbers.")
    elif means[8] > means[1] and resolvable[8]:
        reading = ("GRACEFUL: the drop grows with k beyond its own noise, which is what a genuinely "
                   "redundant distributed code looks like.")
    else:
        reading = ("FLAT: removing 8 cell types costs no more than removing 1. That is NOT proof of "
                   "focality, because this occlusion leaves every cell type present in the "
                   "cell-transformer and CCC branches; a signal routed through those would produce "
                   "exactly this curve.")
    if any(resolvable.values()) and means.get(1):
        print("  ratios (printed only because at least one k clears its noise):")
        for k in ks:
            print(f"    k={k:<2} {means[k]/means[1]:+.2f}x of k=1")
    print(f"\n  READING: {reading}")
    report["reading"] = reading
    report["resolvable_by_k"] = {str(k): bool(v) for k, v in resolvable.items()}
    report["mean_sd_by_k"] = {str(k): {"mean": float(means[k]), "sd": float(sds[k])} for k in ks}
    report["occlusion_scope"] = ("Zeros ONLY the pseudobulk and region_pseudobulk rows, matching the "
                                 "existing single-cell-type arm (D635). cell_data, ccc_edge_* and "
                                 "cell_type_mask are untouched, so a flat curve does not establish "
                                 "focality.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
