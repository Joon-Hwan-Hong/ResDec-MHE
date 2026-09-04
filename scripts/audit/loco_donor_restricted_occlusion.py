"""Is the LOCO cost on a cohort component carried by THOSE donors' own rows, or transduced?

WHY THIS EXISTS. Re-scoring the ordering on the DLPFC-component donors leaves Splatter's standing
unchanged, but that measurement cannot say WHOSE row carried the cost. The deployed ablation zeroes a
cell type for EVERY donor in the batch and the head attends across donors, so a DLPFC donor's occluded
prediction is influenced by the multiregion rows zeroed alongside it. That matters here more than it
usually would: the DLPFC component backs the Splatter row with a median of 2 nuclei per donor and the
multiregion component with a median of 139, so "the ordering holds on DLPFC donors" is compatible with
the information actually living in the multiregion rows and reaching those donors through attention.

WHAT THIS CHANGES. The occlusion is applied ONLY to the donors in a stratum, and scoring is restricted
to the same donors. The canonical arm is re-run inside the same process so the delta is a within-run
difference rather than a comparison against a cached forward from another day.

  cohort-wide occlusion, stratum scoring  -> the deployed behaviour, measured elsewhere
  stratum occlusion, stratum scoring      -> THIS: the donors' own rows, isolated from the
                                             cross-donor pathway

READ THE TWO TOGETHER. If the stratum-restricted delta collapses while the cohort-wide one stands, the
cost was transduced and the row is not doing the work for those donors. If both stand, the donors' own
rows carry it.

NOT A RETRAIN. Five existing checkpoints, new forwards only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
for p in (str(ROOT), str(ROOT / "scripts/resdec_mhe/interpretability")):
    if p not in sys.path:
        sys.path.insert(0, p)

from omegaconf import OmegaConf  # noqa: E402
from scipy import stats  # noqa: E402

from src.utils.provenance import git_sha, pick_max_r2_ckpt  # noqa: E402
from _fold_loader import load_fold_model_and_val_batches  # noqa: E402

INTERP = ROOT / "outputs/canonical/interpretability"
COV = INTERP / "coverage_stratified_loco.json"
COMPONENT_MAP = INTERP / "loco_donor_component_map.json"
COHORT_WIDE = INTERP / "loco_ordering_by_cohort_component.json"
OUT = INTERP / "loco_donor_restricted_occlusion.json"
CACHE_DIR = INTERP / "loco_donor_restricted_occlusion_cache"

MODELS = (
    ("seed42", "outputs/canonical/p5_canonical_seed42"),
    ("__p5_canonical_seed21", "outputs/canonical/p5_canonical_seed21"),
    ("__p5_canonical_seed67", "outputs/canonical/p5_canonical_seed67"),
    ("__p5_canonical_seed426", "outputs/canonical/p5_canonical_seed426"),
    ("__p5_canonical_seed2000", "outputs/canonical/p5_canonical_seed2000"),
)
# the two strata that partition the cohort: every donor is in exactly one
MASKS = ("dlpfc_only", "multiregion_component_any_cells")
N_CT = 31
FOCUS = "Splatter"


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


@torch.no_grad()
def predict_masked(model, batches, device, ct: int | None, keep: set[str] | None) -> np.ndarray:
    """Forward with cell type ``ct`` zeroed ONLY for the donors in ``keep``.

    ``keep=None`` zeroes every donor, which is the deployed behaviour and the arm this script exists
    to contrast against. ``ct=None`` is the canonical forward and touches nothing. The batch is cloned
    per call, so a mask never leaks into the next forward.
    """
    preds = []
    for b in batches:
        bb = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
        if ct is not None:
            sel = (np.ones(len(bb["subject_ids"]), dtype=bool) if keep is None
                   else np.array([str(s) in keep for s in bb["subject_ids"]], dtype=bool))
            rows = torch.as_tensor(np.flatnonzero(sel), dtype=torch.long)
            for key in ("pseudobulk", "region_pseudobulk"):
                v = bb.get(key)
                if v is None or not torch.is_tensor(v) or rows.numel() == 0:
                    continue
                if v.dim() == 3:
                    v[rows, ct, :] = 0.0
                elif v.dim() == 4:
                    v[rows, :, ct, :] = 0.0
        bb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in bb.items()}
        out = model(bb)
        y = out["prediction"] if isinstance(out, dict) and "prediction" in out else out
        if isinstance(y, dict):
            y = y.get("mean", next(iter(y.values())))
        preds.append(np.asarray(y.detach().float().cpu()).ravel())
        del bb
    return np.concatenate(preds)


def collect(root: str, keep: set[str], folds: int, device) -> dict:
    out = {}
    for fold in range(folds):
        cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs/default.yaml"),
                              OmegaConf.load(ROOT / "configs/resdec_mhe/canonical.yaml"))
        OmegaConf.set_struct(cfg, False)
        cfg.model.head.type = "deterministic"
        cfg.data.fold = int(fold)
        cfg.data.metadata_path = str(ROOT / "data/metadata_ROSMAP")
        cfg.data.precomputed_dir = str(ROOT / "data/precomputed")
        ck = pick_max_r2_ckpt(ROOT / root / f"fold{fold}" / "checkpoints")
        model, dm, batches = load_fold_model_and_val_batches(
            cfg, ck, str(ROOT / "outputs/splits.json"), fold, device,
            to_float=True, collect_val_batches=True)
        model.eval()
        sids = [str(s) for b in batches for s in b["subject_ids"]]
        bz = np.load(ROOT / f"data/canonical/tabpfn_outer_fold{fold}.npz", allow_pickle=True)
        bmap = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_tabpfn"])}
        tmap = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_true"])}
        base = np.array([bmap[s] for s in sids])
        y = np.array([tmap[s] for s in sids])
        canon = base + predict_masked(model, batches, device, None, None)
        occ = np.stack([base + predict_masked(model, batches, device, c, keep)
                        for c in range(N_CT)])
        out[fold] = {"sids": sids, "y": y, "canon": canon, "occ": occ}
        print(f"    fold {fold}: {len(sids)} donors, canonical composite R2 {r2(y, canon):+.4f}",
              flush=True)
        del model, dm, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def verify_mask(root: str, keep: set[str], device, cts=(30, 5)) -> dict:
    """Run the donor mask against its own degenerate cases before any of its numbers are believed.

    A mask that silently did nothing, and a mask that always zeroed every donor, both produce a
    clean-looking ordering. Only the degenerate cases tell them apart, so they are measured rather
    than argued from the indexing expression:

      keep = every donor  -> must reproduce the cohort-wide occlusion
      keep = no donor     -> must reproduce the canonical forward
      keep = half         -> must NOT reproduce either, or the mask is inert

    Run on fold 0 of one model, which is enough to characterise an indexing bug.
    """
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs/default.yaml"),
                          OmegaConf.load(ROOT / "configs/resdec_mhe/canonical.yaml"))
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = 0
    cfg.data.metadata_path = str(ROOT / "data/metadata_ROSMAP")
    cfg.data.precomputed_dir = str(ROOT / "data/precomputed")
    ck = pick_max_r2_ckpt(ROOT / root / "fold0" / "checkpoints")
    model, dm, batches = load_fold_model_and_val_batches(
        cfg, ck, str(ROOT / "outputs/splits.json"), 0, device, to_float=True,
        collect_val_batches=True)
    model.eval()
    allsids = {str(s) for b in batches for s in b["subject_ids"]}
    half = set(sorted(allsids)[: len(allsids) // 2])
    out = {}
    canon = predict_masked(model, batches, device, None, None)
    for ct in cts:
        wide = predict_masked(model, batches, device, ct, None)
        out[f"ct{ct}"] = {
            "keep_all_vs_cohort_wide_max_abs": float(np.abs(
                predict_masked(model, batches, device, ct, allsids) - wide).max()),
            "keep_none_vs_canonical_max_abs": float(np.abs(
                predict_masked(model, batches, device, ct, set()) - canon).max()),
            "keep_half_vs_cohort_wide_max_abs": float(np.abs(
                predict_masked(model, batches, device, ct, half) - wide).max()),
        }
    del model, dm, batches
    if device.type == "cuda":
        torch.cuda.empty_cache()
    out["fold"] = 0
    out["pred_root"] = root
    out["reading"] = (
        "The first two must sit at float32 forward noise and the third must not. A mask that did "
        "nothing would drive the third to the same magnitude as the first; a mask that always zeroed "
        "everything would drive the second up.")
    return out


def deltas_on(folds: dict, keep: set[str]) -> tuple[np.ndarray, list[float], list[int]]:
    """Per-cell-type delta R2 and the per-fold canonical R2, scored on ``keep`` only."""
    out = np.zeros(N_CT)
    idx = {f: np.flatnonzero([str(s) in keep for s in d["sids"]]) for f, d in folds.items()}
    canon = [r2(d["y"][idx[f]], d["canon"][idx[f]]) for f, d in folds.items()]
    for c in range(N_CT):
        vals = [r2(d["y"][idx[f]], d["canon"][idx[f]]) - r2(d["y"][idx[f]], d["occ"][c][idx[f]])
                for f, d in folds.items()]
        out[c] = float(np.nanmean(vals))
    return out, canon, [int(v.size) for v in idx.values()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--models", nargs="*", default=None,
                    help="subset of model labels to run; default all five")
    ap.add_argument("--masks", nargs="*", default=list(MASKS))
    ap.add_argument("--skip-mask-check", action="store_true",
                    help="skip the degenerate-case verification of the donor mask (it needs a GPU)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    device = torch.device(args.device)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    present = np.array([int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1])
    assign = json.loads(COMPONENT_MAP.read_text())["assign"]
    strata = {
        "dlpfc_only": {d for d, v in assign.items() if v == "dlpfc_only"},
        "multiregion_component_any_cells": {d for d, v in assign.items() if v != "dlpfc_only"},
    }
    wide = json.loads(COHORT_WIDE.read_text())["strata"]

    models = [m for m in MODELS if args.models is None or m[0] in args.models]
    results: dict = {}
    t0 = time.time()
    mask_check = None
    if not args.skip_mask_check:
        print("  verifying the donor mask against its degenerate cases", flush=True)
        mask_check = verify_mask(models[0][1], strata[args.masks[0]], device)
        for k, v in mask_check.items():
            if isinstance(v, dict):
                print(f"    {k}: keep=all vs wide {v['keep_all_vs_cohort_wide_max_abs']:.3e}, "
                      f"keep=none vs canonical {v['keep_none_vs_canonical_max_abs']:.3e}, "
                      f"keep=half vs wide {v['keep_half_vs_cohort_wide_max_abs']:.3e}", flush=True)
    for mask in args.masks:
        keep = strata[mask]
        for label, root in models:
            cache = CACHE_DIR / f"restricted_{mask}__{label}.npz"
            if cache.exists():
                z = np.load(cache, allow_pickle=True)
                folds = {int(k): z[k].item() for k in z.files if k not in ("root", "mask")}
                if str(z["root"].item()) != root or str(z["mask"].item()) != mask:
                    raise SystemExit(f"{cache} was built for root {z['root'].item()!r} / mask "
                                     f"{z['mask'].item()!r}; refusing to reuse it for {root!r} / "
                                     f"{mask!r}.")
                print(f"  reusing {cache.name}", flush=True)
            else:
                print(f"  collecting {mask} / {label} ({len(keep)} donors occluded)", flush=True)
                folds = collect(root, keep, args.folds, device)
                payload = {str(k): np.array(v, dtype=object) for k, v in folds.items()}
                payload["root"] = np.array(root, dtype=object)
                payload["mask"] = np.array(mask, dtype=object)
                np.savez_compressed(cache, **payload)
            dv, canon, n_scored = deltas_on(folds, keep)
            order = [names[int(c)] for c in present[np.argsort(-dv[present])]]
            wide_delta = wide[mask]["delta_r2_canonical_minus_occluded"][label]
            wide_vec = np.array([wide_delta[names[int(c)]] for c in present])
            results.setdefault(mask, {})[label] = {
                "n_donors_occluded_and_scored": len(keep),
                "n_scored_per_fold": n_scored,
                "canonical_composite_r2_per_fold": canon,
                "canonical_composite_r2_mean": float(np.nanmean(canon)),
                "ordering": order,
                "delta_r2_canonical_minus_occluded": {names[int(c)]: float(dv[c]) for c in present},
                f"{FOCUS}_rank": order.index(FOCUS) + 1,
                f"{FOCUS}_delta": float(dv[[i for i, n in names.items() if n == FOCUS][0]]),
                f"{FOCUS}_delta_cohort_wide_occlusion": float(wide_delta[FOCUS]),
                f"{FOCUS}_rank_cohort_wide_occlusion": wide[mask][f"{FOCUS}_rank_per_model"][label],
                "spearman_vs_cohort_wide_occlusion_same_stratum": float(
                    stats.spearmanr(wide_vec, dv[present]).statistic),
                "delta_span_over_present_roster": float(dv[present].max() - dv[present].min()),
            }

    payload = {
        "estimand": (
            "Residual-arm LOCO delta R2 with the occlusion applied ONLY to a stratum's donors and "
            "scored on the same donors, contrasted against the cohort-wide occlusion scored on that "
            "same stratum. Isolates a stratum's own pseudobulk rows from the cross-donor attention "
            "pathway."),
        "k": args.k, "n_present_cell_types": int(present.size),
        "strata_sizes": {m: len(strata[m]) for m in args.masks},
        "per_mask": results,
        "mask_verification": mask_check,
        "summary": {
            m: {
                f"{FOCUS}_top{args.k}_in": sum(v[f"{FOCUS}_rank"] <= args.k
                                               for v in results[m].values()),
                f"{FOCUS}_rank1_in": sum(v[f"{FOCUS}_rank"] == 1 for v in results[m].values()),
                f"{FOCUS}_ranks": {k: v[f"{FOCUS}_rank"] for k, v in results[m].items()},
                f"{FOCUS}_ranks_cohort_wide": {
                    k: v[f"{FOCUS}_rank_cohort_wide_occlusion"] for k, v in results[m].items()},
                "top_k_counts": {
                    names[int(c)]: sum(names[int(c)] in v["ordering"][: args.k]
                                       for v in results[m].values())
                    for c in present},
                "rank1_counts": {
                    names[int(c)]: sum(v["ordering"][0] == names[int(c)]
                                       for v in results[m].values())
                    for c in present},
            } for m in results},
        "bounds": (
            "Zero-out ablation at inference with NO refitting, which is partial occlusion of a "
            "feature block and not the literature's leave-one-covariate-out. Effect sizes are small "
            "and the ORDER is what is reportable, with the effect sizes beside it. The two strata "
            "differ in n by roughly four-fold, so a rank that moves between them is read against the "
            "power-matched nulls in loco_ordering_by_cohort_component.json, never on its own. This "
            "arm changes the OCCLUSION as well as the scored set, so it is not comparable to the "
            "recorded 516-donor count; its comparator is the cohort-wide occlusion scored on the "
            "SAME stratum, which is the field named beside every value."),
        "provenance": {
            "component_map": str(COMPONENT_MAP.relative_to(ROOT)),
            "comparator": str(COHORT_WIDE.relative_to(ROOT)),
            "prediction_caches": str(CACHE_DIR.relative_to(ROOT)),
            "n_folds": args.folds, "device": str(device),
            "elapsed_min": round((time.time() - t0) / 60, 2),
            "git_commit": git_sha(ROOT),
        },
    }
    args.out.write_text(json.dumps(payload, indent=2))

    for m, blk in payload["summary"].items():
        print(f"\n== occlusion restricted to {m} (n={payload['strata_sizes'][m]})")
        print(f"   {FOCUS}: top-{args.k} in {blk[f'{FOCUS}_top{args.k}_in']}/{len(results[m])}, "
              f"rank-1 in {blk[f'{FOCUS}_rank1_in']}/{len(results[m])}")
        print(f"   {FOCUS} rank, restricted occlusion: "
              f"{list(blk[f'{FOCUS}_ranks'].values())}")
        print(f"   {FOCUS} rank, cohort-wide occlusion: "
              f"{list(blk[f'{FOCUS}_ranks_cohort_wide'].values())}")
        for label, v in results[m].items():
            print(f"     {label:<26} delta {v[f'{FOCUS}_delta']:+.5f} "
                  f"(cohort-wide {v[f'{FOCUS}_delta_cohort_wide_occlusion']:+.5f})  "
                  f"rho vs cohort-wide {v['spearman_vs_cohort_wide_occlusion_same_stratum']:+.3f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
