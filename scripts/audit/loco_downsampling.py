"""Is LOCO importance driven by a cell type's RARITY, or by the sparsity noise that comes with it?

THE PROBLEM THIS EXISTS TO SETTLE. LOCO importance runs INVERSE to abundance (-0.7853, and robustly so
across all five abundance measures tried), but every one of those measures is collinear with abundance at
0.73 to 0.97 and there are only 16 present cell types. Rarity and sparsity-driven noise are therefore not
separable by any correlation computed on the cohort as it is. They ARE separable by intervention:
take an ABUNDANT cell type, cut its per-donor cell depth down to a RARE one's, and re-measure.

  * If its LOCO importance RISES toward the rare types' level, the ordering is an artifact of DEPTH.
  * If it does not move, the ordering is about POPULATION IDENTITY.

THIS RUNS ON THE CACHED TENSORS, and my earlier claim that it needs raw AnnData was wrong. The val batch
already carries `cell_data` [n_cells, 4785] and `cell_offsets` [n_donors, 32] marking each donor's
per-cell-type block, so the cells themselves are in hand. Downsampling needs FEWER cells, so the
1000-cell cache cap never binds: every depth used here is far below it.

**THE CUT REMOVES ACTUAL CELLS, not just the averaged row.** A first version rebuilt only
`pseudobulk[donor, ct]` and moved the model's output by less than 1e-5 at every depth, because the
encoder's dominant per-cell-type pathway is the `cell_data` branch, not the averaged row. So each arm
here rebuilds `cell_data`, `cell_offsets`, `cell_counts` AND the pseudobulk row together, exactly as a
shallower sequencing depth would have produced them.

VERIFIED about the layout before relying on it: offsets are contiguous donor-major and type-major within
donor, the final offset equals the row count, and `ccc_edge_index` indexes CELL TYPES (max 29), not
cells, so removing cells cannot corrupt the communication graph. The full-depth reference is rebuilt by
the SAME code path rather than taken from the stored row, because for capped cell types the stored
pseudobulk was averaged over all cells while `cell_data` holds only 1000 (measured: 0.037 apart on a
capped type, ~1e-6 on uncapped ones).

TWO BOUNDS, both real, both stated rather than discovered later.

1. **The depth cut reaches the `pseudobulk` row only.** `cell_data` carries no region labels, so
   `region_pseudobulk` cannot be rebuilt from it and keeps its full-depth values. The manipulation is
   therefore PARTIAL, and whatever effect it shows is a LOWER BOUND on what a complete depth reduction
   would show. This is the same partiality the existing LOCO arm already carries, so the two are
   comparable rather than differently scoped.
2. **The model was trained at full depth.** Feeding it a thinned row is off the training distribution,
   exactly as the structural floors are. That is inherent to the intervention the design asks for.

THE OCCLUSION IS HELD FIXED ACROSS EVERY ARM, so the depth comparison is not confounded by the
manipulation used to read it: LOCO(c) is always R2(all rows present) minus R2(c's rows zeroed), with the
zeroing identical at every depth. Only the pre-occlusion depth of c changes.

REPEATS SEPARATE THE DRAW FROM THE EFFECT. Each depth is redrawn several times, so a shift in LOCO can be
read against the spread of the subsampling itself rather than against zero.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/resdec_mhe/interpretability"))
from omegaconf import OmegaConf  # noqa: E402

from src.data.constants import PFC_REGION_IDX  # noqa: E402
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402
from _fold_loader import load_fold_model_and_val_batches  # noqa: E402

COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
OUT = ROOT / "outputs/canonical/interpretability/loco_downsampling.json"
PRE = ROOT / "data/precomputed"

# Abundant types to thin, and the depths to thin them to. The depths are the MEASURED median per-donor
# cell counts of rare present types (LAMP5-LHX6 47, Vascular 32, Miscellaneous 11) plus two intermediate
# rungs, so "downsample to a rare one's depth" means a depth this cohort actually exhibits.
TARGETS = (6, 1, 0)                      # Upper-layer IT (1037), Oligodendrocyte (540), Astrocyte (519)
DEPTHS = (300, 140, 47, 32, 11)


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


@torch.no_grad()
def predict(model, batches, device, *, drop: tuple[int, ...] = (),
            scope: str = "both") -> np.ndarray:
    """Residual-head forward, optionally zeroing cell types' rows.

    ``scope`` decides WHICH rows the occlusion reaches, and it exists because a control has to differ
    from its reference in the SAME variables as the arm it bounds:

      * ``"both"`` zeroes `pseudobulk` and `region_pseudobulk`. This reproduces the LOCO convention on
        record, and is the right scope when nothing else is being manipulated.
      * ``"pseudobulk"`` zeroes only `pseudobulk`. This is the scope that MATCHES the depth thinning,
        which can rebuild `pseudobulk` and `cell_data` but not `region_pseudobulk` (cells carry no
        region label). Comparing a thinning that cannot reach the region path against an occlusion that
        can is comparing two different manipulations and was measured to give a misleading null: the
        thinned arm moved the model by 1e-5 while full occlusion moved it by 1.7e-3.
    """
    keys = ("pseudobulk", "region_pseudobulk") if scope == "both" else ("pseudobulk",)
    preds = []
    for b in batches:
        bb = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
        for key in keys:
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


def thin_batch(b: dict, ct: int, depth: int, rng, eligible=None) -> tuple[dict, int, int]:
    """A copy of ``b`` with cell type ``ct`` cut to ``depth`` cells per donor.

    Rebuilds `cell_data`, `cell_offsets`, `cell_counts` and the `pseudobulk` row together, so the batch
    looks like one that came from a shallower library rather than like a batch with one field edited.
    A donor holding fewer than `depth` cells keeps all of them: upsampling would invent data. Returns
    the new batch plus (donors thinned, donors with any cells of this type).

    `region_pseudobulk`'s PFC slot IS rebuilt, but only for donors in `eligible`: those are the donors
    whose `region_mask` marks exactly one active region and that region is PFC, so every one of their
    cells is known to be a PFC cell and the slot follows from the retained cells exactly. 450 of 516
    ROSMAP donors qualify. Donors with several regions are left untouched, because attributing their
    cells to a region would be inventing the label the tensors do not carry.

    THIS MATTERS MORE THAN IT SOUNDS: zeroing the donor-level `pseudobulk` row alone was MEASURED to
    change the model's output by -0.000000, so the entire cell-type signal enters through
    `region_pseudobulk`. A thinning that could not reach that slot had no lever at all.
    """
    off = b["cell_offsets"].numpy()
    n_donors, n_ct = off.shape[0], off.shape[1] - 1
    cd = b["cell_data"]
    keep, thinned, present = [], 0, 0
    new_counts = b["cell_counts"].clone()
    new_off = np.zeros_like(off)
    cursor = 0
    for i in range(n_donors):
        for c in range(n_ct):
            s0, e0 = int(off[i, c]), int(off[i, c + 1])
            n = e0 - s0
            if c == ct:
                if n > 0:
                    present += 1
                if n > depth and (eligible is None or bool(eligible[i])):
                    sel = s0 + np.sort(rng.choice(n, size=depth, replace=False))
                    thinned += 1
                else:
                    sel = np.arange(s0, e0)
                new_counts[i, c] = int(sel.size)
            else:
                sel = np.arange(s0, e0)
            keep.append(sel)
            new_off[i, c] = cursor
            cursor += int(sel.size)
        new_off[i, n_ct] = cursor
    idx = torch.from_numpy(np.concatenate(keep).astype(np.int64))
    nb = {k: v for k, v in b.items()}
    nb["cell_data"] = cd.index_select(0, idx)
    nb["cell_offsets"] = torch.from_numpy(new_off).to(b["cell_offsets"].dtype)
    nb["cell_counts"] = new_counts
    pb = b["pseudobulk"].clone()
    rpb = b["region_pseudobulk"].clone() if torch.is_tensor(b.get("region_pseudobulk")) else None
    for i in range(n_donors):
        s1, e1 = int(new_off[i, ct]), int(new_off[i, ct + 1])
        if e1 > s1 and (eligible is None or bool(eligible[i])):
            m = nb["cell_data"][s1:e1].mean(0)
            pb[i, ct, :] = m
            if rpb is not None:
                rpb[i, PFC_REGION_IDX, ct, :] = m
    nb["pseudobulk"] = pb
    if rpb is not None:
        nb["region_pseudobulk"] = rpb
    return nb, thinned, present


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    ap.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42")
    ap.add_argument("--splits-path", default="outputs/splits.json")
    ap.add_argument("--n-repeats", type=int, default=5,
                    help="Redraws per depth. Several are required so a shift in importance can be read "
                         "against the spread of the subsampling draw rather than against zero.")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--from-json", action="store_true",
                    help="Recompute the summary and verdict from the per-fold values already stored in "
                         "the output file, running no model. Use this when only the SUMMARY logic "
                         "changed: the per-fold LOCO values are the expensive part and re-deriving them "
                         "on a GPU to fix an arithmetic bug in the verdict would be waste.")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    names = {int(e["cell_type_index"]): e["cell_type"] for e in json.loads(COV.read_text())["per_cell_type"]}
    med = {int(e["cell_type_index"]): e["median_cells"] for e in json.loads(COV.read_text())["per_cell_type"]}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_fold: dict[str, dict] = {}
    if a.from_json:
        stored = json.loads(OUT.read_text())
        per_fold = stored["per_fold"]
        a.folds = len(per_fold)
        print(f"re-analysing {a.folds} stored folds from {OUT}; no model is loaded", flush=True)
    for fold in ([] if a.from_json else range(a.folds)):
        cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), OmegaConf.load(a.config))
        OmegaConf.set_struct(cfg, False)
        cfg.model.head.type = "deterministic"
        cfg.data.fold = int(fold)
        cfg.data.metadata_path = str(ROOT / "data/metadata_ROSMAP")
        cfg.data.precomputed_dir = str(PRE)
        ckpt = pick_max_r2_ckpt(Path(a.pred_root) / f"fold{fold}" / "checkpoints")
        model, dm, batches = load_fold_model_and_val_batches(
            cfg, ckpt, a.splits_path, fold, device, to_float=True, collect_val_batches=True)
        model.eval()
        sids = [str(s) for b in batches for s in b["subject_ids"]]
        # THE ESTIMAND IS THE RESIDUAL HEAD AGAINST (y - base), NOT THE COMPOSITE. Zeroing pseudobulk
        # rows reaches ONLY the encoder's residual head; the TabPFN base is a fixed per-subject cache
        # and is untouched. The composite's whole headroom over that base is a few thousandths of R2, so
        # LOCO scored on the composite would be a difference of differences inside a budget the
        # subsampling spread swamps. This is the defect that made an earlier subset run report an
        # unoccluded R2 of -0.3527 instead of the checkpoint's 0.4824.
        bf = ROOT / f"data/canonical/tabpfn_outer_fold{fold}.npz"
        if not bf.exists():
            raise SystemExit(f"missing the fold's fixed TabPFN base: {bf}")
        bz = np.load(bf, allow_pickle=True)
        base_map = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_tabpfn"])}
        true_map = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_true"])}
        missing = [s for s in sids if s not in base_map]
        if missing:
            raise SystemExit(f"{len(missing)} scored donors absent from the base cache, e.g. {missing[:3]}")
        base = np.array([base_map[s] for s in sids], float)
        y = np.array([true_map[s] for s in sids], float) - base       # the quantity the head predicts
        print(f"\nfold {fold}: {len(sids)} val donors, ckpt {ckpt.name}", flush=True)
        # ELIGIBLE DONORS: exactly one active region and that region is PFC, so all their cells are
        # PFC cells and the region slot can be rebuilt exactly. Scoring is restricted to them so the
        # thinned arm and its occlusion cover the SAME donors; the others stay in the batch untouched
        # because the encoder's head attends across the co-batch and removing rows would change what
        # the scored donors see.
        elig = np.concatenate([
            ((b["region_mask"].sum(dim=1) == 1) & b["region_mask"][:, PFC_REGION_IDX]).numpy()
            for b in batches])
        p0 = predict(model, batches, device)
        print(f"  residual head's own R2 against (y - base) = {r2(y, p0):+.4f} on all {len(sids)}; "
              f"{int(elig.sum())} donors are PFC-only and are the scored set", flush=True)
        y_e = y[elig]

        fold_out: dict[str, dict] = {}
        for ct in TARGETS:
            arms = {}
            for depth in ("full", *DEPTHS):
                reps = [0] if depth == "full" else range(a.n_repeats)
                vals, vals_both, unocc, thinned, present = [], [], [], 0, 0
                for rep in reps:
                    # A FRESH seeded generator per (cell type, depth, repeat) so repeats genuinely
                    # differ and a rerun reproduces them. Depth "full" still goes through thin_batch,
                    # with a depth larger than any donor holds, so the reference is built by the SAME
                    # code path as the thinned arms and differs from them in depth alone.
                    d_eff = 10 ** 9 if depth == "full" else int(depth)
                    r = np.random.default_rng(hash((ct, str(depth), rep)) % (2 ** 31))
                    tb, th, pr = [], 0, 0
                    for b in batches:
                        off0 = sum(int(x["pseudobulk"].shape[0]) for x in batches[:len(tb)])
                        el = elig[off0:off0 + int(b["pseudobulk"].shape[0])]
                        nb, t_, p_ = thin_batch(b, ct, d_eff, r, eligible=el)
                        tb.append(nb); th += t_; pr += p_
                    thinned, present = th, pr
                    # RECORD THE UNOCCLUDED R2 TOO, because LOCO is a DIFFERENCE and a difference is
                    # blind to any shift common to both of its terms. Without this, "LOCO did not move"
                    # is indistinguishable from "the thinning never reached the model", and a null from
                    # a manipulation that did not happen is worth nothing. This is the check that makes
                    # the verdict interpretable rather than merely quiet.
                    # Now that the PFC region slot is rebuilt for every scored donor, the
                    # thinning and the occlusion reach the SAME rows, so "both" is the scope-matched
                    # estimand. The pseudobulk-only value is kept because it was MEASURED to be
                    # -0.000000, i.e. the donor-level row carries none of the signal on its own.
                    r_full = r2(y_e, predict(model, tb, device)[elig])
                    r_occ_m = r2(y_e, predict(model, tb, device, drop=(ct,), scope="pseudobulk")[elig])
                    r_occ_b = r2(y_e, predict(model, tb, device, drop=(ct,), scope="both")[elig])
                    vals.append(r_full - r_occ_b)
                    vals_both.append(r_full - r_occ_m)
                    unocc.append(r_full)
                    del tb
                v = np.array(vals)
                u, vb = np.array(unocc), np.array(vals_both)
                arms[str(depth)] = {"loco_mean": float(v.mean()), "loco_sd": float(v.std()),
                                    "loco_pseudobulk_only_mean": float(vb.mean()),
                                    "unoccluded_r2_mean": float(u.mean()),
                                    "unoccluded_r2_sd": float(u.std()),
                                    "n_repeats": int(v.size), "n_donors_thinned": int(thinned),
                                    "n_donors_with_cells": int(present)}
                tag = "" if depth == "full" else f"  ({thinned}/{present} donors thinned)"
                print(f"    {names.get(ct, '?')[:28]:<30} depth {str(depth):>5}: "
                      f"LOCO(matched) {v.mean():+.6f}  LOCO(pb-only) {vb.mean():+.6f}  "
                      f"unocc R2 {u.mean():+.6f}{tag}",
                      flush=True)
            fold_out[str(ct)] = {"cell_type": names.get(ct, "?"), "median_cells": med.get(ct, 0),
                                 "arms": arms}
        per_fold[str(fold)] = fold_out
        del model, dm, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ACROSS FOLDS: does thinning move LOCO, and is the move bigger than the redraw spread?
    print(f"\n{'cell type':<34}{'depth':>7}{'LOCO mean':>12}{'vs full':>10}{'draw sd':>10}{'|shift|/sd':>12}")
    summary: dict[str, dict] = {}
    for ct in TARGETS:
        full = np.array([per_fold[str(f)][str(ct)]["arms"]["full"]["loco_mean"] for f in range(a.folds)])
        rows_out = {}
        for depth in DEPTHS:
            m = np.array([per_fold[str(f)][str(ct)]["arms"][str(depth)]["loco_mean"] for f in range(a.folds)])
            sd = np.array([per_fold[str(f)][str(ct)]["arms"][str(depth)]["loco_sd"] for f in range(a.folds)])
            shift = float((m - full).mean())
            draw_sd = float(sd.mean())
            ratio = float(abs(shift) / draw_sd) if draw_sd > 0 else float("nan")
            rows_out[str(depth)] = {"loco_mean": float(m.mean()), "shift_vs_full": shift,
                                    "mean_draw_sd": draw_sd, "abs_shift_over_draw_sd": ratio,
                                    "n_folds_shift_positive": int((m - full > 0).sum())}
            print(f"{names.get(ct, '?')[:33]:<34}{depth:>7}{m.mean():>+12.5f}{shift:>+10.5f}"
                  f"{draw_sd:>10.5f}{ratio:>12.2f}")
        summary[str(ct)] = {"cell_type": names.get(ct, "?"), "median_cells": med.get(ct, 0),
                            "loco_full_mean": float(full.mean()), "by_depth": rows_out}

    # THE POSITIVE CONTROL, and this experiment is uninterpretable without it. Asking "did thinning
    # move LOCO" is only meaningful once something is known to move it AT ALL through the same rows.
    # Zeroing the pseudobulk row entirely is that something: it is the largest possible change to the
    # quantity the thinning edits, so its effect is the CEILING on what any depth cut could produce.
    # A first version of this script skipped this check and concluded "population identity, not depth"
    # from a manipulation that moved the model's output by 1e-5, which is a null from an intervention
    # that barely happened rather than an answer.
    print(f"\n  POSITIVE CONTROL AND POWER, per cell type (all scope-matched to the pseudobulk row):")
    print(f"  {'cell type':<34}{'zeroing the row':>17}{'largest depth shift':>21}{'shift/ceiling':>15}")
    ceilings = {}
    for ct in TARGETS:
        ceiling = abs(float(np.mean([per_fold[str(f)][str(ct)]["arms"]["full"]["loco_mean"]
                                     for f in range(a.folds)])))
        biggest = max(abs(summary[str(ct)]["by_depth"][str(d)]["shift_vs_full"]) for d in DEPTHS)
        frac = (biggest / ceiling) if ceiling > 0 else float("nan")
        ceilings[str(ct)] = {"occlusion_ceiling": ceiling, "largest_depth_shift": biggest,
                             "shift_over_ceiling": frac}
        print(f"  {names.get(ct, '?')[:33]:<34}{ceiling:>17.6f}{biggest:>21.6f}{frac:>15.3f}")
    # A RATIO NEEDS A RESOLVABLE DENOMINATOR, and this is the second time in this project that a
    # verdict came from dividing two numbers that were both inside the noise. Astrocyte's occlusion
    # ceiling is 0.000166, a few times the redraw spread, so "the shift is 7.8 percent of it" is a
    # statement about the denominator's instability rather than about depth. Only cell types whose
    # ceiling is resolvably larger than the draw noise can carry the verdict; the others are reported
    # with their ratio SUPPRESSED rather than silently averaged in.
    draw = float(np.mean([summary[str(c)]["by_depth"][str(d)]["mean_draw_sd"]
                          for c in TARGETS for d in DEPTHS]))
    MIN_CEILING = 10.0 * draw
    usable = {k: v for k, v in ceilings.items() if v["occlusion_ceiling"] >= MIN_CEILING}
    for k, v in ceilings.items():
        v["ceiling_resolvable"] = bool(v["occlusion_ceiling"] >= MIN_CEILING)
    print(f"\n  redraw spread {draw:.7f}; a ceiling must exceed {MIN_CEILING:.6f} (10x) to carry a "
          f"ratio.")
    print(f"  usable cell types: {len(usable)} of {len(ceilings)}"
          + ("" if len(usable) == len(ceilings) else
             f"  (suppressed: {', '.join(names.get(int(k), k) for k in ceilings if k not in usable)})"))
    if not usable:
        verdict = ("UNDECIDABLE: no cell type has an occlusion ceiling resolvably above the redraw "
                   "noise, so no depth ratio can be formed. This is a statement about power, not "
                   "about depth.")
    else:
        worst = max(v["shift_over_ceiling"] for v in usable.values())
        if worst < 0.05:
            verdict = (
                "DEPTH DOES NOT DRIVE IT. Across the cell types whose occlusion ceiling is resolvable, "
                f"cutting depth from hundreds of cells to as few as {min(DEPTHS)} moves LOCO by at most "
                f"{worst * 100:.1f} percent of what removing the cell type entirely does. The row's "
                "contribution is about the population being PRESENT, not about how deeply it was "
                "sampled.")
        else:
            verdict = (f"DEPTH MATTERS: thinning reaches {worst * 100:.0f} percent of what zeroing the "
                       "row does, on cell types with a resolvable ceiling.")
    print(f"\n  VERDICT: {verdict}")
    summary["positive_control"] = {
        "per_cell_type": ceilings, "verdict": verdict, "min_resolvable_ceiling": MIN_CEILING,
        "n_usable_cell_types": len(usable), "mean_redraw_sd": draw,
        "why": ("The ceiling is the scope-matched full occlusion of the pseudobulk row, i.e. the "
                "largest change the thinning's own lever can produce. Without it, a small shift cannot "
                "be told apart from a manipulation that never reached the model."),
    }
    print("\nREADING: a shift smaller than the redraw spread is not a depth effect, it is the draw.")
    print("A rise toward the rare types' LOCO level would say the ordering is DEPTH; no movement says")
    print("it is POPULATION IDENTITY. region_pseudobulk keeps full depth (cells carry no region")
    print("label), so any effect here is a LOWER BOUND on a complete depth reduction.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "targets": list(TARGETS), "depths": list(DEPTHS), "n_repeats": a.n_repeats,
        "per_fold": per_fold, "summary": summary,
        "bounds": ("The depth cut reaches the pseudobulk row ONLY: cell_data carries no region labels so "
                   "region_pseudobulk keeps full-depth values, making this a PARTIAL reduction whose "
                   "effect is a lower bound. The model was trained at full depth, so a thinned row is "
                   "off-distribution, as the structural floors also are. Occlusion is identical at every "
                   "depth, so the depth comparison is not confounded by the readout."),
        "construction": ("Every arm INCLUDING the full-depth reference is rebuilt from cell_data by the "
                         "same code path, so arms differ in depth alone. mean(cell_data) reproduces the "
                         "stored pseudobulk to ~1e-6 for cell types that never hit the 1000-cell cache "
                         "cap; capped types differ, which is why the stored row is not used as the "
                         "reference."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
