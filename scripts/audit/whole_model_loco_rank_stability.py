"""Is the WHOLE-MODEL LOCO ordering stable under donor resampling?

WHY. EXP-256 estimated rank stability for the RESIDUAL arm only (encoder occluded, TabPFN base held
fixed). The whole-model arm exists and gives a different ordering (EXP-268, control doc 1.11) and has
never had a stability estimate. Since section 1.11 established that the whole model's delta-R2 column is
CALIBRATION-dominated -- delta-R2 and delta-Spearman diverge by up to 24x, because a tabular base handed
a zeroed feature block its fitted context never contained shifts in scale while preserving rank -- this
script measures stability on **delta-Spearman**, and reports delta-R2 beside it only so the divergence
stays visible.

NO NEW PRIMITIVES. `base_ct_deltas`, `residual_ct_deltas`, `deployed_residual_forward` and
`_load_base_context` are imported from the deployed producer, so the composites here are built by the
same code that wrote the record. Reimplementing them would risk a second convention.

    base(CT c zeroed) = base_unocc + base_delta[:, c]
    true_composite(c) = base_unocc + base_delta[:, c] + f1_occluded(c)
    canonical         = base_unocc + f1_unocc

PRECONDITION. The recomputed per-cell-type true_composite delta-R2 must reproduce the stored
`whole_model/loco/loco_per_celltype.json` before anything derived is reported.

BOUND CARRIED FROM EXP-269. Resampling donors with the fold models FIXED measures scoring-set noise and
is blind to training variance. On the residual arm that distinction mattered enormously: within-model
stability was +0.5735 and across five independently trained models it was +0.3415. **Whatever this
script returns is therefore an UPPER BOUND on whole-model ordering stability**, and the cross-seed
version is the stronger design.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/resdec_mhe/interpretability"))

from src.analysis.whole_model.occlusion import (  # noqa: E402
    base_ct_deltas,
    residual_ct_deltas,
    deployed_residual_forward,
)
from src.utils.provenance import pick_max_r2_ckpt  # noqa: E402
from _fold_loader import load_fold_model_and_val_batches  # noqa: E402
import run_loco_zero_out as PROD  # noqa: E402

COV = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
REC = ROOT / "outputs/canonical/interpretability/whole_model/loco/loco_per_celltype.json"
OUT = ROOT / "outputs/canonical/interpretability/whole_model_loco_rank_stability.json"
PRED = ROOT / "outputs/canonical/interpretability/whole_model_loco_predictions.npz"


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    d = ((y - y.mean()) ** 2).sum()
    return float(1.0 - ((y - p) ** 2).sum() / d) if d > 0 else float("nan")


def sp(y, p) -> float:
    return float(stats.spearmanr(y, p).statistic)


def collect(a, device):
    """Per-fold per-donor canonical and per-cell-type whole-model composites."""
    for key, val in (("metadata_path", Path(a.metadata_path) / "metadata.csv"),
                     ("precomputed_dir", Path(a.precomputed_dir))):
        if not val.exists():
            raise SystemExit(f"cfg.data.{key} resolves to {val}, which does not exist. "
                             f"Pass --{key.replace('_', '-')}.")
    splits = json.loads(Path(a.splits_path).read_text())
    out = {}
    for fold in range(a.folds):
        # cfg is rebuilt PER FOLD and carries cfg.data.fold, matching the invocation in
        # loco_rank_stability.py. The loader takes (cfg, ckpt, splits_path, fold, device)
        # POSITIONALLY; there is no `ckpt=` keyword.
        cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"), OmegaConf.load(a.config))
        OmegaConf.set_struct(cfg, False)
        cfg.model.head.type = "deterministic"
        cfg.data.fold = int(fold)
        cfg.data.metadata_path = str(a.metadata_path)
        cfg.data.precomputed_dir = str(a.precomputed_dir)
        X_ctx, y_ctx, idx = PROD._load_base_context(cfg, a, fold, splits)
        ck = pick_max_r2_ckpt(Path(a.pred_root) / f"fold{fold}" / "checkpoints")
        model, dm, batches = load_fold_model_and_val_batches(
            cfg, ck, a.splits_path, fold, device, to_float=True, collect_val_batches=True)
        model.eval()
        bu, f1u, bd, rd, ty = [], [], [], [], []
        for batch in batches:
            bdev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            qpb = bdev["pseudobulk"].detach().cpu().numpy()
            d_b, u_b = base_ct_deltas(qpb, X_ctx, y_ctx, idx, seed=a.seed, device=str(device),
                                      return_unoccluded=True,
                                      predict_chunk_size=a.predict_chunk_size)
            bd.append(np.asarray(d_b, float))
            bu.append(np.asarray(u_b, float))
            rd.append(np.asarray(residual_ct_deltas(model, bdev), float))
            f1u.append(np.asarray(deployed_residual_forward(model, bdev), float))
            ty.append(np.asarray(bdev["cognition"].detach().cpu().numpy().reshape(-1), float))
        out[fold] = {"base_unocc": np.concatenate(bu), "f1_unocc": np.concatenate(f1u),
                     "base_delta": np.concatenate(bd), "residual_delta": np.concatenate(rd),
                     "y": np.concatenate(ty)}
        print(f"  fold {fold}: {len(out[fold]['y'])} donors, "
              f"canonical R2 {r2(out[fold]['y'], out[fold]['base_unocc'] + out[fold]['f1_unocc']):+.4f}",
              flush=True)
        del model, dm, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def per_ct(folds, rows=None):
    """Per-cell-type mean-over-folds delta-R2 and delta-Spearman for the whole-model arm."""
    n_ct = next(iter(folds.values()))["base_delta"].shape[1]
    dr2, dsp = np.zeros(n_ct), np.zeros(n_ct)
    for f in sorted(folds):
        d = folds[f]
        keep = np.arange(len(d["y"])) if rows is None else rows[f]
        y = d["y"][keep]
        canon = (d["base_unocc"] + d["f1_unocc"])[keep]
        c_r2, c_sp = r2(y, canon), sp(y, canon)
        for c in range(n_ct):
            occ = (d["base_unocc"] + d["base_delta"][:, c] + d["f1_unocc"] + d["residual_delta"][:, c])[keep]
            dr2[c] += (r2(y, occ) - c_r2) / len(folds)
            dsp[c] += (sp(y, occ) - c_sp) / len(folds)
    return dr2, dsp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    ap.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42")
    ap.add_argument("--splits-path", default="outputs/splits.json")
    ap.add_argument("--top-k-dir", type=Path, default=ROOT / "data/canonical")
    ap.add_argument("--top-k", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--predict-chunk-size", type=int, default=1)
    # configs/default.yaml ships PLACEHOLDER paths ("path/to/your/..."), and the canonical config
    # does not override them; the deployed producer takes these two as CLI overrides. Without them
    # the first fold dies in pandas on a path that was never meant to be read.
    ap.add_argument("--metadata-path", type=Path, default=ROOT / "data/metadata_ROSMAP",
                    help="directory containing metadata.csv; overrides cfg.data.metadata_path")
    ap.add_argument("--precomputed-dir", type=Path, default=ROOT / "data/precomputed",
                    help="per-donor .pt cache; overrides cfg.data.precomputed_dir")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    present = [int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1]

    # THE CACHE CARRIES WHAT PRODUCED IT, and a mismatch is refused rather than reused.
    #
    # Written after the identical defect was found and fixed in loco_rank_stability.py the same day:
    # a bare `if PRED.exists(): reuse` silently serves a cache built under different settings. Here a
    # 1-fold smoke run would have handed its cache to the 5-fold run, which reproduces nothing and
    # looks like a successful reuse.
    stamp = {"pred_root": str(a.pred_root), "folds": int(a.folds), "seed": int(a.seed),
             "top_k": int(a.top_k)}
    folds = None
    if PRED.exists():
        z = np.load(PRED, allow_pickle=True)
        got = {k: (z[f"_{k}"].item() if f"_{k}" in z.files else None) for k in stamp}
        if got != stamp:
            raise SystemExit(
                f"{PRED} was built with {got} but this run asks for {stamp}. Refusing to reuse it. "
                f"Delete it to recollect.")
        folds = {int(k): z[k].item() for k in z.files if not k.startswith("_")}
        print(f"reusing stored per-donor composites from {PRED} ({stamp})", flush=True)
    if folds is None:
        print("collecting whole-model per-donor composites (base re-run x 31 CTs x folds)", flush=True)
        folds = collect(a, device)
        payload = {str(k): np.array(v, dtype=object) for k, v in folds.items()}
        payload.update({f"_{k}": np.array(v, dtype=object) for k, v in stamp.items()})
        np.savez_compressed(PRED, **payload)

    dr2, dsp = per_ct(folds)

    # PRECONDITION against the deployed record, on the arm this script reports.
    rec = {int(e["cell_type_index"]): e for e in json.loads(REC.read_text())["per_cell_type"]}
    common = [c for c in rec if c < len(dr2)]
    rho = float(stats.spearmanr([rec[c]["true_composite_delta_r2"] for c in common],
                                [dr2[c] for c in common]).statistic)
    mad = float(np.max([abs(rec[c]["true_composite_delta_r2"] - dr2[c]) for c in common]))
    print(f"\nprecondition: recomputed vs recorded true_composite delta-R2, "
          f"Spearman {rho:+.5f}, max|diff| {mad:.3e} over {len(common)} cell types")
    if rho < 0.95:
        raise SystemExit("recomputed whole-model deltas do not reproduce the record; stop.")

    print(f"\n{'cell type':<36}{'dR2':>11}{'dSpearman':>12}{'ratio':>9}")
    for c in sorted(present, key=lambda c: dr2[c]):
        r = dr2[c] / dsp[c] if dsp[c] else float("nan")
        print(f"{names[c][:35]:<36}{dr2[c]:>+11.5f}{dsp[c]:>+12.5f}{r:>9.1f}")

    # Stability on delta-SPEARMAN, the metric section 1.11 established is not calibration-dominated.
    rng = np.random.default_rng(0)
    full_sp = np.array([dsp[c] for c in present])
    full_order = [names[c] for c in sorted(present, key=lambda c: dsp[c])]
    boots, tops, leads = [], [], []
    for _ in range(a.n_boot):
        rows = {f: rng.choice(len(folds[f]["y"]), len(folds[f]["y"]), replace=True) for f in folds}
        _, b_sp = per_ct(folds, rows)
        v = np.array([b_sp[c] for c in present])
        boots.append(float(stats.spearmanr(full_sp, v).statistic))
        o = [names[c] for c in sorted(present, key=lambda c: b_sp[c])]
        tops.append(set(o[:3]))
        leads.append(o[0])
    boots = np.array(boots)
    null = []
    for _ in range(a.n_boot):
        null.append(float(stats.spearmanr(full_sp, rng.permutation(full_sp)).statistic))
    null = np.array(null)
    p_top3 = {n: float(np.mean([n in t for t in tops])) for n in [names[c] for c in present]}
    p_lead = {n: float(np.mean([l == n for l in leads])) for n in [names[c] for c in present]}

    print(f"\nWHOLE-MODEL ordering stability on delta-Spearman, {a.n_boot} donor bootstraps:")
    print(f"  observed  median {np.median(boots):+.4f}  IQR [{np.percentile(boots,25):+.4f}, "
          f"{np.percentile(boots,75):+.4f}]")
    print(f"  label-permuted null  median {np.median(null):+.4f}")
    print(f"  add-one p  {(1 + (null >= np.median(boots)).sum()) / (len(null) + 1):.5f}")
    print(f"  top-3 of the full data: {full_order[:3]}")
    print(f"  P(strict lead): " + ", ".join(f"{k} {v:.3f}" for k, v in
                                            sorted(p_lead.items(), key=lambda kv: -kv[1])[:3]))
    print(f"  P(top-3):       " + ", ".join(f"{k} {v:.3f}" for k, v in
                                            sorted(p_top3.items(), key=lambda kv: -kv[1])[:5]))

    OUT.write_text(json.dumps({
        "arm": "true_composite (whole model: TabPFN base re-run + encoder occluded)",
        "metric": "delta_spearman (delta_r2 is CALIBRATION-dominated on this arm; see control doc 1.11)",
        "n_boot": a.n_boot, "n_present": len(present),
        "precondition_spearman_vs_record": rho, "precondition_max_abs_diff": mad,
        "per_cell_type": {names[c]: {"delta_r2": float(dr2[c]), "delta_spearman": float(dsp[c])}
                          for c in present},
        "full_ordering_by_delta_spearman": full_order,
        "bootstrap_spearman": {"median": float(np.median(boots)),
                               "q25": float(np.percentile(boots, 25)),
                               "q75": float(np.percentile(boots, 75))},
        "label_permuted_null_median": float(np.median(null)),
        "add_one_p": float((1 + (null >= np.median(boots)).sum()) / (len(null) + 1)),
        "p_strict_lead": p_lead, "p_top3": p_top3,
        "bounds": ("Donors are resampled with the fold models held FIXED, so this measures "
                   "scoring-set noise and is BLIND to training variance. On the residual arm that "
                   "distinction was large: +0.5735 within one model against +0.3415 across five "
                   "independently trained ones (EXP-269). Treat this as an UPPER BOUND; the "
                   "cross-seed version is the stronger design. Restricted to the 16 present cell "
                   "types because 15 of 31 have a median of zero cells."),
    }, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
