"""Expression zeroing on the count-matched retrained encoders, scored as Fig. 2A and Table S2.

THE PROCEDURE IS THE TABLE S2 ONE, imported rather than rewritten. Per trained model (one seed,
five frozen folds) the scored-fold checkpoint is `pick_max_r2_ckpt`; each fold's validation
donors are predicted as the composite `y_tabpfn_outer + encoder` with nothing removed and then
with one population's `pseudobulk` and `region_pseudobulk` rows set to zero
(`loco_rank_stability.predict`), and the cost is canonical R2 minus occluded R2 averaged over the
five folds (`loco_rank_stability.deltas`). The only change from `loco_rank_stability.collect` is
the input tree: a model trained on a count-matched tree is scored on that tree, because that is
the input it was fitted to. The five-model mean, the per-model rank among the 16 populations with
a median of at least one nucleus (`coverage_stratified_loco.json`), the count of models placing a
population in the leading three, and the detectable drop (1.682 times the across-fold SD of that
model's per-fold costs, `loco_present_roster_power.py`) follow Table S2.

PRECONDITION. `--summarize` first recomputes the canonical five-model table from the stored
canonical per-donor caches with the same code and requires it to reproduce
`loco_reporting_table.json` (the 0.01512 SST-enriched mean among them) before any count-matched
number is reported.

Modes:
  --arm TAG --seed S    collect one retrained model's per-donor predictions (GPU, minutes)
  --summarize           aggregate every collected model against the canonical five
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/canonical/meta_review_20261008/countmatched"
TREES = ROOT / "data/countmatched_20261008"
INTERP = ROOT / "outputs/canonical/interpretability"
COV = INTERP / "coverage_stratified_loco.json"
REPORTING = INTERP / "loco_reporting_table.json"
SEEDS = (42, 21, 67, 426, 2000)
DZ_AT_5_FOLDS = 1.682          # loco_present_roster_power.py
SST = "Splatter"
ARMS = {"MGE_interneuron": "MGE interneuron", "Astrocyte": "Astrocyte"}


def _lrs():
    spec = importlib.util.spec_from_file_location(
        "loco_rank_stability", ROOT / "scripts/audit/loco_rank_stability.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def canonical_cache(seed: int) -> Path:
    return (INTERP / "loco_rank_stability_predictions.npz" if seed == 42
            else INTERP / f"loco_rank_stability_predictions__p5_canonical_seed{seed}.npz")


def load_folds(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {int(k): z[k].item() for k in z.files if k not in ("pred_root", "tree")}


def collect(lrs, pred_root: Path, tree: Path, device, folds: int = 5) -> dict:
    """`loco_rank_stability.collect` with the input tree as a parameter."""
    import torch
    from omegaconf import OmegaConf
    from src.utils.provenance import pick_max_r2_ckpt
    from _fold_loader import load_fold_model_and_val_batches
    out = {}
    for fold in range(folds):
        cfg = OmegaConf.merge(OmegaConf.load("configs/default.yaml"),
                              OmegaConf.load("configs/resdec_mhe/canonical.yaml"))
        OmegaConf.set_struct(cfg, False)
        cfg.model.head.type = "deterministic"
        cfg.data.fold = int(fold)
        cfg.data.metadata_path = str(ROOT / "data/metadata_ROSMAP")
        cfg.data.precomputed_dir = str(tree)
        ck = pick_max_r2_ckpt(pred_root / f"fold{fold}" / "checkpoints")
        model, dm, batches = load_fold_model_and_val_batches(
            cfg, ck, "outputs/splits.json", fold, device, to_float=True, collect_val_batches=True)
        model.eval()
        sids = [str(s) for b in batches for s in b["subject_ids"]]
        bz = np.load(ROOT / f"data/canonical/tabpfn_outer_fold{fold}.npz", allow_pickle=True)
        bmap = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_tabpfn"])}
        tmap = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_true"])}
        base = np.array([bmap[s] for s in sids])
        y = np.array([tmap[s] for s in sids])
        canon = base + lrs.predict(model, batches, device)
        occ = np.stack([base + lrs.predict(model, batches, device, drop=(c,)) for c in range(31)])
        out[fold] = {"sids": sids, "y": y, "canon": canon, "occ": occ, "ckpt": ck.name}
        print(f"  fold {fold}: {len(sids)} donors, {ck.name}, composite R2 "
              f"{lrs.r2(y, canon):+.4f}", flush=True)
        del model, dm, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def per_fold(lrs, folds: dict) -> np.ndarray:
    """[n_folds, 31] canonical-minus-occluded R2 per fold."""
    return np.array([[lrs.r2(d["y"], d["canon"]) - lrs.r2(d["y"], d["occ"][c]) for c in range(31)]
                     for _, d in sorted(folds.items())])


def model_record(lrs, folds: dict, present: list[int], names: dict) -> dict:
    pf = per_fold(lrs, folds)
    full = lrs.deltas(folds)
    assert np.allclose(full, pf.mean(0), atol=1e-12)
    P = np.array(present)
    order = P[np.argsort(-full[P])]
    rank = {int(c): int(np.where(order == c)[0][0]) + 1 for c in P}
    r2f = [lrs.r2(d["y"], d["canon"]) for _, d in sorted(folds.items())]
    return {"cost": {names[c]: float(full[c]) for c in P},
            "rank": {names[c]: rank[c] for c in P},
            "detectable_drop": {names[c]: float(DZ_AT_5_FOLDS * np.std(pf[:, c], ddof=1)) for c in P},
            "per_fold_cost": {names[c]: pf[:, c].tolist() for c in P},
            "composite_r2_per_fold": r2f, "composite_r2_fold_mean": float(np.mean(r2f))}


def table(models: dict, names_present: list[str]) -> dict:
    """The Table S2 aggregation over models: mean cost, min, max, top-3 and rank-1 counts."""
    seeds = sorted(models)
    mean = {n: float(np.mean([models[s]["cost"][n] for s in seeds])) for n in names_present}
    order = sorted(names_present, key=lambda n: -mean[n])
    return {"seeds": seeds,
            "per_population": {n: {
                "cost_mean": mean[n], "rank_of_mean": order.index(n) + 1,
                "cost_min": float(min(models[s]["cost"][n] for s in seeds)),
                "cost_max": float(max(models[s]["cost"][n] for s in seeds)),
                "ranks": [models[s]["rank"][n] for s in seeds],
                "n_seeds_top3": int(sum(models[s]["rank"][n] <= 3 for s in seeds)),
                "n_seeds_rank1": int(sum(models[s]["rank"][n] == 1 for s in seeds)),
                "detectable_drop_per_seed": [models[s]["detectable_drop"][n] for s in seeds],
                "detectable_drop_seed42": models[42]["detectable_drop"][n] if 42 in models else None,
                "detectable_drop_mean": float(np.mean([models[s]["detectable_drop"][n]
                                                       for s in seeds])),
            } for n in names_present},
            "order_of_mean": order,
            "composite_r2_fold_mean_per_seed": [models[s]["composite_r2_fold_mean"] for s in seeds],
            "composite_r2_fold_mean_mean": float(np.mean([models[s]["composite_r2_fold_mean"]
                                                          for s in seeds]))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    lrs = _lrs()
    cov = json.loads(COV.read_text())["per_cell_type"]
    names = {int(e["cell_type_index"]): e["cell_type"] for e in cov}
    present = [int(e["cell_type_index"]) for e in cov if e["median_cells"] >= 1]
    zdir = OUT / "zeroing"
    zdir.mkdir(parents=True, exist_ok=True)

    if not a.summarize:
        import torch
        if a.arm is None or a.seed is None:
            raise SystemExit("--arm and --seed are required unless --summarize")
        pred_root = OUT / a.arm / f"seed{a.seed}"
        tree = TREES / a.arm
        cache = zdir / f"{a.arm}_seed{a.seed}.npz"
        if cache.exists():
            raise SystemExit(f"{cache} exists; delete it to recollect")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"collecting {pred_root} on tree {tree} ({device})", flush=True)
        folds = collect(lrs, pred_root, tree, device)
        payload = {str(k): np.array(v, dtype=object) for k, v in folds.items()}
        payload["pred_root"] = np.array(str(pred_root), dtype=object)
        payload["tree"] = np.array(str(tree), dtype=object)
        np.savez_compressed(cache, **payload)
        print(f"wrote {cache}")
        return 0

    names_present = [names[c] for c in present]
    # ---- precondition: the canonical five reproduce Table S2 ------------------------------
    canon_models = {s: model_record(lrs, load_folds(canonical_cache(s)), present, names)
                    for s in SEEDS}
    canon = table(canon_models, names_present)
    rep = {r["cell_type"]: r for r in json.loads(REPORTING.read_text())["per_cell_type"]}
    worst = max(abs(canon["per_population"][n]["cost_mean"] - rep[n]["loco_mean_5seeds"])
                for n in rep)
    top3_ok = all(canon["per_population"][n]["n_seeds_top3"] == rep[n]["n_seeds_top3"]
                  for n in rep)
    print(f"precondition: canonical recompute vs loco_reporting_table max |d mean| {worst:.2e}, "
          f"top-3 counts agree {top3_ok}; SST-enriched mean "
          f"{canon['per_population'][SST]['cost_mean']:.5f}", flush=True)
    if worst > 1e-5 or not top3_ok:
        raise SystemExit("the canonical recompute does not reproduce Table S2; refusing to report")

    result = {"canonical": canon, "arms": {}, "precondition": {
        "max_abs_diff_vs_loco_reporting_table": worst, "top3_counts_agree": top3_ok}}
    for tag, pop in ARMS.items():
        models = {}
        for s in SEEDS:
            f = zdir / f"{tag}_seed{s}.npz"
            if f.exists():
                models[s] = model_record(lrs, load_folds(f), present, names)
        if not models:
            continue
        t = table(models, names_present)
        r2_pairs = [{"seed": s, "countmatched": models[s]["composite_r2_fold_mean"],
                     "canonical": canon_models[s]["composite_r2_fold_mean"]} for s in models]
        result["arms"][tag] = {"population": pop, "table": t, "composite_r2_vs_canonical": r2_pairs,
                               "per_model": {str(s): m for s, m in models.items()}}
        tp, ts = t["per_population"][pop], t["per_population"][SST]
        cp, cs = canon["per_population"][pop], canon["per_population"][SST]
        print(f"\n{tag}: {len(models)} models (seeds {sorted(models)})")
        print(f"  thinned {pop}: mean cost {tp['cost_mean']:+.5f} (canonical {cp['cost_mean']:+.5f}), "
              f"rank {tp['rank_of_mean']}/16 (canonical {cp['rank_of_mean']}), per-seed ranks "
              f"{tp['ranks']}, top-3 in {tp['n_seeds_top3']}, detectable drop seed42 "
              f"{tp['detectable_drop_seed42']}, mean {tp['detectable_drop_mean']:.5f}")
        print(f"  SST-enriched: mean cost {ts['cost_mean']:+.5f} (canonical {cs['cost_mean']:+.5f}), "
              f"rank {ts['rank_of_mean']}/16, per-seed ranks {ts['ranks']}, top-3 in "
              f"{ts['n_seeds_top3']}, detectable drop mean {ts['detectable_drop_mean']:.5f}")
        print(f"  composite R2 fold-mean per seed: "
              + ", ".join(f"{p['seed']}: {p['countmatched']:.4f} vs {p['canonical']:.4f}"
                          for p in r2_pairs))
    (OUT / "zeroing_summary.json").write_text(json.dumps(result, indent=1))
    print(f"\nwrote {OUT / 'zeroing_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
