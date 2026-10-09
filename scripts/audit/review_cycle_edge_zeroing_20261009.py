"""Communication-edge zeroing on the five canonical checkpoints, scored as the population zeroing.

Claim served: Introduction [20] promises expression-derived communication as an input. The only
recorded measurement (EXP-015, "|dR2| < 0.0006") read per-edge-type ATTENTION MEANS on older
checkpoints, which is not an accuracy cost. This measures the accuracy cost directly.

THE PROCEDURE IS THE POPULATION ZEROING'S (Results [43], Methods [118]-[121], Fig. 3D, Table S2),
imported from `loco_rank_stability.py` and `meta_review_countmatched_zeroing.py` rather than
rewritten: per trained model (seeds 42, 21, 67, 426, 2000; `outputs/canonical/p5_canonical_seed*`)
and fold, the scored-fold checkpoint is `pick_max_r2_ckpt`; validation donors are predicted as the
composite `y_tabpfn_outer + encoder` (cached TabPFN base fixed, `data/canonical`), once with nothing
changed and once per intervention; the per-fold cost is canonical R2 minus intervened R2 against
raw cognition, the run cost is its five-fold mean, and the run's detectable drop is 1.682 times
the across-fold SD (ddof 1) of its per-fold costs (`loco_present_roster_power.py`).

THE INTERVENTION. One interaction family's edges are removed from every validation donor's
communication graph (its adjacency entries set to zero), retaining fitted weights; families follow
`src.data.constants.ALL_EDGE_TYPES` (0 Secreted Signaling, 1 ECM-Receptor, 2 Cell-Cell Contact,
3 Non-protein Signaling, 4 Novel/Uncharacterized). A sixth intervention removes every edge.
Expression, nuclei, presence mask, pathology and donor inputs keep their observed values. Removal
rather than a zero edge attribute: observed attributes span 0 to 1, so an attribute of 0 is an
in-distribution weak interaction, not an absent one. The graph layer's attention is a softmax over
a node's incoming edges, so removing one family renormalizes the others' weights on the same node;
a node left with no incoming edge emits zero, as for a donor whose graph lacks those edges.

PRECONDITION, per model, before any cost is trusted: the recomputed unchanged composite and the
recomputed SST-enriched (Splatter) expression zeroing must reproduce the stored per-donor caches
(`loco_rank_stability_predictions*.npz`) on the same donors, per-fold R2 within 5e-5. The tolerance
covers GPU scatter-add reassociation (order 1e-6 here) and sits below the smallest per-run
detectable drop of any present population (3.4e-4).

Modes:
  --seed S      collect one model (GPU, about two minutes)
  --summarize   aggregate the five models; refuses if any precondition failed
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
sys.path.insert(0, str(ROOT / "scripts/resdec_mhe/interpretability"))
OUT = ROOT / "outputs/canonical/review_cycle_20261009/gpu_queue/edges"
INTERP = ROOT / "outputs/canonical/interpretability"
COV = INTERP / "coverage_stratified_loco.json"
SEEDS = (42, 21, 67, 426, 2000)
DZ_AT_5_FOLDS = 1.682          # loco_present_roster_power.py
N_CELL_TYPES = 31
SST = "Splatter"
TOL_R2 = 5e-5
FAMILIES = ("Secreted Signaling", "ECM-Receptor", "Cell-Cell Contact", "Non-protein Signaling",
            "Novel/Uncharacterized")
INTERVENTIONS = tuple((name, (k,)) for k, name in enumerate(FAMILIES)) + (
    ("All edges", tuple(range(len(FAMILIES)))),)


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def drop_edge_families(batch: dict, families: tuple[int, ...]) -> dict:
    """A copy of a collated batch with every edge whose type is in `families` removed.

    Index, type and attribute arrays are filtered with one mask, so the survivors keep their
    pairing; node indices are batch-offset and stay valid without renumbering.
    """
    bb = dict(batch)
    if not families:
        return bb
    import torch
    et = batch["ccc_edge_type"]
    keep = torch.ones_like(et, dtype=torch.bool)
    for k in families:
        keep &= et != int(k)
    bb["ccc_edge_index"] = batch["ccc_edge_index"][:, keep].clone()
    bb["ccc_edge_type"] = et[keep].clone()
    bb["ccc_edge_attr"] = batch["ccc_edge_attr"][keep].clone()
    return bb


def family_coverage(batches: list[dict], n_nodes: int = N_CELL_TYPES) -> dict:
    """Per family: validation donors carrying at least one edge, and mean edges per donor."""
    n_donor = sum(len(b["subject_ids"]) for b in batches)
    has = np.zeros(len(FAMILIES))
    tot = np.zeros(len(FAMILIES))
    for b in batches:
        donor = (b["ccc_edge_index"][0] // n_nodes).cpu().numpy()
        et = b["ccc_edge_type"].cpu().numpy()
        for k in range(len(FAMILIES)):
            d = donor[et == k]
            tot[k] += d.size
            has[k] += np.unique(d).size
    return {FAMILIES[k]: {"donors_with_edges": int(has[k]), "mean_edges_per_donor": float(tot[k] / n_donor)}
            for k in range(len(FAMILIES))} | {"n_donors": n_donor}


def canonical_cache(seed: int) -> Path:
    return (INTERP / "loco_rank_stability_predictions.npz" if seed == 42
            else INTERP / f"loco_rank_stability_predictions__p5_canonical_seed{seed}.npz")


def load_folds(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    return {int(k): z[k].item() for k in z.files if k not in ("pred_root", "tree")}


def collect(lrs, seed: int, device, sst_index: int, folds: int = 5) -> dict:
    import torch
    from omegaconf import OmegaConf
    from src.utils.provenance import pick_max_r2_ckpt
    from _fold_loader import load_fold_model_and_val_batches
    pred_root = ROOT / f"outputs/canonical/p5_canonical_seed{seed}"
    stored = load_folds(canonical_cache(seed))
    out = {}
    for fold in range(folds):
        cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs/default.yaml"),
                              OmegaConf.load(ROOT / "configs/resdec_mhe/canonical.yaml"))
        OmegaConf.set_struct(cfg, False)
        cfg.model.head.type = "deterministic"
        cfg.data.fold = int(fold)
        cfg.data.metadata_path = str(ROOT / "data/metadata_ROSMAP")
        cfg.data.precomputed_dir = str(ROOT / "data/precomputed")
        ck = pick_max_r2_ckpt(pred_root / f"fold{fold}" / "checkpoints")
        model, dm, batches = load_fold_model_and_val_batches(
            cfg, ck, str(ROOT / "outputs/splits.json"), fold, device, to_float=True,
            collect_val_batches=True)
        model.eval()
        sids = [str(s) for b in batches for s in b["subject_ids"]]
        bz = np.load(ROOT / f"data/canonical/tabpfn_outer_fold{fold}.npz", allow_pickle=True)
        bmap = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_tabpfn"])}
        tmap = {str(s): float(v) for s, v in zip(bz["val_subject_ids"], bz["y_true"])}
        base = np.array([bmap[s] for s in sids])
        y = np.array([tmap[s] for s in sids])
        canon = base + lrs.predict(model, batches, device)
        sst = base + lrs.predict(model, batches, device, drop=(sst_index,))
        occ = np.stack([base + lrs.predict(model, [drop_edge_families(b, fam) for b in batches], device)
                        for _, fam in INTERVENTIONS])
        ref = stored[fold]
        same_donors = list(ref["sids"]) == sids
        d_canon = abs(lrs.r2(y, canon) - lrs.r2(ref["y"], ref["canon"]))
        d_sst = abs((lrs.r2(y, canon) - lrs.r2(y, sst))
                    - (lrs.r2(ref["y"], ref["canon"]) - lrs.r2(ref["y"], ref["occ"][sst_index])))
        out[fold] = {"sids": sids, "y": y, "canon": canon, "occ": occ, "sst": sst, "ckpt": ck.name,
                     "coverage": family_coverage(batches),
                     "precondition": {"same_donors": same_donors, "abs_d_canonical_r2": d_canon,
                                      "abs_d_sst_cost": d_sst,
                                      "max_abs_d_prediction": float(np.max(np.abs(canon - ref["canon"])))
                                      if same_donors else None,
                                      "pass": bool(same_donors and d_canon <= TOL_R2 and d_sst <= TOL_R2)}}
        print(f"  seed {seed} fold {fold}: {len(sids)} donors, {ck.name}, composite R2 "
              f"{lrs.r2(y, canon):+.4f}, precondition {out[fold]['precondition']}", flush=True)
        del model, dm, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


def model_record(lrs, folds: dict) -> dict:
    pf = np.array([[lrs.r2(d["y"], d["canon"]) - lrs.r2(d["y"], d["occ"][i])
                    for i in range(len(INTERVENTIONS))] for _, d in sorted(folds.items())])
    names = [n for n, _ in INTERVENTIONS]
    r2f = [lrs.r2(d["y"], d["canon"]) for _, d in sorted(folds.items())]
    return {"cost": {n: float(pf[:, i].mean()) for i, n in enumerate(names)},
            "detectable_drop": {n: float(DZ_AT_5_FOLDS * np.std(pf[:, i], ddof=1))
                                for i, n in enumerate(names)},
            "per_fold_cost": {n: pf[:, i].tolist() for i, n in enumerate(names)},
            "composite_r2_per_fold": r2f, "composite_r2_fold_mean": float(np.mean(r2f)),
            "precondition": {str(f): d["precondition"] for f, d in sorted(folds.items())},
            "coverage": {str(f): d["coverage"] for f, d in sorted(folds.items())}}


def table(models: dict) -> dict:
    seeds = sorted(models)
    names = [n for n, _ in INTERVENTIONS]
    rows = {}
    for n in names:
        costs = [models[s]["cost"][n] for s in seeds]
        dd = [models[s]["detectable_drop"][n] for s in seeds]
        rows[n] = {"cost_mean": float(np.mean(costs)), "cost_per_run": costs,
                   "cost_min": float(min(costs)), "cost_max": float(max(costs)),
                   "detectable_drop_per_run": dd, "detectable_drop_mean": float(np.mean(dd)),
                   "mean_cost_exceeds_mean_detectable_drop": bool(np.mean(costs) > np.mean(dd)),
                   "n_runs_cost_exceeds_own_detectable_drop": int(sum(c > d for c, d in zip(costs, dd)))}
    return {"seeds": seeds, "per_intervention": rows,
            "composite_r2_fold_mean_per_run": [models[s]["composite_r2_fold_mean"] for s in seeds]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    lrs = _load(ROOT / "scripts/audit/loco_rank_stability.py", "loco_rank_stability")
    cov = json.loads(COV.read_text())["per_cell_type"]
    sst_index = next(int(e["cell_type_index"]) for e in cov if e["cell_type"] == SST)
    zdir = OUT / "zeroing"
    zdir.mkdir(parents=True, exist_ok=True)

    if not a.summarize:
        import torch
        if a.seed is None:
            raise SystemExit("--seed is required unless --summarize")
        cache = zdir / f"edges_seed{a.seed}.npz"
        if cache.exists():
            raise SystemExit(f"{cache} exists; delete it to recollect")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        folds = collect(lrs, a.seed, device, sst_index)
        payload = {str(k): np.array(v, dtype=object) for k, v in folds.items()}
        payload["pred_root"] = np.array(f"outputs/canonical/p5_canonical_seed{a.seed}", dtype=object)
        np.savez_compressed(cache, **payload)
        print(f"wrote {cache}")
        bad = [f for f, d in folds.items() if not d["precondition"]["pass"]]
        return 3 if bad else 0

    models = {}
    for s in SEEDS:
        f = zdir / f"edges_seed{s}.npz"
        if f.exists():
            models[s] = model_record(lrs, load_folds(f))
    if sorted(models) != sorted(SEEDS):
        raise SystemExit(f"collected seeds {sorted(models)}; all five are required")
    failed = {s: [f for f, p in m["precondition"].items() if not p["pass"]] for s, m in models.items()}
    failed = {s: v for s, v in failed.items() if v}
    if failed:
        raise SystemExit(f"precondition failed (seed: folds) {failed}; refusing to report")
    t = table(models)
    result = {"claim": "Introduction [20]: communication edges as an encoder input; accuracy cost "
                       "of removing each interaction family at prediction time",
              "target": "raw global cognition; composite = cached TabPFN base + encoder",
              "population": "516 ROSMAP donors, five frozen folds; 103-104 scored donors per fold",
              "runs": "five technical runs (seeds 42, 21, 67, 426, 2000) on the same folds",
              "checkpoint": "scored-fold-selected (pick_max_r2_ckpt), as the population zeroing",
              "detectable_drop": "1.682 x across-fold SD (ddof 1) of a run's per-fold costs; the "
                                 "population rule compares the five-run mean cost with the mean "
                                 "of the five detectable drops",
              "table": t, "per_model": {str(s): m for s, m in models.items()}}
    (OUT / "edge_zeroing_summary.json").write_text(json.dumps(result, indent=1) + "\n")
    for n, r in t["per_intervention"].items():
        print(f"  {n:<24} mean cost {r['cost_mean']:+.5f} [{r['cost_min']:+.5f}, {r['cost_max']:+.5f}]"
              f"  mean detectable drop {r['detectable_drop_mean']:.5f}  runs above own drop "
              f"{r['n_runs_cost_exceeds_own_detectable_drop']}/5")
    print(f"wrote {OUT / 'edge_zeroing_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
