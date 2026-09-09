"""Which LOCO arm is the abundance ranking? The abundance control, applied to the arms themselves.

WHY THIS DECIDES THE ARM QUESTION. Control doc 1.11 established that the residual and whole-model LOCO
arms give opposed orderings and that neither is reproduced by its structural floor, and left the choice
between them undecided. That framing was incomplete: the project has a second control it applies to
every interpretability arm, and it had never been applied to these two.

**THE MECHANISM THIS TESTS, stated before running it.** The tabular base does not see 148,335 features.
It sees a top-2,000 selection, and those 2,000 are not spread evenly over the 31 cell types. Zeroing a
cell type that owns 131 of the selected columns removes far more of the base's actual input than zeroing
one that owns 33. So base-side LOCO has a structural reason to rank cell types by HOW MANY SELECTED
FEATURES THEY OWN, which is a property of the selection rather than of the biology. The selection is
already known to be abundance-biased (AUC 0.6421 against cell-type share, control doc 1.8).

The encoder has no such seam: it consumes the full pseudobulk, so no cell type owns more of its input
than any other. For the residual arm the feature-count column is therefore a second reading of
abundance rather than a mechanism, and median cells per donor is the operative control.

**THE CONTROL.** Correlate each arm's per-cell-type importance against (a) the number of top-2,000
features that cell type owns, averaged over the 5 folds, and (b) median cells per donor. An arm that
tracks either is reporting abundance.

**A SECOND ARM CAN BE SCORED, ON ITS OWN DONORS.** `--loco` points the control at any
`loco_per_celltype.json` and `--donors` at the splits that arm was trained on, so its abundance vector
is computed over the donors it actually scored rather than over a parent cohort. The decline-resilience
arm scores the 468 subjects with three or more dated visits; judging its roster by the 516-donor
medians would be the full-cohort-denominator error. The recomputation is checked against the stored
coverage medians on the full cohort before it is trusted anywhere else.

NO GPU. On the default arm this is the deployed LOCO record plus the deployed top-k index files; the
per-donor cell counts are read once from the precomputed cache, about 25 seconds.

RUN: .venv/bin/python -u scripts/audit/loco_arm_feature_selection_control.py
     .venv/bin/python -u scripts/audit/loco_arm_feature_selection_control.py \
       --loco outputs/canonical/cogn_residual/panel_slope_cogn_global/interpretability/loco/loco_per_celltype.json \
       --donors outputs/splits_slope468.json --label decline_resilience \
       --out outputs/canonical/interpretability/loco_abundance_control_decline.json
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from scripts.resdec_mhe.tabpfn._helpers import top_k_filename  # noqa: E402

CT_COV = ROOT / "outputs/canonical/interpretability/ct_coverage_full_cohort.json"
COV_STRAT = ROOT / "outputs/canonical/interpretability/coverage_stratified_loco.json"
WM = ROOT / "outputs/canonical/interpretability/whole_model/loco/loco_per_celltype.json"
SEAAD = ROOT / "outputs/replication/seaad/whole_model/loco"
OUT = ROOT / "outputs/canonical/interpretability/loco_arm_feature_selection_control.json"
REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
TOP_K, N_FOLDS, FEATURE_SET = 2000, 5, "A"
N_BOOT = 2000


def abundance_from_precomputed(cts: list[str], donors: set[str] | None) -> tuple[dict[str, dict], int]:
    """Per-cell-type abundance over a named donor set, in the deployed instrument.

    The median is cast to int because `ct_coverage_full_cohort.json` stores it that way and the
    published control read it from there; `total_cells` and `n_subj_with_cells` are cast-free and
    are what the precondition checks.
    """
    files = sorted(Path(ROOT / "data/precomputed").glob("*.pt"))
    if donors is not None:
        files = [p for p in files if p.stem in donors]
        missing = donors - {p.stem for p in files}
        if missing:
            raise RuntimeError(f"{len(missing)} requested donors have no precomputed file, "
                               f"e.g. {sorted(missing)[:3]}")
    counts = np.stack([torch.load(p, map_location="cpu", weights_only=False)["cell_counts"]
                       .numpy().astype(np.int64) for p in files])
    return ({c: {"median_cells": int(np.median(counts[:, i])),
                 "total_cells": int(counts[:, i].sum()),
                 "n_subj_with_cells": int((counts[:, i] > 0).sum())}
             for i, c in enumerate(cts)}, len(files))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--loco", type=Path, default=WM,
                    help="the loco_per_celltype.json to score; default is the deployed record")
    ap.add_argument("--donors", type=Path, default=None,
                    help="splits json whose train_val_pool names the donors this arm scored; "
                         "default None uses the full precomputed cohort")
    ap.add_argument("--label", default="deployed_level",
                    help="name of the arm, carried into the artifact")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.loco, args.out = args.loco.resolve(), args.out.resolve()
    if args.donors is not None:
        args.donors = args.donors.resolve()

    one = torch.load(sorted(glob.glob(str(ROOT / "data/precomputed/*.pt")))[0],
                     map_location="cpu", weights_only=False)
    cts = [str(c) for c in one["cell_type_order"]]
    n_genes = int(one["pseudobulk"].shape[1])

    # Feature set A is the flattened [n_cell_types x n_genes] pseudobulk, so a selected column's
    # cell type is its index // n_genes. Averaged over folds because the selection is per fold.
    counts = np.zeros(len(cts))
    for fold in range(N_FOLDS):
        idx = load_validated_top_k(top_k_filename(ROOT / "data/canonical", TOP_K, fold, FEATURE_SET),
                                   len(cts) * n_genes, FEATURE_SET)
        ct_of = np.asarray(idx) // n_genes
        for c in range(len(cts)):
            counts[c] += (ct_of == c).sum() / N_FOLDS

    # PRECONDITION. The published control read its abundance vector from coverage_stratified_loco.json,
    # which carries the medians merged from ct_coverage_full_cohort.json. This recomputes them, so it
    # is only trustworthy on a sub-cohort once it reproduces BOTH files on the full one: the coverage
    # file because that is what the published rhos were computed against, and the ct file because it
    # is the one carrying total_cells and n_subj_with_cells, which are cast-free where the median is
    # stored as an int.
    stored = json.loads(CT_COV.read_text())["per_ct"]
    published = {e["cell_type"]: e["median_cells"]
                 for e in json.loads(COV_STRAT.read_text())["per_cell_type"]
                 if e.get("median_cells") is not None}
    full_ab, n_full = abundance_from_precomputed(cts, None)
    disagree = {c: (stored[c], full_ab[c]) for c in stored
                if any(stored[c][k] != full_ab[c][k]
                       for k in ("median_cells", "total_cells", "n_subj_with_cells"))}
    if disagree:
        raise RuntimeError(f"recomputed abundance differs from {CT_COV.name} on {len(disagree)} of "
                           f"{len(stored)} cell types, e.g. {list(disagree.items())[:2]}; the "
                           f"recomputation is not the same instrument and cannot be trusted on a "
                           f"sub-cohort")
    drift = {c: (published[c], full_ab[c]["median_cells"]) for c in published
             if published[c] != full_ab[c]["median_cells"]}
    if drift:
        raise RuntimeError(f"the recomputed medians differ from {COV_STRAT.name}, which is what the "
                           f"published rhos were computed against, on {len(drift)} cell types: "
                           f"{list(drift.items())[:3]}")

    donors = None
    if args.donors is not None:
        donors = set(json.loads(args.donors.read_text())["train_val_pool"])
    ab, n_donors = abundance_from_precomputed(cts, donors)
    med = {c: float(v["median_cells"]) for c, v in ab.items()}

    arm_rows = {e["cell_type"]: e for e in json.loads(args.loco.read_text())["per_cell_type"]}
    present = [c for c in cts if med[c] >= 1 and c in arm_rows]
    keys = present
    f = np.array([counts[cts.index(c)] for c in keys])
    mc = np.array([med[c] for c in keys])

    print(f"arm {args.label!r}: {args.loco.relative_to(ROOT)}")
    print(f"abundance over {n_donors} donors"
          f"{'' if donors is None else f' (restricted by {args.donors.name})'}; "
          f"{len(keys)} present of {len(cts)}; full-cohort precondition reproduced on {n_full} donors\n")
    print(f"{'cell type':<36}{'top2000':>9}{'share':>8}{'median cells':>14}")
    for c in sorted(keys, key=lambda k: -counts[cts.index(k)]):
        i = cts.index(c)
        print(f"{c[:35]:<36}{counts[i]:>9.0f}{counts[i]/TOP_K*100:>7.1f}%{med[c]:>14.0f}")

    wm = arm_rows
    # A record may carry the residual arm alone: the base-side targets are not defined for
    # an arm whose deployed base is not what the producer recomputes, and that record omits
    # their fields rather than filling them with a different estimator's numbers.
    _fields = {
        "whole_model_true_composite_dR2": "true_composite_delta_r2",
        "whole_model_true_composite_dSpearman": "true_composite_delta_spearman",
        "base_only_dR2": "base_delta_r2",
        "residual_encoder_dR2": "delta_r2_vs_canonical",
    }
    present_fields = {k: f for k, f in _fields.items() if f in wm[keys[0]]}
    if "residual_encoder_dR2" not in present_fields:
        raise KeyError(f"{args.loco} carries none of the residual arm's delta field")
    arms = {k: [-wm[c][f] for c in keys] for k, f in present_fields.items()}
    # A bare rho at n=16 cannot be read as present or absent without knowing what it could resolve,
    # so every correlation carries a bootstrap interval over cell types.
    def rho_ci(x: np.ndarray, y: list[float], tag: str) -> dict:
        r = stats.spearmanr(x, y)
        # sha256, not hash(): PYTHONHASHSEED randomises str hashing per process, so hash() would
        # give a different interval on every run of the same input.
        rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "big"))
        d = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(x), len(x))
            if len(set(i.tolist())) > 2:
                v = stats.spearmanr(x[i], np.asarray(y)[i]).statistic
                if np.isfinite(v):
                    d.append(v)
        lo, hi = np.percentile(d, [2.5, 97.5])
        return {"rho": float(r.statistic), "p": float(r.pvalue),
                "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_boot_usable": len(d)}

    print(f"\n{'arm (importance = -delta)':<40}{'vs feature count':>26}{'vs median cells':>26}")
    rows = {}
    for k, v in arms.items():
        a, b = rho_ci(f, v, f"{args.label}|{k}|feat"), rho_ci(mc, v, f"{args.label}|{k}|cells")
        rows[k] = {"vs_top_k_feature_count": a, "vs_median_cells": b}
        print(f"{k:<40}{a['rho']:>+8.4f} [{a['ci95'][0]:+.2f},{a['ci95'][1]:+.2f}]"
              f"{b['rho']:>+11.4f} [{b['ci95'][0]:+.2f},{b['ci95'][1]:+.2f}]")
    fm = stats.spearmanr(f, mc)
    print(f"\nfeature count vs median cells: rho {fm.statistic:+.4f} (p {fm.pvalue:.3g}) "
          f"-- the selection is itself abundance-linked, which is why one control implies the other")

    # Does the whole-model ordering "transport" to SEA-AD, or does the SELECTION transport? Only
    # meaningful for the deployed record, which is the arm SEA-AD was scored for.
    tr = {}
    if args.loco == WM:
        for r in REGIONS:
            p = SEAAD / r / "loco_per_celltype.json"
            if not p.exists():
                continue
            se = {e["cell_type"]: e for e in json.loads(p.read_text())["per_cell_type"]}
            kk = [c for c in keys if c in se]
            tr[r] = {
                "n_units": len(kk),
                "rho_dR2": float(stats.spearmanr([wm[c]["true_composite_delta_r2"] for c in kk],
                                                 [se[c]["true_composite_delta_r2"] for c in kk]).statistic),
                "rho_dSpearman": float(stats.spearmanr(
                    [wm[c]["true_composite_delta_spearman"] for c in kk],
                    [se[c]["true_composite_delta_spearman"] for c in kk]).statistic),
                "top1_by_dSpearman": min(kk, key=lambda c: se[c]["true_composite_delta_spearman"]),
            }
    if tr:
        t1 = [v["top1_by_dSpearman"] for v in tr.values()]
        print(f"\nwhole-model ordering ROSMAP -> SEA-AD, {len(tr)} regions: "
              f"mean rho_dR2 {np.mean([v['rho_dR2'] for v in tr.values()]):+.4f}, "
              f"top-1 is {t1[0]!r} in {t1.count(t1[0])} of {len(t1)}")
        print("  READ THIS AS THE SELECTION TRANSPORTING, NOT THE BIOLOGY: SEA-AD is scored through the "
              "SAME ROSMAP-fitted top-k selection, so a base-side ordering driven by feature counts is "
              "identical across cohorts by construction.")

    # THE VERDICT IS DERIVED, NOT ASSERTED. It used to be a template that stated the deployed arm's
    # conclusion whatever the numbers were, which on a second arm printed a claim its own table
    # contradicted. Each clause now reads its own measurement.
    def describe(arm: str) -> str:
        r = rows[arm]
        fr, mr = r["vs_top_k_feature_count"], r["vs_median_cells"]
        tracks = [n for n, e in (("feature count", fr), ("median cells", mr))
                  if e["ci95"][0] > 0]
        opposes = [n for n, e in (("feature count", fr), ("median cells", mr))
                   if e["ci95"][1] < 0]
        if tracks:
            w = f"TRACKS {' and '.join(tracks)}"
        elif opposes:
            w = f"runs OPPOSITE to {' and '.join(opposes)}"
        else:
            w = "is not resolved against either, both intervals spanning zero"
        return (f"{arm} {w}: rho {fr['rho']:+.4f} [{fr['ci95'][0]:+.4f}, {fr['ci95'][1]:+.4f}] "
                f"against the number of top-2000 features a cell type owns, "
                f"{mr['rho']:+.4f} [{mr['ci95'][0]:+.4f}, {mr['ci95'][1]:+.4f}] against median cells")

    verdict = (
        f"Arm {args.label!r} over {len(keys)} present cell types on {n_donors} donors. "
        + ". ".join(describe(a) for a in
                    ("whole_model_true_composite_dR2", "base_only_dR2", "residual_encoder_dR2")
                    if a in rows)
        + ". The encoder consumes the full pseudobulk and has no per-cell-type feature-count seam, so "
          "for the residual arm the feature-count column is a second reading of abundance rather than "
          "a mechanism; the base sees a top-2000 selection that is unevenly distributed over cell "
          "types and itself abundance-biased, which is a mechanism.")
    print(f"\nVERDICT: {verdict}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "arm_label": args.label,
        "loco_record": str(args.loco.relative_to(ROOT)),
        "abundance_cohort": {
            "n_donors": n_donors,
            "splits": None if args.donors is None else str(args.donors.relative_to(ROOT)),
            "precondition": f"recomputed median, total and nonzero-donor counts reproduce "
                            f"{CT_COV.name} exactly on all {len(stored)} cell types "
                            f"over {n_full} donors",
        },
        "top_k": TOP_K, "n_folds": N_FOLDS, "feature_set": FEATURE_SET,
        "n_present": len(keys),
        "arms_scored": sorted(arms),
        "feature_counts_per_cell_type": {c: float(counts[cts.index(c)]) for c in keys},
        "median_cells": {c: med[c] for c in keys},
        "arms": rows,
        "feature_count_vs_median_cells": {"rho": float(fm.statistic), "p": float(fm.pvalue)},
        "seaad_transport_of_whole_model_ordering": tr,
        "verdict": verdict,
        "bounds": ("A correlation with feature count does not prove the base arm is meaningless; it "
                   "shows the arm has a structural driver that is not biology and that the project's "
                   "own abundance control rejects elsewhere. 16 present cell types is a small n for a "
                   "Spearman, and feature count and median cells are themselves correlated at "
                   f"{fm.statistic:+.4f}, so these are not two independent controls but two views of "
                   "one. The residual arm carries its own separate limitation: it is the component "
                   "that contributes about zero to the model's R2."),
    }, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
