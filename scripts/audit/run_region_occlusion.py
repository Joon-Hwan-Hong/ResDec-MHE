"""Which brain regions does the prediction depend on? The paper's instrument, on the region axis.

WHY. The entire interpretability arm is "set one block to zero at inference and re-score". It has
been run on the cell-type axis thirty-one times and never once on the REGION axis, although the
deployed tensors carry `region_0_pseudobulk` through `region_5_pseudobulk` and a `region_mask`, and
the encoder pools them through a `RegionHandler`. Every number in the manuscript is a pooled
quantity.

WHAT READING THE MODEL FIRST ALREADY SHOWED. `RegionHandler.region_weights` is a learnable
6-vector. Across all five folds of the deployed seed it sits between 0.1653 and 0.1682 after
softmax, against a uniform 1/6 = 0.1667, a spread of 0.003. It never left its initialisation,
because only 64 of 516 donors carry more than one region: for the other 452 the weighted mean over
one available region is that region whatever the weight is, so the parameter sees gradient from 12
percent of the data. The regional machinery is constructed and effectively untrained. This run asks
what the pooled representation actually loses without a region, which is a different question from
what the weights say.

TWO INTERVENTIONS, BOTH REPORTED, because they answer different questions. `drop_from_mask=True`
clears the region's mask bit, so `RegionHandler` excludes it from the mean: the counterfactual is
"this region was never dissected", which is exactly how the 452 single-region donors are already
represented. `drop_from_mask=False` zeroes the block and leaves the mask, matching the cell-type
instrument's convention: "this region was sampled and carries nothing". The difference between them
is itself informative, so neither is chosen for the other.

WHO IS SCORED, and it is not the whole fold. A region's removal can only move a donor who HAS that
region and has at least one other left. Scoring on all 516 would divide a real effect by 452 donors
the intervention cannot touch, which is the fold-versus-fold-mean error in another costume. Each
region's delta is therefore computed on its own affected donors and its n is reported beside it.

INFERENCE ONLY. No retraining, no refitting anywhere; the TabPFN base is the deployed out-of-fold
cache, held fixed exactly as the cell-type runs hold it.

RUN: .venv/bin/python -u scripts/audit/run_region_occlusion.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.interpretability._fold_loader import (  # noqa: E402
    load_fold_model_and_val_batches,
)
from scripts.resdec_mhe.interpretability.run_loco_zero_out import (  # noqa: E402
    _load_tabpfn_outer_map,
    _prepare_val_batches_cached,
)
from src.analysis.whole_model.occlusion import (  # noqa: E402
    deployed_residual_forward_cached,
    occlude_region_in_batch,
    shuffle_region_across_donors,
)
from src.data.constants import REGION_ORDER  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.utils.provenance import git_sha, pick_max_r2_ckpt  # noqa: E402

CANON = ROOT / "outputs/canonical/p5_canonical_seed42"
TABPFN = ROOT / "data/canonical"
SPLITS = ROOT / "outputs/splits.json"
OUT = ROOT / "outputs/canonical/interpretability/region_occlusion.json"
N_FOLDS, DEVICE = 5, "cuda:0"
# 30 cells are tested (6 regions x 5 folds), so a Bonferroni alpha is 0.05/30 = 0.00167 and a
# 100-draw null cannot reach it: its smallest attainable p is 1/101. 1000 draws put the floor at
# 1/1001 = 0.000999, below that alpha, which turns each cell's p from a floor into a measurement.
N_PERM, SEED = 1000, 42
ALPHA = 0.05 / 30

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("region_occlusion")


def predict(model, prepared, tabpfn_map, region=None, drop_mask=True):
    """Composite prediction over the prepared batches, optionally with one region removed.

    Returns (subject_ids, composite, true_y, had_region, n_regions) so the caller can restrict
    the score to the donors the intervention could reach.
    """
    sids, comp, true, had, nreg = [], [], [], [], []
    with torch.no_grad():
        for batch_d, cell_emb, meta_full in prepared:
            rm = batch_d.get("region_mask")
            occ = (occlude_region_in_batch(batch_d, region, drop_from_mask=drop_mask)
                   if region is not None else batch_d)
            resid = deployed_residual_forward_cached(model, occ, cell_emb, meta_full)
            for i, sid in enumerate(batch_d["subject_ids"]):
                s = str(sid)
                if s not in tabpfn_map:
                    raise KeyError(f"{s} absent from the TabPFN out-of-fold base cache")
                sids.append(s)
                comp.append(float(resid[i]) + float(tabpfn_map[s]))
                true.append(float(batch_d["cognition"][i].item()))
                if torch.is_tensor(rm):
                    had.append(bool(rm[i, region])) if region is not None else had.append(True)
                    nreg.append(int(rm[i].sum()))
                else:
                    had.append(False); nreg.append(1)
    return (np.array(sids, dtype=object), np.array(comp), np.array(true),
            np.array(had, dtype=bool), np.array(nreg))


def affected_rows(batch_d: dict, region: int) -> torch.Tensor:
    """Row indices of the donors a removal of ``region`` can move: they carry it and keep another."""
    rm = batch_d.get("region_mask")
    if not torch.is_tensor(rm):
        return torch.zeros(0, dtype=torch.long)
    keep = rm[:, region].bool() & (rm.bool().sum(dim=1) >= 2)
    return torch.nonzero(keep, as_tuple=True)[0]


def predict_shuffled(model, prepared, tabpfn_map, region, rng):
    """Composite prediction with region ``region`` permuted among the donors who carry it.

    The null arm. Returns (subject_ids, composite) over the affected donors only, in the same
    order :func:`predict` reports them, so the two are differenced donor by donor.
    """
    sids, comp = [], []
    with torch.no_grad():
        for batch_d, cell_emb, meta_full in prepared:
            rows = affected_rows(batch_d, region)
            if rows.numel() < 2:
                continue
            perm = rows[torch.as_tensor(rng.permutation(rows.numel()), dtype=torch.long)]
            occ = shuffle_region_across_donors(batch_d, region, rows, perm)
            resid = deployed_residual_forward_cached(model, occ, cell_emb, meta_full)
            for i in rows.tolist():
                s = str(batch_d["subject_ids"][i])
                sids.append(s)
                comp.append(float(resid[i]) + float(tabpfn_map[s]))
    return np.array(sids, dtype=object), np.array(comp)


def main() -> None:
    # The same construction run_loco_zero_out.py:580 uses, which is how every deployed
    # interpretability run reaches this checkpoint. canonical.yaml supplies n_genes and
    # n_cell_types, which default.yaml leaves for training-time auto-detection.
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs/default.yaml"),
                          OmegaConf.load(ROOT / "configs/resdec_mhe/canonical.yaml"))
    OmegaConf.set_struct(cfg, False)
    # default.yaml declares model.head.type "bayesian" and build_model reads that key alone;
    # the deployed checkpoint carries the deterministic MLP head, so load_from_checkpoint
    # refuses on the state-dict keys unless the config names it.
    cfg.model.head.type = "deterministic"
    # default.yaml ships PLACEHOLDER data paths; a ROSMAP run must set both.
    cfg.data.metadata_path = str(ROOT / "data/metadata_ROSMAP")
    cfg.data.precomputed_dir = str(ROOT / "data/precomputed")
    splits = load_splits(SPLITS)
    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    canon_r2, per = [], {r: {True: [], False: []} for r in range(len(REGION_ORDER))}
    affected = {r: [] for r in range(len(REGION_ORDER))}
    # A delta in R2 units is read against the R2 it is a delta OF, and against the outcome
    # spread of the 7 to 14 donors the subset holds: R2 divides by that spread, so the same
    # shift in predictions moves R2 by different amounts from one fold to the next. Both are
    # recorded per fold. The mean absolute prediction shift is the same intervention measured
    # in the outcome's own units, where no subset variance enters.
    base_r2 = {r: [] for r in range(len(REGION_ORDER))}
    y_sd = {r: [] for r in range(len(REGION_ORDER))}
    shift = {r: {True: [], False: []} for r in range(len(REGION_ORDER))}
    # The null: the same region, permuted among the donors who carry it, so the region, the
    # amount of input and its marginal distribution are all held and only the donor-specific
    # content moves. A shift that the null reproduces says the model responded to an input of
    # that shape, not to this donor's tissue.
    null_shift = {r: [] for r in range(len(REGION_ORDER))}
    null_sd = {r: [] for r in range(len(REGION_ORDER))}
    null_p = {r: [] for r in range(len(REGION_ORDER))}
    rng = np.random.default_rng(SEED)

    for fold in range(N_FOLDS):
        fc = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        OmegaConf.set_struct(fc, False)
        fc.data.fold = fold
        ckpt = pick_max_r2_ckpt(CANON / f"fold{fold}" / "checkpoints")
        log.info("fold %d: %s", fold, ckpt.name)
        model, _dm, val_batches = load_fold_model_and_val_batches(
            fc, ckpt, str(SPLITS), fold, device,
            assert_canonical_batching=True, collect_val_batches=True)
        tab = _load_tabpfn_outer_map(TABPFN, fold)
        prepared = _prepare_val_batches_cached(model, val_batches, device)

        sids0, c0, y0, _, nreg0 = predict(model, prepared, tab)
        canon_r2.append(float(r2_score(y0, c0)))
        log.info("  fold %d canonical R2 %+.4f over %d donors", fold, canon_r2[-1], y0.size)

        for r in range(len(REGION_ORDER)):
            for drop in (True, False):
                _, c1, y1, had, nreg = predict(model, prepared, tab, region=r, drop_mask=drop)
                # only donors that HAVE this region and keep at least one other
                m = had & (nreg >= 2)
                if m.sum() < 5:
                    per[r][drop].append(float("nan"))
                    shift[r][drop].append(float("nan"))
                    if drop:
                        affected[r].append(int(m.sum()))
                        base_r2[r].append(float("nan"))
                        y_sd[r].append(float("nan"))
                    continue
                base = float(r2_score(y0[m], c0[m]))
                per[r][drop].append(base - float(r2_score(y1[m], c1[m])))
                shift[r][drop].append(float(np.mean(np.abs(c1[m] - c0[m]))))
                if drop:
                    affected[r].append(int(m.sum()))
                    base_r2[r].append(base)
                    y_sd[r].append(float(np.std(y0[m], ddof=1)))
            base_map = dict(zip(sids0, c0))
            draws = []
            for _ in range(N_PERM):
                s_null, c_null = predict_shuffled(model, prepared, tab, r, rng)
                if s_null.size < 5:
                    draws.append(float("nan"))
                    continue
                ref = np.array([base_map[s] for s in s_null])
                draws.append(float(np.mean(np.abs(c_null - ref))))
            draws = np.asarray(draws, dtype=float)
            obs = shift[r][True][-1]
            finite = int(np.sum(np.isfinite(draws)))
            null_shift[r].append(float(np.nanmean(draws)) if finite else float("nan"))
            null_sd[r].append(float(np.nanstd(draws, ddof=1)) if finite > 1 else float("nan"))
            null_p[r].append(float((np.nansum(draws >= obs) + 1) / (finite + 1))
                             if finite else float("nan"))
            log.info("    %-4s drop-mask %+.5f   zero-only %+.5f   (n %d, base R2 %+.4f, "
                     "|shift| %.4f vs null %.4f +/- %.4f, p %.3f)", REGION_ORDER[r],
                     per[r][True][-1], per[r][False][-1], affected[r][-1], base_r2[r][-1],
                     obs, null_shift[r][-1], null_sd[r][-1], null_p[r][-1])

    rows = []
    for r, name in enumerate(REGION_ORDER):
        rows.append({
            "region": name, "slot": r,
            "n_affected_per_fold": affected[r],
            "canonical_r2_on_affected_per_fold": [round(x, 6) for x in base_r2[r]],
            "outcome_sd_on_affected_per_fold": [round(x, 6) for x in y_sd[r]],
            "delta_r2_region_absent": [round(x, 6) for x in per[r][True]],
            "delta_r2_region_zeroed": [round(x, 6) for x in per[r][False]],
            "mean_delta_absent": round(float(np.nanmean(per[r][True])), 6),
            "mean_delta_zeroed": round(float(np.nanmean(per[r][False])), 6),
            "sd_delta_absent_across_folds": round(float(np.nanstd(per[r][True], ddof=1)), 6),
            "abs_prediction_shift_absent": [round(x, 6) for x in shift[r][True]],
            "abs_prediction_shift_zeroed": [round(x, 6) for x in shift[r][False]],
            "mean_abs_prediction_shift_absent": round(float(np.nanmean(shift[r][True])), 6),
            "null_shift_mean_per_fold": [round(x, 6) for x in null_shift[r]],
            "null_shift_sd_per_fold": [round(x, 6) for x in null_sd[r]],
            "null_p_per_fold": [round(x, 5) for x in null_p[r]],
            "null_z_per_fold": [
                round(float((o - m) / s), 3) if s and np.isfinite(s) else None
                for o, m, s in zip(shift[r][True], null_shift[r], null_sd[r])
            ],
            # Counted on the permutation rank, not on a multiple of the null SD: the null of a
            # mean absolute shift over 7 to 14 donors is bounded at zero and right-skewed, and a
            # Gaussian threshold disagrees with the rank on this data.
            "folds_at_or_below_alpha": int(
                np.nansum(np.asarray(null_p[r]) <= ALPHA)
            ),
        })
    payload = {
        "estimand": "The drop in composite R2 when one brain region is removed at inference, "
                    "scored on the donors that carry that region and retain another.",
        "why_not_all_donors": "452 of 516 donors carry a single region, so a region's removal "
                              "cannot move them; scoring on the full fold would divide a real "
                              "effect by donors the intervention never reached.",
        "canonical_r2_per_fold": [round(x, 6) for x in canon_r2],
        "region_weights_are_uniform": "RegionHandler.region_weights sits at 0.1653 to 0.1682 "
                                      "after softmax across all five folds, against 1/6, because "
                                      "only 64 of 516 donors expose it to gradient.",
        "the_delta_is_paired": "Both R2s are computed on the same donors and the same outcomes, "
                               "and differ only by the occlusion, so a model that ignored the "
                               "region would give exactly zero. A non-zero delta is a real "
                               "effect of the intervention.",
        "what_the_r2_scale_does_not_carry": "R2 divides by the outcome spread of the 7 to 14 "
                                            "donors in the subset, which differs from fold to "
                                            "fold, so the same prediction shift maps to "
                                            "different R2 deltas. Read the per-fold spread and "
                                            "the absolute prediction shift beside every mean.",
        "the_null": f"Per region and fold, {N_PERM} draws permuting that region's block among "
                    "the donors who carry it. The region, the amount of input and its marginal "
                    "distribution are held; only the donor-specific content moves. A shift the "
                    "null reproduces says the model responded to an input of that shape rather "
                    "than to this donor's tissue. p is (draws at or above the observed shift + 1) "
                    f"/ (draws + 1), so its floor is {1 / (N_PERM + 1):.6f}. 30 cells are tested, "
                    f"6 regions x 5 folds, so the Bonferroni alpha is {ALPHA:.5f} and the draw "
                    "count is set to put the floor below it.",
        "region_identity_needs_no_separate_control": "The six arms are each other's control: "
                                                     "each removes one region from every scored "
                                                     "donor, on overlapping donor sets, so a "
                                                     "region standing out among them is already "
                                                     "an identity comparison. A permuted-identity "
                                                     "draw would remove a different region per "
                                                     "donor, and a heterogeneous perturbation is "
                                                     "not the one the arms apply.",
        "regions": rows,
        "git_sha": git_sha(),
        "elapsed_min": round((time.time() - t0) / 60, 1),
    }
    OUT.write_text(json.dumps(payload, indent=1) + "\n")
    log.info("[WROTE] %s", OUT.relative_to(ROOT))
    for row in rows:
        log.info("  %-4s absent %+.5f (sd %.5f)  |shift| %.5f  p<=%.5f in %d of %d folds  n %s",
                 row["region"], row["mean_delta_absent"], row["sd_delta_absent_across_folds"],
                 row["mean_abs_prediction_shift_absent"], ALPHA,
                 row["folds_at_or_below_alpha"], N_FOLDS, row["n_affected_per_fold"])


if __name__ == "__main__":
    main()
