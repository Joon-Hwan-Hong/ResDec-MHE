"""Structural floors + label-permutation null + random-model control (Task 2.5, P-floor/P12).

Three adjudication quantities for the whole-model Phase-2 raw-space layer, computed on
one cohort/region per run and written to a single JSON:

  * **STRUCTURAL FLOOR** -- the 3-target per-CT prediction-change occlusion (Task 2.1)
    recomputed on a SHUFFLED input, for BOTH pinned shuffles: (a) gene-axis permutation
    within each (donor, CT) [row multiset preserved, gene identity scrambled] and (b)
    marginal-matched random input [per-(CT,gene) mean/var preserved, all joint structure
    destroyed]. Each shuffle is seeded with the FOLD INDEX (P-floor). Donor-permutation
    is NOT used. Input-driven signal = observed per-CT importance minus the floor.
  * **LABEL-PERMUTATION NULL** (P12) -- for the label-based method LOCO, at all 3 of its
    targets (residual / base / true_composite): the per-CT ``delta_r2_vs_canonical``
    recomputed over >= 1000 within-fold permutations of the outcome, read with the
    add-one upper-tail p reused from ``transport_permutation_null``. The predictions are
    FIXED (only the labels move), so the null needs no re-inference.
  * **RANDOM-MODEL CONTROL** (P-floor) -- the same 3-target occlusion scored with an
    UNTRAINED encoder (a freshly initialised ``ResDecLightningModule``, same
    architecture/config, checkpoint NOT loaded) for the residual/composite targets and a
    SHUFFLED-ROSMAP-CONTEXT base (the fold's context labels permuted with
    ``default_rng(seed + fold)``, mirroring the EXP-074 base negative control) for the
    base target.

Scope: the floor's unit is the SUBJECT-AVERAGED PER-CT importance vector of the
prediction-change occlusion. The per-gene layer is NOT re-run here.

Cohort seam (``--cohort`` / ``--region``) is identical to the sibling occlusion driver:
ROSMAP folds PARTITION the cohort (deltas concatenated); every ROSMAP-trained fold scores
the FULL SEA-AD region roster (per-donor MEAN over folds), with the encoder run per
donor-chunk while the NPT head sees the whole cohort.

The LOCO per-subject predictions are rebuilt here (``run_loco_zero_out`` persists only
per-CT summaries), reusing the Task-2.1 occlusion primitives exactly as LOCO does (a
per-CT composite = the canonical composite + that target's occlusion Delta) and LOCO's
own masked-R2 + fixed-base helpers, so the null is computed on LOCO's own estimand.

Outputs (fresh dir; never clobbers a deployed output):
  * ``<out-dir>/structural_floor.json``       -- floors, observed, input-driven, floored
  LOCO (``floor_loco_per_ct``, the LOCO method's own structural floor per shuffle kind,
  without which the deployed rank consensus cannot be floored as a whole), random-
    model control, label-perm null summary, provenance.
  * ``<out-dir>/structural_floor_nulls.npz``  -- the full ``[n_perm, C]`` null draws.

Usage (ROSMAP real run; controller runs the heavy GPU job in tmux):
    SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \\
    /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python \\
        scripts/resdec_mhe/whole_model/run_structural_floor.py \\
        --cohort rosmap \\
        --metadata-path data/metadata_ROSMAP \\
        --precomputed-dir data/precomputed
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.occlusion import (
    BASE_ESTIMATORS,
    align_deltas_by_subject,
    base_ct_deltas,
    base_estimator_kwargs,
    composite_ct_deltas,
    deployed_residual_forward,
    deployed_residual_forward_chunked,
    per_ct_importance_from_deltas,
    residual_ct_deltas,
    residual_ct_deltas_chunked,
    residual_ct_deltas_per_subject,
)
from src.analysis.replication.transport_permutation_null import _MIN_PERM
from src.analysis.whole_model.inputs import SHUFFLE_SEED_RULE
from src.analysis.whole_model.structural_floor import (
    REGION_SHUFFLE_SCHEMES,
    SHUFFLE_KINDS,
    label_permutation_null,
    loco_delta_r2_per_ct,
    region_multi_slot_consistent,
    region_path_matches_pseudobulk,
    shuffle_chunk_batches,
    shuffle_chunk_batches_multi_slot,
)
from src.data.constants import CELL_TYPE_ORDER
from src.data.splits import load_splits
from src.training.resdec_lightning_module import ResDecLightningModule
from src.utils.provenance import git_sha, pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from scripts.resdec_mhe.interpretability.run_loco_zero_out import (
    _load_tabpfn_outer_map,
    _masked_r2,
)
from scripts.resdec_mhe.tabpfn._helpers import resolve_tabpfn_cache_dir
from scripts.resdec_mhe.whole_model.run_occlusion import (
    _aggregate_rosmap,
    _aggregate_seaad,
    _check_base_faithfulness,
    _load_base_context,
    _seaad_chunk_batches,
)

logger = logging.getLogger("run_structural_floor")

# The 3 occlusion targets (Task 2.1) the floor + random-model control are computed for.
TARGETS = ("base", "residual", "composite")
# The 3 LOCO targets (Task 2.2) the label-perm null is computed for.
LOCO_TARGETS = ("residual", "base", "true_composite")

_TABPFN_CACHE_DEFAULT = "/host/milan/tank/Joon/__external_programs/tabpfn"
_ROSMAP_DEFAULT_OUT = (
    _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model/structural_floor"
)
_SEAAD_OUT_ROOT = _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/structural_floor"

_SCORING = (
    "Structural floor = the 3-target per-CT prediction-change occlusion (Delta = "
    "pred(CT-c-zeroed) - pred(unoccluded); per-CT importance = mean over subjects of "
    "|Delta|) recomputed on a shuffled input. Shuffle (a) gene_axis permutes the gene "
    "axis within each (donor, CT) row (row value multiset preserved exactly, gene "
    "identity scrambled); shuffle (b) marginal_matched replaces the input with an "
    "independent Gaussian draw rescaled to each (CT, gene) feature's empirical mean and "
    "variance (preserved exactly; all joint structure destroyed). Both are seeded with "
    "the fold index and applied over the fold's FULL roster (batching is an execution "
    "artifact); donor-permutation is NOT used (relabelling donors is a no-op on a "
    "subject-averaged per-CT importance vector). Input-driven = observed - floor. The "
    "LOCO label-permutation null permutes the outcome across donors (independently "
    "within each fold on ROSMAP, where the folds partition the cohort; ONE shared "
    "permutation across folds on SEA-AD, where every fold scores the identical roster, "
    "so the cross-fold correlation is preserved and the null stays honestly wide), "
    "recomputes delta_r2_vs_canonical per CT from the FIXED predictions, and reports the "
    "add-one upper-tail p on the P6 score -delta_r2_vs_canonical. Random-model control = an "
    "untrained encoder (fresh init, checkpoint not loaded) for residual/composite plus a "
    "shuffled-ROSMAP-context base (fold context labels permuted) for the base. "
    "ROSMAP region-shuffle scheme (D29-followup, §4b): ROSMAP's REAL region_pseudobulk "
    "carries several active region slots per donor (not SEA-AD's single-slot regime), so "
    "each shuffle kind is additionally crossed with how its randomness is shared across a "
    "donor's active slots. PRIMARY = 'shared' (one random key per (donor,CT), reused "
    "across every active slot + pseudobulk; preserves cross-region gene-identity "
    "coherence, stays in-distribution for the encoder's cross-region RegionHandler "
    "attention) -- this populates structural_floor/input_driven above, unchanged in "
    "shape from the SEA-AD schema. SENSITIVITY = 'independent' (a separate key per "
    "(donor,region,CT); destroys cross-region coherence, an aggressive/possibly-"
    "out-of-distribution null) -- reported separately in region_shuffle_sensitivity, "
    "None on SEA-AD (no scheme ambiguity there)."
)


# --------------------------------------------------------------------------- #
# One 3-target occlusion pass (model x batches x base context)
# --------------------------------------------------------------------------- #
def _target_deltas(
    model,
    batches: list[dict],
    X_ctx_topk: np.ndarray,
    y_ctx: np.ndarray,
    top_k_indices,
    args: argparse.Namespace,
    device: torch.device,
    *,
    chunked: bool,
    want_unocc: bool = False,
    predict_chunk_size: int = 1,
    base_estimator: str = "tabpfn",
) -> dict:
    """Per-(subject, CT) base / residual / composite occlusion deltas for one pass.

    Mirrors ``run_occlusion.process_fold``'s per-batch body, with the model, the batches
    and the base context injected so the SAME pass serves the observed run, each shuffled
    (floor) run and the random-model control. ``chunked=True`` takes the SEA-AD
    donor-chunk list (encoder per chunk, NPT head once over the full cohort);
    ``chunked=False`` takes the ROSMAP val batches. With ``want_unocc`` the un-occluded
    base + f_hat_1 + the true outcome are also returned (they feed the LOCO composites).

    ``base_estimator`` is an EXPLICIT KEYWORD for the same reason ``predict_chunk_size`` is:
    ``run_matched_degradation`` imports this helper and its parser declares neither flag, so
    reading either off ``args`` here would break that caller at runtime.

    ``predict_chunk_size`` is an EXPLICIT KEYWORD rather than another field read off ``args``,
    and that is load-bearing. This helper is imported and called by
    ``run_matched_degradation``, whose parser does not declare the flag, so reading
    ``args.predict_chunk_size`` here would raise ``AttributeError`` at RUNTIME in a real job
    while every test that hand-builds an args ``Namespace`` stayed green. A default of 1
    keeps that caller, and every recorded number, exactly as they were.
    """
    per_subject = bool(getattr(args, "residual_per_subject", False))
    if chunked:
        if per_subject:
            raise ValueError(
                "--residual-per-subject is ROSMAP-only: the SEA-AD path reduces through "
                "residual_ct_deltas_chunked, which has no per-subject primitive. Silently "
                "falling back to the batch-wide protocol would make the SEA-AD floor differ "
                "from the arm it bounds in the PROTOCOL as well as the structure, which is "
                "the defect this flag exists to remove."
            )
        residual, sids = residual_ct_deltas_chunked(model, batches)
        query_pb = np.concatenate(
            [cb["pseudobulk"].detach().cpu().numpy() for cb in batches], axis=0
        )
        base, base_unocc = base_ct_deltas(
            query_pb, X_ctx_topk, y_ctx, top_k_indices,
            seed=args.seed, device=str(device), return_unoccluded=True,
            predict_chunk_size=predict_chunk_size,
            **base_estimator_kwargs(base_estimator),
        )
        base_al, res_al, common = align_deltas_by_subject(base, sids, residual, sids)
        out = {
            "subject_ids": list(common),
            "base": base_al,
            "residual": res_al,
            "composite": composite_ct_deltas(base_al, res_al),
        }
        if want_unocc:
            out["base_unocc"] = np.asarray(base_unocc, dtype=np.float64)
            out["f1_unocc"] = np.asarray(
                deployed_residual_forward_chunked(model, batches), dtype=np.float64
            )
            out["true_y"] = np.concatenate(
                [cb["cognition"].detach().cpu().numpy().reshape(-1) for cb in batches]
            ).astype(np.float64)
        return out

    sids_all: list[str] = []
    acc: dict[str, list[np.ndarray]] = {t: [] for t in TARGETS}
    extra: dict[str, list[np.ndarray]] = {"base_unocc": [], "f1_unocc": [], "true_y": []}
    for batch in batches:
        sids = [str(s) for s in batch["subject_ids"]]
        # EXP-106 (#423) measured the batch-wide protocol suppressing the residual arm
        # by 1.963x and CHANGING its argmax, so a floor for a per-subject observed arm
        # must be computed under the per-subject protocol too.
        residual = (
            residual_ct_deltas_per_subject(model, batch)
            if per_subject
            else residual_ct_deltas(model, batch)
        )
        query_pb = batch["pseudobulk"].detach().cpu().numpy()
        base, base_unocc = base_ct_deltas(
            query_pb, X_ctx_topk, y_ctx, top_k_indices,
            seed=args.seed, device=str(device), return_unoccluded=True,
            predict_chunk_size=predict_chunk_size,
            **base_estimator_kwargs(base_estimator),
        )
        base_al, res_al, common = align_deltas_by_subject(base, sids, residual, sids)
        sids_all.extend(common)
        acc["base"].append(base_al)
        acc["residual"].append(res_al)
        acc["composite"].append(composite_ct_deltas(base_al, res_al))
        if want_unocc:
            extra["base_unocc"].append(np.asarray(base_unocc, dtype=np.float64))
            extra["f1_unocc"].append(
                np.asarray(deployed_residual_forward(model, batch), dtype=np.float64)
            )
            extra["true_y"].append(
                batch["cognition"].detach().cpu().numpy().reshape(-1).astype(np.float64)
            )
    out = {"subject_ids": sids_all}
    out.update({t: np.concatenate(acc[t], axis=0) for t in TARGETS})
    if want_unocc:
        out.update({k: np.concatenate(v) for k, v in extra.items()})
    return out


# --------------------------------------------------------------------------- #
# LOCO per-subject predictions (run_loco persists only per-CT summaries)
# --------------------------------------------------------------------------- #
def _loco_predictions(
    observed: dict,
    args: argparse.Namespace,
    fold: int,
    cohort: str,
    fixed_base_override: np.ndarray | None = None,
) -> dict:
    """Rebuild LOCO's canonical + per-CT composites for the 3 targets, one fold.

    A per-CT composite IS the canonical composite plus that target's occlusion
    Delta, so the arrays already computed by :func:`_target_deltas` determine every LOCO
    prediction without a second forward. The FIXED base of the residual target matches
    LOCO's: on ROSMAP it is the deployed ``tabpfn_outer`` OOF cache (so the null is read
    against the byte-identical deployed residual-LOCO estimand); on SEA-AD it is the P4
    un-occluded base (no SEA-AD tabpfn cache exists or is loaded).
    """
    base_unocc = observed["base_unocc"]
    f1_unocc = observed["f1_unocc"]
    base_delta = np.asarray(observed["base"], dtype=np.float64)
    residual_delta = np.asarray(observed["residual"], dtype=np.float64)
    n_ct = base_delta.shape[1]

    if fixed_base_override is not None:
        # A FLOOR arm: use its own un-occluded base. Reading the deployed OOF cache here
        # would mix a REAL base with FLOORED deltas, so the result would not bound the
        # arm it sits beside.
        fixed_base = np.asarray(fixed_base_override, dtype=np.float64)
    elif cohort == "rosmap":
        tabpfn_map = _load_tabpfn_outer_map(Path(args.tabpfn_dir), fold)
        fixed_base = np.array(
            [float(tabpfn_map[str(s)]) for s in observed["subject_ids"]], dtype=np.float64
        )
    else:
        fixed_base = base_unocc

    canonical_bt = base_unocc + f1_unocc
    canonical = {
        "residual": fixed_base + f1_unocc,
        "base": canonical_bt,
        "true_composite": canonical_bt,
    }
    loco = {
        "residual": np.stack(
            [canonical["residual"] + residual_delta[:, c] for c in range(n_ct)], axis=1
        ),
        "base": np.stack(
            [base_unocc + base_delta[:, c] + f1_unocc for c in range(n_ct)], axis=1
        ),
        "true_composite": np.stack(
            [base_unocc + base_delta[:, c] + f1_unocc + residual_delta[:, c]
             for c in range(n_ct)],
            axis=1,
        ),
    }
    return {"true_y": observed["true_y"], "canonical": canonical, "loco": loco}


# --------------------------------------------------------------------------- #
# Per-fold driver
# --------------------------------------------------------------------------- #
def _untrained_model(fold_cfg, device: torch.device, seed: int):
    """A freshly initialised encoder+head: same architecture/config, NO checkpoint.

    The random-model control's residual/composite arm (P-floor). ``ResDecLightningModule``
    is constructed exactly as ``load_from_checkpoint`` constructs it (same ``config``),
    but the trained state dict is never loaded, so every learned weight is at its
    initialisation distribution. The torch RNG is seeded so the control is reproducible,
    inside ``fork_rng`` so seeding the control does not reset the process-wide torch RNG
    for the folds that follow.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ResDecLightningModule(config=fold_cfg).to(device).eval()


def process_fold(
    args: argparse.Namespace, cfg, fold: int, device: torch.device, splits: dict
) -> dict:
    """Observed + both floors + random-model control + LOCO predictions for one fold.

    MEMORY PROFILE (differs from ``run_occlusion.process_fold``, which moves one ROSMAP
    val batch to device at a time): the whole fold's batches are held on device for the
    duration, because the SAME batches are re-read by four passes (observed, two floors,
    random-model control) and re-materialising them per pass would cost four dataloader
    traversals. On ROSMAP that is the fold's ~104 val donors resident at once (roughly 5x
    the per-batch ``cell_data`` residency of the occlusion driver) rather than 24.
    """
    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    # Per-fold cfg copy: the ResDec lightning-module __init__ REQUIRES cfg.data.fold so
    # its TabPFN residual base loads the correct fold's .npz (mirrors run_occlusion).
    fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.set_struct(fold_cfg, False)
    fold_cfg.data.fold = fold

    chunked = args.cohort == "seaad"
    model, _dm, val_batches = load_fold_model_and_val_batches(
        fold_cfg, ckpt_path, args.splits_path, fold, device,
        assert_canonical_batching=True,
        collect_val_batches=not chunked,
    )
    X_ctx_topk, y_ctx, top_k_indices = _load_base_context(fold_cfg, args, fold, splits)

    if chunked:
        batches = [
            move_batch_to_device(cb, device)
            for cb in _seaad_chunk_batches(args, fold_cfg, fold, splits)
        ]
    else:
        batches = [move_batch_to_device(b, device) for b in val_batches]

    # SEA-AD: the floor writes the shuffled pseudobulk into the region path's ONE active
    # slot (each SEA-AD region's own native anatomical slot, e.g. EC for MEC/LEC, not
    # always PFC), so a nonzero slot outside the active one -- or more than one active
    # slot -- would survive un-shuffled and contaminate the floor with real input
    # structure. That is a hard STOP, not a recorded flag. ROSMAP's REAL
    # region_pseudobulk has SEVERAL active slots by construction (the deployed regime),
    # so it uses the multi-slot-aware validator + shuffle instead -- see below.
    if args.cohort == "seaad":
        bad = [i for i, b in enumerate(batches) if not region_path_matches_pseudobulk(b)]
        if bad:
            raise ValueError(
                f"fold {fold}: batches {bad} carry a region_pseudobulk that is not a "
                "single-slot image of pseudobulk (the active slot's image differs from "
                "pseudobulk, a slot outside the active one is nonzero, or more/fewer than "
                "one slot is active). The structural floor shuffles the active slot only, "
                "so it would leave real input structure in the encoder's region path -- "
                "STOP and reconcile the region routing before running the floor."
            )
    else:
        bad = [i for i, b in enumerate(batches) if not region_multi_slot_consistent(b)]
        if bad:
            raise ValueError(
                f"fold {fold}: batches {bad} carry a region_pseudobulk that is not a "
                "well-formed multi-slot image (an inactive slot is nonzero, or an active "
                "PFC slot disagrees with pseudobulk). Structural-floor shuffling would "
                "leave real input structure un-shuffled in the encoder's region path -- "
                "STOP and reconcile the region routing before running the floor."
            )

    observed = _target_deltas(
        model, batches, X_ctx_topk, y_ctx, top_k_indices, args, device,
        chunked=chunked, want_unocc=True,
        predict_chunk_size=args.predict_chunk_size,
        base_estimator=args.base_estimator,
    )
    if args.cohort == "rosmap" and args.check_base:
        # Runtime invariant BEFORE the multi-hour floor passes: the recomputed
        # un-occluded base must reproduce the deployed OOF base (run_occlusion's
        # Spearman >= 0.999 rule). The floor is read as observed-minus-floor, so a
        # drifted observed would silently poison G2. The base is already in hand.
        _check_base_faithfulness(
            fold, list(observed["subject_ids"]), observed["base_unocc"], args.base_oof_dir
        )

    # FLOOR: the same occlusion on each shuffled input, seeded with the FOLD INDEX
    # (P-floor). The shuffle always runs over the fold's FULL roster (batching is an
    # execution artifact on both cohorts): see shuffle_chunk_batches for why a per-batch
    # shuffle would both mis-scope marginal_matched's moments and replicate one draw.
    # ROSMAP additionally crosses each shuffle kind with REGION_SHUFFLE_SCHEMES:
    # "shared" is PRIMARY (stored as `floor`, keeping the SEA-AD-compatible schema
    # byte-for-byte), "independent" is a sensitivity arm stored
    # separately (`floor_region_independent`) so nothing downstream needs to change.
    floor: dict[str, dict[str, np.ndarray]] = {}
    floor_loco: dict[str, dict] = {}
    floor_region_independent: dict[str, dict[str, np.ndarray]] | None = (
        {} if args.cohort == "rosmap" else None
    )
    for kind in SHUFFLE_KINDS:
        if args.cohort == "rosmap":
            shuffled = shuffle_chunk_batches_multi_slot(
                batches, kind, scheme="shared", seed=fold
            )
        else:
            shuffled = shuffle_chunk_batches(batches, kind, seed=fold)
        res = _target_deltas(
            model, shuffled, X_ctx_topk, y_ctx, top_k_indices, args, device,
            chunked=chunked, want_unocc=True,
            predict_chunk_size=args.predict_chunk_size,
        base_estimator=args.base_estimator,
        )
        floor[kind] = {t: res[t] for t in TARGETS}
        # LOCO's floor comes free from these arrays: a per-CT composite IS the canonical
        # composite plus that target's occlusion delta, so no second forward is needed
        # (see _loco_predictions). Without it LOCO was one of only two rank-consensus
        # methods with no structural floor, which left the DEPLOYED consensus unfloorable
        # as a whole (EXP-108).
        #
        # The override makes this floor use the FLOOR ARM'S OWN un-occluded base rather
        # than the deployed tabpfn_outer cache the observed arm uses. A floor must differ
        # from the arm it bounds in the SHUFFLE variable alone; splicing a real base into
        # a shuffled arm reintroduces exactly the mismatch the floor exists to control.
        floor_loco[kind] = _loco_predictions(
            res, args, fold, args.cohort, fixed_base_override=res["base_unocc"],
        )
        logger.info("fold %d: floor '%s' done", fold, kind)

        if args.cohort == "rosmap":
            shuffled_indep = shuffle_chunk_batches_multi_slot(
                batches, kind, scheme="independent", seed=fold
            )
            res_indep = _target_deltas(
                model, shuffled_indep, X_ctx_topk, y_ctx, top_k_indices, args, device,
                chunked=chunked,
                predict_chunk_size=args.predict_chunk_size,
        base_estimator=args.base_estimator,
            )
            floor_region_independent[kind] = {t: res_indep[t] for t in TARGETS}
            logger.info("fold %d: floor '%s' (region-independent) done", fold, kind)

    # RANDOM-MODEL CONTROL: untrained encoder (residual/composite) + shuffled-ROSMAP-
    # context base (EXP-074 negative control: permute the fold's context labels).
    del model
    rand_model = _untrained_model(fold_cfg, device, args.seed + fold)
    y_ctx_shuffled = np.random.default_rng(args.seed + fold).permutation(y_ctx)
    control = _target_deltas(
        rand_model, batches, X_ctx_topk, y_ctx_shuffled, top_k_indices, args, device,
        chunked=chunked,
        predict_chunk_size=args.predict_chunk_size,
        base_estimator=args.base_estimator,
    )
    del rand_model

    out = {
        "subject_ids": list(observed["subject_ids"]),
        "observed": {t: observed[t] for t in TARGETS},
        "floor": floor,
        "floor_loco": floor_loco,
        "random_model": {t: control[t] for t in TARGETS},
        "loco": _loco_predictions(observed, args, fold, args.cohort),
        "region_path_verified": True,
    }
    if floor_region_independent is not None:
        out["floor_region_independent"] = floor_region_independent
    return out


# --------------------------------------------------------------------------- #
# Aggregation + summary
# --------------------------------------------------------------------------- #
def _aggregate_block(per_fold: list[dict], key_path: tuple[str, ...], cohort: str) -> dict:
    """Aggregate one per-fold delta block into per-CT importance (cohort rule)."""
    def _pick(f: dict) -> dict:
        node = f
        for k in key_path:
            node = node[k]
        return {"subject_ids": f["subject_ids"], **{t: node[t] for t in TARGETS}}

    blocks = [_pick(f) for f in per_fold]
    agg = _aggregate_seaad(blocks) if cohort == "seaad" else _aggregate_rosmap(blocks)
    return agg


def _per_ct(agg: dict) -> dict:
    return {t: per_ct_importance_from_deltas(agg[t]).astype(float).tolist() for t in TARGETS}


def _loco_nulls(per_fold: list[dict], n_perm: int, seed: int, cohort: str) -> dict:
    """Add-one label-permutation null on LOCO's per-CT ``delta_r2_vs_canonical`` (P12).

    The P6 LOCO score is ``-delta_r2_vs_canonical`` (a bigger accuracy drop = a more
    important CT), so the upper-tail add-one p is read on the negated delta.

    All 3 targets are scored inside ONE null so that a permutation draw is shared across
    them (they are three views of the same donors) and so the canonical R2 term, which
    base and true_composite always share and which all three share on SEA-AD, is computed
    once per draw instead of once per target per draw.

    Permutation scheme: ROSMAP folds PARTITION the cohort, so each fold's labels are
    permuted independently; every SEA-AD fold carries the IDENTICAL roster, so ONE shared
    donor permutation is applied to all folds (``shared_labels``) to preserve the
    cross-fold correlation and keep the null honestly wide.
    """
    labels = [np.asarray(f["loco"]["true_y"], dtype=np.float64) for f in per_fold]
    shared = cohort == "seaad"
    if shared:
        ref = labels[0]
        for i, y in enumerate(labels[1:], start=1):
            if y.shape != ref.shape or not np.array_equal(
                np.nan_to_num(y, nan=np.inf), np.nan_to_num(ref, nan=np.inf)
            ):
                raise ValueError(
                    f"SEA-AD fold {i} outcome differs from fold 0; the shared-permutation "
                    "null assumes every fold scores the identical donor roster "
                    "(run_occlusion._aggregate_seaad enforces the same roster/order)"
                )

    scores = {
        t: {
            "canonical": [f["loco"]["canonical"][t] for f in per_fold],
            "loco": [f["loco"]["loco"][t] for f in per_fold],
            # Identity key: targets sharing the SAME canonical arrays share its R2 term.
            "canon_key": tuple(id(f["loco"]["canonical"][t]) for f in per_fold),
        }
        for t in LOCO_TARGETS
    }

    def _stat(s, y):
        canon_cache: dict[tuple, float] = {}
        blocks = []
        for t in LOCO_TARGETS:
            key = s[t]["canon_key"]
            if key not in canon_cache:
                canon_cache[key] = float(
                    np.mean([_masked_r2(yy, cc) for yy, cc in zip(y, s[t]["canonical"])])
                )
            blocks.append(
                -loco_delta_r2_per_ct(
                    y, s[t]["canonical"], s[t]["loco"], _masked_r2,
                    canonical_mean_r2=canon_cache[key],
                )
            )
        return np.concatenate(blocks)

    joint = label_permutation_null(
        scores, labels, n_perm=n_perm, seed=seed, stat_fn=_stat, shared_labels=shared,
    )
    n_ct = int(np.asarray(per_fold[0]["loco"]["loco"][LOCO_TARGETS[0]]).shape[1])
    return {
        t: {
            "obs": joint["obs"][i * n_ct : (i + 1) * n_ct],
            "null": joint["null"][:, i * n_ct : (i + 1) * n_ct],
            "p": joint["p"][i * n_ct : (i + 1) * n_ct],
            "n_perm": joint["n_perm"],
        }
        for i, t in enumerate(LOCO_TARGETS)
    }


def _floor_loco_per_ct(per_fold: list[dict]) -> dict:
    """Per-cell-type LOCO score for each shuffle kind, the FLOOR of the LOCO method.

    LOCO was one of only two rank-consensus methods with no structural floor, so the
    deployed 10-method consensus had never been floored as a whole. The floored arms
    are produced per fold by ``_loco_predictions(..., fixed_base_override=...)``; this
    reduces them to the same statistic the observed arm reports.

    The statistic is ``-loco_delta_r2_per_ct``, matching the observed LOCO score exactly
    (which reaches the summary through ``label_permutation_null``'s ``score_obs``), so
    the floor and the arm it bounds are the same quantity computed on shuffled input.

    Each kind uses ITS OWN canonical arrays, never the observed arm's: a floor must
    differ from its arm in the shuffle variable ALONE, and borrowing the observed
    canonical would make it differ in the baseline too.
    """
    if not per_fold or "floor_loco" not in per_fold[0]:
        return {}
    out: dict[str, dict] = {}
    for kind in per_fold[0]["floor_loco"]:
        y = [np.asarray(f["floor_loco"][kind]["true_y"], dtype=np.float64) for f in per_fold]
        block: dict[str, list] = {}
        for t in LOCO_TARGETS:
            canon = [f["floor_loco"][kind]["canonical"][t] for f in per_fold]
            loco = [f["floor_loco"][kind]["loco"][t] for f in per_fold]
            canon_mean = float(
                np.mean([_masked_r2(yy, cc) for yy, cc in zip(y, canon)])
            )
            block[t] = (
                -loco_delta_r2_per_ct(
                    y, canon, loco, _masked_r2, canonical_mean_r2=canon_mean
                )
            ).tolist()
        out[kind] = block
    return out


def _assert_finite(payload, path: str = "summary") -> None:
    """Raise on any non-finite number anywhere in the JSON payload (STOP condition 5)."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(payload, list):
        for i, v in enumerate(payload):
            _assert_finite(v, f"{path}[{i}]")
    elif isinstance(payload, float) and not np.isfinite(payload):
        raise ValueError(
            f"non-finite value at {path}; every recorded quantity must be finite "
            "(STOP condition 5 -- do not write a degenerate floor/null)"
        )


def build_summary(
    per_fold: list[dict], args: argparse.Namespace, elapsed_min: float
) -> tuple[dict, dict]:
    """Assemble the output JSON payload + the raw null draws for the npz."""
    observed = _aggregate_block(per_fold, ("observed",), args.cohort)
    control = _aggregate_block(per_fold, ("random_model",), args.cohort)
    floors = {
        kind: _aggregate_block(per_fold, ("floor", kind), args.cohort)
        for kind in SHUFFLE_KINDS
    }

    obs_ct = _per_ct(observed)
    floor_ct = {kind: _per_ct(agg) for kind, agg in floors.items()}
    input_driven = {
        kind: {
            t: (np.asarray(obs_ct[t]) - np.asarray(floor_ct[kind][t])).tolist()
            for t in TARGETS
        }
        for kind in SHUFFLE_KINDS
    }

    # ROSMAP region-shuffle SENSITIVITY arm: the "independent" region_shuffle_scheme,
    # reported alongside the PRIMARY "shared" scheme above
    # (which populates `structural_floor`/`input_driven` unchanged) rather than as a
    # silent substitute. Absent entirely on SEA-AD (single active slot, no scheme
    # ambiguity -- `floor_region_independent` is never populated in process_fold there).
    region_sensitivity = None
    if args.cohort == "rosmap" and "floor_region_independent" in per_fold[0]:
        floors_indep = {
            kind: _aggregate_block(per_fold, ("floor_region_independent", kind), args.cohort)
            for kind in SHUFFLE_KINDS
        }
        floor_ct_indep = {kind: _per_ct(agg) for kind, agg in floors_indep.items()}
        region_sensitivity = {
            "region_shuffle_scheme": "independent",
            # THE BASE ROW IS IDENTITY BY CONSTRUCTION AND MUST NOT BE READ AS AGREEMENT.
            # Both schemes are seeded with `seed=fold` and consume the SAME first draw
            # from that stream for `pseudobulk`: under "shared" the draw happens in the
            # first branch and is reused, under "independent" the first branch
            # short-circuits and the draw happens in the second. The base target's
            # TabPFN query is the pseudobulk ALONE, so its floor is bit-identical across
            # the two schemes. Measured on the deployed artifact: base
            # max|primary - independent| is EXACTLY 0.0 for both shuffle kinds, against
            # 1.0e-03 to 3.0e-03 for residual and composite, which DO read the region
            # tensor and so genuinely differ. Any sentence of the form "the two region
            # shuffle schemes agree" is, for the base target, a restatement of the seed.
            "base_row_is_identity_by_construction": True,
            "base_row_note": (
                "The base target's floor is bit-identical between the shared and "
                "independent region-shuffle schemes because both consume the same first "
                "draw for `pseudobulk` and the base query is the pseudobulk alone. Only "
                "the residual and composite rows carry information here."
            ),
            "structural_floor": {
                kind: {"per_ct_importance": floor_ct_indep[kind]} for kind in SHUFFLE_KINDS
            },
            "input_driven": {
                kind: {
                    t: (np.asarray(obs_ct[t]) - np.asarray(floor_ct_indep[kind][t])).tolist()
                    for t in TARGETS
                }
                for kind in SHUFFLE_KINDS
            },
        }

    nulls = _loco_nulls(per_fold, args.n_perm, args.seed, args.cohort)
    n_cell_types = int(observed[TARGETS[0]].shape[1])
    ct_names = list(CELL_TYPE_ORDER[:n_cell_types])

    summary = {
        "cohort": args.cohort,
        "region": args.region if args.cohort == "seaad" else None,
        "targets": list(TARGETS),
        "loco_targets": list(LOCO_TARGETS),
        # The LOCO method's own structural floor, per shuffle kind. Without this the
        # deployed rank consensus cannot be floored as a whole, because LOCO votes in
        # it. Absent (empty) on any run whose per-fold records carry no floored arm.
        "floor_loco_per_ct": _floor_loco_per_ct(per_fold),
        "shuffles": list(SHUFFLE_KINDS),
        "n_subjects": int(len(observed["subject_ids"])),
        "n_folds": int(args.n_folds),
        "n_cell_types": n_cell_types,
        "cell_types": ct_names,
        "observed": {"per_ct_importance": obs_ct},
        "structural_floor": {
            kind: {"per_ct_importance": floor_ct[kind]} for kind in SHUFFLE_KINDS
        },
        "input_driven": input_driven,
        "region_shuffle_sensitivity": region_sensitivity,
        "random_model_control": {"per_ct_importance": _per_ct(control)},
        "label_permutation_null": {
            "loco": {
                t: {
                    "score": "-delta_r2_vs_canonical (P6 LOCO field)",
                    "score_obs": np.asarray(nulls[t]["obs"], dtype=float).tolist(),
                    "p": np.asarray(nulls[t]["p"], dtype=float).tolist(),
                    "null_mean": np.mean(nulls[t]["null"], axis=0).astype(float).tolist(),
                    "null_std": np.std(nulls[t]["null"], axis=0).astype(float).tolist(),
                    "n_perm": int(nulls[t]["n_perm"]),
                }
                for t in LOCO_TARGETS
            }
        },
        "scoring": _SCORING,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "seed": int(args.seed),
            "shuffle_seed_rule": SHUFFLE_SEED_RULE,
            "random_model_seed_rule": (
                "torch.manual_seed(seed + fold) for the untrained encoder; "
                "np.random.default_rng(seed + fold).permutation(y_ctx) for the "
                "shuffled-ROSMAP-context base (EXP-074 negative control)"
            ),
            "n_perm": int(args.n_perm),
            "perm_seed": int(args.seed),
            "label_permutation_scheme": (
                "shared donor permutation across folds (identical SEA-AD roster)"
                if args.cohort == "seaad"
                else "independent within-fold permutation (ROSMAP folds partition)"
            ),
            "region_path_single_slot_verified": bool(
                all(f["region_path_verified"] for f in per_fold)
            ),
            "region_shuffle_scheme": (
                "shared (PRIMARY) per (donor,CT) across every active region slot + "
                "pseudobulk; the independent-scheme sensitivity arm is reported "
                "separately in region_shuffle_sensitivity (D29-followup, §4b)"
                if args.cohort == "rosmap" else None
            ),
            "pred_root": str(args.pred_root),
            "splits_path": str(args.splits_path),
            "metadata_path": str(args.metadata_path),
            "precomputed_dir": str(args.precomputed_dir),
            "device": str(args.device),
            "elapsed_min": round(float(elapsed_min), 2),
            "aggregation": (
                "rosmap: out-of-fold partition (concatenate); "
                "seaad: per-donor fold ensemble (mean over 5 folds)"
            ),
        },
    }
    null_arrays = {
        f"loco_{t}_null": np.asarray(nulls[t]["null"], dtype=np.float64)
        for t in LOCO_TARGETS
    }
    return summary, null_arrays


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, default=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml")
    p.add_argument("--pred-root", type=Path, default=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42")
    p.add_argument("--splits-path", type=Path, default=_WORKTREE_ROOT / "outputs/splits.json")
    p.add_argument(
        "--metadata-path", type=Path, default=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        help="Directory holding ROSMAP metadata.csv (REQUIRED: configs/default.yaml "
             "ships a placeholder). Always ROSMAP, on both cohorts.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=_WORKTREE_ROOT / "data/precomputed",
        help="ROSMAP PrecomputedDataset R*.pt cache (REQUIRED: config ships a placeholder).",
    )
    p.add_argument("--top-k-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical")
    p.add_argument(
        "--tabpfn-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical",
        help="Dir of the deployed per-fold tabpfn_outer_fold{f}.npz = the FIXED base of "
             "the ROSMAP residual-LOCO target (D18). ROSMAP-only; on --cohort seaad the "
             "fixed base is the P4 un-occluded base and this dir is never read.",
    )
    p.add_argument(
        "--base-oof-dir", type=Path, default=_WORKTREE_ROOT / "data/canonical",
        help="Dir of the deployed OOF base cache (tabpfn_outer_fold{f}.npz) that the "
             "ROSMAP base self-check reproduces. Default data/canonical.",
    )
    p.add_argument(
        "--check-base", action=argparse.BooleanOptionalAction, default=True,
        help="ROSMAP-only runtime self-check that the recomputed unoccluded base "
             "reproduces the deployed OOF base (Spearman >= 0.999) BEFORE the floor "
             "passes; a drift RAISES. Default ON; --no-check-base disables. Ignored on "
             "--cohort seaad (the OOF cache is keyed by ROSMAP donors).",
    )
    p.add_argument(
        "--base-estimator", choices=list(BASE_ESTIMATORS), default="tabpfn",
        help="Which estimator the base-side arms recompute. 'tabpfn' (default) is the "
             "deployed arm's base. 'stacked' is the TabPFN+RandomForest average the "
             "cogn_residual panel arms deploy; a floor built with the wrong one differs "
             "from the arm it bounds in the estimator as well as in the shuffle.",
    )
    p.add_argument("--top-k", type=int, default=2000)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--predict-chunk-size", type=int, default=1,
        help="Occluded queries per TabPFN predict call in the BASE arm. Default 1 "
             "is the deployed behaviour and reproduces every recorded number "
             "exactly. Raising it is a real speedup (3.02x at 8, measured on real "
             "fold-0 data) that also MOVES THE MAGNITUDES by 0.033 per cent, "
             "because TabPFN normalises across the query set and the batch "
             "composition is part of that set. Ranks are exact through 8 and only "
             "approximate above it. The setting is recorded in the artifact's "
             "provenance, so two vintages are distinguishable on sight rather than "
             "differing invisibly in the fourth decimal (D354, D362, D366). "
             "Passed to _target_deltas as an EXPLICIT KEYWORD, never read off args "
             "inside it: run_matched_degradation imports that helper and does not "
             "declare this flag (D382).",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--n-perm", type=int, default=1000,
        help="Label-permutation draws for the LOCO null (P12 requires >= 1000).",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output dir (fresh; never clobbers a deployed output). Default: "
             "outputs/canonical/interpretability/whole_model/structural_floor for rosmap; "
             "outputs/replication/seaad/whole_model/structural_floor/<region> for seaad.",
    )
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to score. 'rosmap' (default) = the deployed val partition "
             "(out-of-fold). 'seaad' (requires --region) = the SEA-AD region roster, "
             "per-donor fold ensemble.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/MEC). Required when --cohort=seaad.",
    )
    p.add_argument(
        "--residual-per-subject", action="store_true",
        help=(
            "ROSMAP only. Compute the residual arm by occluding ONE subject at a time "
            "against an intact reference population, matching the base arm's query-only "
            "protocol. EXP-106 measured the deployed batch-wide protocol suppressing the "
            "residual by 1.963x and CHANGING its top cell type, so a floor for a "
            "per-subject observed arm MUST be computed this way: a batch-wide floor would "
            "differ from the arm it bounds in the protocol as well as the structure. Gets "
            "its own out-dir suffix."
        ),
    )
    p.add_argument(
        "--seaad-encoder-chunk", type=int, default=20,
        help="Donor-chunk size for the SEA-AD encoder sub-batching (bounds the encoder's "
             "HGT-edge GPU memory; the NPT head still runs once over the full roster). "
             "Ignored on --cohort rosmap.",
    )
    return p


def _resolve_out_dir(args: argparse.Namespace) -> Path:
    if args.out_dir is not None:
        return Path(args.out_dir)
    if args.cohort == "seaad":
        return _SEAAD_OUT_ROOT / args.region
    base = _ROSMAP_DEFAULT_OUT
    # The per-subject arm is a DIFFERENT estimand under identical filenames, so it gets
    # its own directory rather than a stamp. Every deployed floor artifact predates the
    # flag and therefore carries no opinion about it, which is exactly how a deployed arm
    # ends up unable to protect itself from an overwrite (D190).
    if getattr(args, "residual_per_subject", False):
        base = base.with_name(base.name + "_residual_per_subject")
    return base


def main(args: argparse.Namespace) -> int:
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to score, "
            "e.g. DFC/MTG/MEC); got --region=None."
        )
    # Validate BEFORE the multi-hour per-fold GPU work, not when the null is finally run.
    if args.n_perm < _MIN_PERM:
        raise ValueError(
            f"--n-perm must be >= {_MIN_PERM} for a stable add-one empirical p (P12); "
            f"got {args.n_perm}."
        )

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    out_dir = _resolve_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # base_ct_deltas builds a real TabPFN V2_6, which needs the model cache dir.
    resolve_tabpfn_cache_dir(default=_TABPFN_CACHE_DEFAULT)

    cfg = OmegaConf.merge(
        OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.metadata_path = str(args.metadata_path)
    cfg.data.precomputed_dir = str(args.precomputed_dir)

    splits = load_splits(str(args.splits_path))

    t_start = time.time()
    per_fold = [
        process_fold(args, cfg, fold, device, splits) for fold in range(args.n_folds)
    ]
    summary, null_arrays = build_summary(
        per_fold, args, (time.time() - t_start) / 60.0
    )
    _assert_finite(summary)
    for name, arr in null_arrays.items():
        if not np.isfinite(arr).all():
            raise ValueError(
                f"non-finite draws in {name}; every recorded quantity must be finite "
                "(STOP condition 5 -- do not write a degenerate null)"
            )

    np.savez(out_dir / "structural_floor_nulls.npz", **null_arrays)
    (out_dir / "structural_floor.json").write_text(json.dumps(summary, indent=2))
    logger.info(
        "wrote %s + structural_floor_nulls.npz (%d subjects)",
        out_dir / "structural_floor.json", summary["n_subjects"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
