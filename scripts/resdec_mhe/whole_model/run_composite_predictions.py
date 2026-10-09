"""SEA-AD predict-only composite pass: one unoccluded ``y_hat`` per donor per fold.

The composite prediction is ``y_hat = y_base + f_hat_1``. Both halves already exist as
deployed machinery, but nowhere on disk as a per-donor SEA-AD prediction vector: the
efficacy-transport tree carries the BASE only, and the Phase-2 occlusion / per-gene
outputs carry aggregated per-CT importances with no per-donor prediction. This driver
closes that gap with the cheapest pass that produces it, ONE forward per donor per
fold, so nothing downstream has to re-run an attribution sweep to recover a prediction.

  * base ``y_base``     -- the per-fold SEA-AD ``tabpfn_outer`` map (``--tabpfn-dir``,
                           ``tabpfn_outer_fold{f}.npz``), READ rather than refit. Reading
                           is the same procedure, not merely a similar one: the cached
                           map and an in-script refit both fit through
                           ``build_regressor`` / ``load_validated_top_k`` /
                           ``select_top_k`` under the raw base bracket
                           (``run_base_transport.py`` against ``occlusion.base_ct_deltas``),
                           on the same ROSMAP fold-train context and the same SEA-AD
                           query, so the two agree up to TabPFN's GPU nondeterminism
                           while a refit merely duplicates a run that already exists.
                           No other consumer reads this tree today, so reading it is not
                           a shared-value guarantee, only the cheaper route to the same
                           number. The map must cover the region roster EXACTLY: a short
                           map is the silent ``.get(sid, np.nan)`` failure the LOCO
                           consumers carry, and a map with unexpected donors means it
                           belongs to another region or another roster vintage.
  * residual ``f_hat_1`` -- ``deployed_residual_forward_chunked``, the same un-occluded
                           encoder+head forward LOCO scores its canonical composite
                           with. The encoder runs one donor-chunk at a time to bound its
                           HGT-edge memory while the NPT head still attends over the
                           whole cohort, so the result is identical (to float32 noise) to
                           a single full-roster forward.

Fold multiplicity (D12a): the ROSMAP folds partition ROSMAP, not SEA-AD, so every
ROSMAP-trained fold scores the FULL SEA-AD region roster. The five npz files are
therefore ONE roster predicted five times, NOT five disjoint subsets: concatenating them
would count every donor five times. Collapsing them to one row per donor is the reader's
step (``build_seaad_residual_csv.py``).

Two brackets, named apart because both have a setting called "raw". The ENCODER-input
bracket (P13) is raw here, its PRIMARY setting, and the scale-align sensitivity arm is
not wired into this pass. The BASE bracket is ``--base-bracket``, which P13 does not
scope (``brackets.py`` applies to encoder inputs only) and which D30/D-open-1 resolved as
raw-primary with light as the sensitivity arm. It is an explicit flag rather than
something inferred from ``--tabpfn-dir``'s path text: it selects that flag's default AND
names the output arm, so the two arms cannot collide by default. Following the house
convention, raw keeps the un-suffixed output path and a non-raw arm gets its own
subdirectory.

Outputs: ``<out-dir>/predictions_fold{f}.npz`` with keys ``subject_ids`` (the region
roster, in roster order), ``y_true`` (the SEA-AD cognition the batch carries, NaN for a
donor with no cognitive label) and ``y_pred``; plus ``<out-dir>/provenance.json``, which
records the base map and bracket a given output came from and is written BEFORE the fold
loop so an interrupted run is still identifiable.

Usage (the controller runs the heavy GPU job in tmux):
    SCIPY_ARRAY_API=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \\
    /host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python \\
        scripts/resdec_mhe/whole_model/run_composite_predictions.py --region MTG
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.whole_model.batch_provider import (
    build_seaad_region_batch,
    seaad_region_roster,
)
from src.analysis.whole_model.occlusion import deployed_residual_forward_chunked
from src.data.cohorts.seaad import SeaadCohort
from src.data.feature_loaders import compute_age_stats_from_training
from src.data.splits import load_splits
from src.utils.provenance import git_sha, pick_max_r2_ckpt

from scripts.resdec_mhe.interpretability._fold_loader import (
    load_fold_model_and_val_batches,
    move_batch_to_device,
)

logger = logging.getLogger("run_composite_predictions")

# SEA-AD cohort config (relative to the repo-root cwd, matching the sibling seam'd
# drivers' convention).
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"

_DEFAULT_TABPFN_ROOT = (
    _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/tabpfn_outer"
)
_DEFAULT_OUT_ROOT = (
    _WORKTREE_ROOT / "outputs/replication/seaad/whole_model/composite_predictions"
)

# The BASE bracket arms (D30/D-open-1: raw primary, light the sensitivity arm). These are
# NOT the P13 encoder brackets, which are raw / scale-align, so ``brackets.BRACKETS`` and
# its validator are deliberately not reused here.
BASE_BRACKETS = ("raw", "light")
BASE_BRACKET_RAW = "raw"

_PROVENANCE_NAME = "provenance.json"
# Fields of an existing provenance sidecar that must match this run, or its outputs would
# be overwritten by a run they no longer describe.
_PROVENANCE_IDENTITY_KEYS = ("region", "base_bracket", "tabpfn_dir")

# Cap on the ids echoed in a roster-mismatch message, so an 84-donor disagreement
# stays readable.
_ID_LIST_LIMIT = 10


def _format_ids(ids: list[str]) -> str:
    if len(ids) <= _ID_LIST_LIMIT:
        return str(ids)
    return f"{ids[:_ID_LIST_LIMIT]} and {len(ids) - _ID_LIST_LIMIT} more"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write via ``<path>.tmp`` + ``os.replace`` so no reader sees a partial file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_savez(path: Path, payload: dict) -> None:
    """``np.savez`` via a temp file + ``os.replace`` (see :func:`_atomic_write_text`)."""
    tmp = path.with_suffix(".npz.tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_base_map(tabpfn_dir: Path, fold: int, subject_ids: list[str]) -> np.ndarray:
    """The fold's deployed base predictions, aligned to ``subject_ids``.

    Reads ``tabpfn_outer_fold{fold}.npz`` (the ``compute_outer`` schema:
    ``val_subject_ids`` / ``y_tabpfn``) and reorders it onto the roster BY ID, so a map
    written in a different donor order still composes correctly.

    Raises
    ------
    ValueError
        If the map's donor set differs from ``subject_ids`` in either direction. A map
        short of a roster donor is the EXP-074 scored subset rather than the whole-model
        full roster, and defaulting the difference to NaN is exactly the silent failure
        the LOCO consumers carry; a map with donors the roster lacks means it was built
        for a different region or a different roster vintage.
    """
    path = Path(tabpfn_dir) / f"tabpfn_outer_fold{fold}.npz"
    with np.load(path, allow_pickle=True) as npz:
        base_by_id = {
            str(s): float(v) for s, v in zip(npz["val_subject_ids"], npz["y_tabpfn"])
        }
    missing = sorted(set(subject_ids) - set(base_by_id))
    extra = sorted(set(base_by_id) - set(subject_ids))
    if missing or extra:
        raise ValueError(
            f"base map {path} does not match the region roster: "
            f"{len(missing)} roster donor(s) absent from the map "
            f"({_format_ids(missing)}), {len(extra)} map donor(s) absent from the "
            f"roster ({_format_ids(extra)}). The whole-model base map must cover the "
            "FULL roster (run_base_transport --whole-model-base), not the "
            "finite-outcome scored subset."
        )
    return np.array([base_by_id[sid] for sid in subject_ids], dtype=np.float64)


def _fold_of(path: Path) -> int | None:
    """The fold index in ``predictions_fold{f}.npz``, or None if the name is not one.

    The glob that feeds this admits any suffix, so a hand-named neighbour like
    ``predictions_fold_old.npz`` must be skipped rather than crash the scan.
    """
    suffix = path.stem.removeprefix("predictions_fold")
    return int(suffix) if suffix.isdigit() else None


def assert_out_dir_free_for(out_dir: Path, provenance: dict, n_folds: int) -> None:
    """Refuse to write over an output tree a DIFFERENT run produced.

    Two independent collisions, neither of which the outputs themselves reveal:

    * a sidecar describing another ``region`` / ``base_bracket`` / ``tabpfn_dir``. Both
      base brackets are populated on disk for all 10 regions, so a light-bracket run
      pointed at a raw out-dir would overwrite the raw predictions AND the only record
      of which bracket produced them.
    * ``predictions_fold{f}.npz`` for ``f >= n_folds`` left by a longer earlier run.
      Those files carry the same roster and the same ``y_true`` as fresh ones, so no
      consumer can tell them apart; the builder would average stale folds into the
      residual that drives the counterfactual selection.

    A sidecar missing a key is not a conflict: it predates that key.
    """
    existing_path = out_dir / _PROVENANCE_NAME
    if existing_path.is_file():
        try:
            existing = json.loads(existing_path.read_text())
        except (OSError, ValueError):
            existing = None
        if isinstance(existing, dict):
            for key in _PROVENANCE_IDENTITY_KEYS:
                if key in existing and existing[key] != provenance[key]:
                    raise ValueError(
                        f"{out_dir} already holds output with {key}="
                        f"{existing[key]!r} and this run has {provenance[key]!r} "
                        f"({existing_path.name}); writing here would overwrite it and "
                        "the record of what produced it. Give this run its own "
                        "--out-dir."
                    )
    fold_of_name = {
        p.name: _fold_of(p) for p in out_dir.glob("predictions_fold*.npz")
    }
    stale = sorted(
        name
        for name, fold in fold_of_name.items()
        if fold is not None and fold >= n_folds
    )
    if stale:
        raise ValueError(
            f"{out_dir} holds {len(stale)} prediction file(s) beyond --n-folds "
            f"{n_folds} ({_format_ids(stale)}), left by a longer earlier run. They are "
            "indistinguishable from fresh output downstream and would be averaged into "
            "the residual. Remove them or use a fresh --out-dir."
        )


def _seaad_chunk_batches(
    args: argparse.Namespace, cfg, fold: int, splits: dict, cohort
) -> list[dict]:
    """The region roster as donor-chunk batches for THIS fold (encoder memory only).

    Mirrors the sibling attribution drivers: the FiLM ``age_mean`` / ``age_std`` come
    from the ROSMAP fold-train split (never a leaked SEA-AD statistic), and the roster is
    ``seaad_region_roster(cohort)`` split into CONTIGUOUS chunks, so the
    chunk-concatenated donor order is the roster order.
    """
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    age_mean, age_std = compute_age_stats_from_training(metadata_csv, train_ids)
    roster = seaad_region_roster(cohort)
    chunk_size = max(1, int(args.seaad_encoder_chunk))
    chunks = [roster[i : i + chunk_size] for i in range(0, len(roster), chunk_size)]
    return [
        build_seaad_region_batch(
            args.region, cohort, donors=chunk, age_mean=age_mean, age_std=age_std,
            pathology_mode=getattr(args, "pathology_mode", "composite"),
        )
        for chunk in chunks
    ]


def process_fold(
    args: argparse.Namespace,
    cfg,
    fold: int,
    device: torch.device,
    splits: dict,
    cohort,
    roster: list[str],
    base: np.ndarray,
    ckpt_path: Path,
) -> dict:
    """One fold's unoccluded composite prediction over the full region roster.

    ``base`` is the fold's base map already aligned to ``roster``, and ``ckpt_path`` is
    already resolved; ``main`` does both up front so a bad map or a missing checkpoint
    fails before any GPU work rather than after it.

    Returns ``{"subject_ids", "y_true", "y_pred"}`` with the two arrays in roster order.
    """
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    # Per-fold cfg copy: the ResDec lightning module __init__ requires cfg.data.fold so
    # its TabPFN residual base loads the correct fold's .npz.
    fold_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    OmegaConf.set_struct(fold_cfg, False)
    fold_cfg.data.fold = fold

    model, _dm, _val = load_fold_model_and_val_batches(
        fold_cfg, ckpt_path, args.splits_path, fold, device,
        assert_canonical_batching=True,
        collect_val_batches=False,
    )

    cpu_chunks = _seaad_chunk_batches(args, fold_cfg, fold, splits, cohort)
    chunk_batches = [move_batch_to_device(cb, device) for cb in cpu_chunks]

    # Checked BEFORE the forward: the donor order is fully determined by the batches, so
    # a misalignment that would compose base against the wrong rows costs nothing to
    # catch here and a whole fold of GPU time to catch afterwards.
    subject_ids = [str(s) for cb in chunk_batches for s in cb["subject_ids"]]
    if subject_ids != list(roster):
        raise ValueError(
            f"fold {fold}: the chunk-concatenated donor order is not the roster the "
            "base map was aligned to, so base + residual would compose mismatched "
            f"rows. Got {_format_ids(subject_ids)} against roster "
            f"{_format_ids(list(roster))}."
        )

    residual = np.asarray(
        deployed_residual_forward_chunked(model, chunk_batches), dtype=np.float64
    )
    y_true = np.concatenate(
        [
            cb["cognition"].detach().cpu().numpy().reshape(-1).astype(np.float64)
            for cb in chunk_batches
        ]
    )

    del model
    return {
        "subject_ids": subject_ids,
        "y_true": y_true,
        "y_pred": base + residual,
    }


def _write_fold(out_dir: Path, fold: int, result: dict) -> Path:
    path = out_dir / f"predictions_fold{fold}.npz"
    _atomic_savez(
        path,
        {
            "subject_ids": np.array(result["subject_ids"], dtype=object),
            "y_true": np.asarray(result["y_true"], dtype=np.float64),
            "y_pred": np.asarray(result["y_pred"], dtype=np.float64),
        },
    )
    return path


def build_provenance(
    args: argparse.Namespace,
    tabpfn_dir: Path,
    ckpt_per_fold: list[str],
    folds_written: int,
) -> dict:
    """What produced the npz files, ``tabpfn_dir`` and ``base_bracket`` above all.

    The npz keys are pinned to three, so this sidecar is the only record of which base
    bracket a given output tree came from. ``folds_written`` distinguishes a completed
    run from an interrupted one, since the sidecar is written before the fold loop.
    """
    return {
        "git_commit": git_sha(_WORKTREE_ROOT),
        "region": args.region,
        "base_bracket": args.base_bracket,
        "tabpfn_dir": str(tabpfn_dir),
        "n_folds": int(args.n_folds),
        "folds_written": int(folds_written),
        "seaad_encoder_chunk": int(args.seaad_encoder_chunk),
        "ckpt_per_fold": list(ckpt_per_fold),
    }


def _write_provenance(out_dir: Path, provenance: dict) -> Path:
    path = out_dir / _PROVENANCE_NAME
    _atomic_write_text(path, json.dumps(provenance, indent=2))
    return path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--config", type=Path,
        default=_WORKTREE_ROOT / "configs/resdec_mhe/canonical.yaml",
    )
    p.add_argument(
        "--pred-root", type=Path,
        default=_WORKTREE_ROOT / "outputs/canonical/p5_canonical_seed42",
    )
    p.add_argument("--splits-path", type=Path, default=_WORKTREE_ROOT / "outputs/splits.json")
    p.add_argument(
        "--metadata-path", type=Path, default=_WORKTREE_ROOT / "data/metadata_ROSMAP",
        help="Directory holding ROSMAP metadata.csv (REQUIRED: configs/default.yaml "
             "ships a placeholder). Feeds the model load and the SEA-AD fold-train age "
             "stats. Always ROSMAP.",
    )
    p.add_argument(
        "--precomputed-dir", type=Path, default=_WORKTREE_ROOT / "data/precomputed",
        help="ROSMAP PrecomputedDataset R*.pt cache (REQUIRED: config ships a "
             "placeholder). Feeds cfg.data.precomputed_dir.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to predict (e.g. DFC/MTG/MEC). Required.",
    )
    p.add_argument(
        "--base-bracket", choices=list(BASE_BRACKETS), default=BASE_BRACKET_RAW,
        help="BASE bracket arm (D30/D-open-1: 'raw' PRIMARY, 'light' the sensitivity "
             "arm). P13's raw / scale-align brackets scope the ENCODER inputs and are a "
             "different axis. This selects the default --tabpfn-dir and names the output "
             "arm: raw keeps the un-suffixed --out-dir and light gets its own "
             "subdirectory, so the two arms cannot collide by default.",
    )
    p.add_argument(
        "--tabpfn-dir", type=Path, default=None,
        help="Directory of the region's base map (tabpfn_outer_fold{f}.npz). Default: "
             "outputs/replication/seaad/whole_model/tabpfn_outer/<base-bracket>/"
             "<region>. Overriding this changes only WHERE the base map is read; the "
             "output arm still follows --base-bracket, and provenance.json records both "
             "so a mislabelled pairing is recoverable and re-running over it raises.",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None,
        help="Output dir, BEFORE the bracket arm is appended. Default: "
             "outputs/replication/seaad/whole_model/composite_predictions/<region>; "
             "--base-bracket light then appends /light.",
    )
    p.add_argument(
        "--pathology-mode", choices=["composite", "zeros"], default="composite",
        help="SEA-AD pathology input: the global-pathology mirror in the gpath slot "
             "(composite) or all three slots zero (zeros). A non-default mode requires "
             "an explicit --out-dir so it cannot land in the primary prediction tree.",
    )
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--seaad-encoder-chunk", type=int, default=20,
        help="Donor-chunk size for the SEA-AD encoder sub-batching. Bounds ONLY the "
             "encoder's peak memory (a large roster like MEC OOMs at full batch), NOT "
             "the result: the encoder is per-sample-independent and the NPT head still "
             "runs once over the full cohort.",
    )
    return p


def _resolve_out_dir(args: argparse.Namespace) -> Path:
    """``<base>/<region>`` for the raw arm, ``<base>/<region>/<bracket>`` otherwise.

    Mirrors the house rule (``brackets.bracket_out_dir``): the primary arm keeps the
    un-suffixed path and any other arm gets its own subdirectory, so a sensitivity run
    can never overwrite the primary result. That rule is reimplemented rather than
    imported because ``brackets`` validates the P13 encoder vocabulary, which has no
    ``light``.
    """
    base = Path(args.out_dir) if args.out_dir is not None else _DEFAULT_OUT_ROOT / args.region
    if args.base_bracket == BASE_BRACKET_RAW:
        return base
    return base / args.base_bracket


def main(args: argparse.Namespace) -> int:
    if args.region is None:
        raise ValueError(
            "--region is required (the SEA-AD region to predict, e.g. DFC/MTG/MEC); "
            "got --region=None."
        )
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    tabpfn_dir = (
        Path(args.tabpfn_dir) if args.tabpfn_dir is not None
        else _DEFAULT_TABPFN_ROOT / args.base_bracket / args.region
    )
    if getattr(args, "pathology_mode", "composite") != "composite" and args.out_dir is None:
        raise ValueError("--pathology-mode other than composite requires an explicit --out-dir")
    out_dir = _resolve_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    cfg = OmegaConf.merge(
        OmegaConf.load(_WORKTREE_ROOT / "configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.metadata_path = str(args.metadata_path)
    cfg.data.precomputed_dir = str(args.precomputed_dir)

    splits = load_splits(str(args.splits_path))
    # One cohort build for the whole sweep: SeaadCohort reads the donor xlsx workbooks
    # on first use, and the roster it serves is fold-independent.
    cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=args.region)
    roster = seaad_region_roster(cohort)
    # Everything cheap that can fail runs BEFORE the first checkpoint load: the base maps
    # (a short or foreign map), the checkpoints (a directory listing, so a missing fold-4
    # checkpoint need not surface after four folds of GPU time), and the output tree.
    n_folds = int(args.n_folds)
    base_by_fold = {
        fold: load_base_map(tabpfn_dir, fold, roster) for fold in range(n_folds)
    }
    ckpt_per_fold = [
        str(pick_max_r2_ckpt(Path(args.pred_root) / f"fold{fold}" / "checkpoints"))
        for fold in range(n_folds)
    ]
    provenance = build_provenance(args, tabpfn_dir, ckpt_per_fold, folds_written=0)
    mode_record = ({"pathology_mode": args.pathology_mode}
                   if getattr(args, "pathology_mode", "composite") != "composite" else {})
    provenance.update(mode_record)
    assert_out_dir_free_for(out_dir, provenance, n_folds)
    # Written BEFORE the loop: an interrupted run would otherwise leave predictions with
    # no record of the bracket that produced them, the exact loss this sidecar prevents.
    _write_provenance(out_dir, provenance)

    t_start = time.time()
    for fold in range(n_folds):
        result = process_fold(
            args, cfg, fold, device, splits, cohort, roster, base_by_fold[fold],
            Path(ckpt_per_fold[fold]),
        )
        path = _write_fold(out_dir, fold, result)
        _write_provenance(
            out_dir,
            {**build_provenance(args, tabpfn_dir, ckpt_per_fold, folds_written=fold + 1),
             **mode_record},
        )
        logger.info(
            "fold %d: wrote %s (%d donors, %d with a finite outcome)",
            fold, path, len(result["subject_ids"]),
            int(np.isfinite(result["y_true"]).sum()),
        )
    logger.info(
        "region %s: %d fold(s) over %d donors in %.1f min",
        args.region, n_folds, len(roster), (time.time() - t_start) / 60.0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
