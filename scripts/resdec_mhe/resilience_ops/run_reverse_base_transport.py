"""SEA-AD as the context, ROSMAP as the query: the direction that bounds overfitting.

THE ASK, from a committee member. Train on ROSMAP and test on SEA-AD, and the REVERSE. The forward
direction exists and reaches Spearman 0.4602 on 77 SEA-AD DFC donors with a zero-shot R2 of
-2.4808, so ranks transport and absolute scale does not. Only the forward direction can be
explained by a signal that is real; a signal peculiar to ROSMAP would also transport forward,
because the model was fitted there. **The reverse is the direction that separates them.**

WHAT IS SWAPPED AND WHAT IS HELD. `run_base_transport.py` is a context-and-query design with ROSMAP
hardwired as the context. Here the context is SEA-AD DFC and the query is ROSMAP. **The feature
space is held FIXED at the deployed fold-0 top-2000 of feature set A**, deliberately: selecting a
new top-k on SEA-AD would make any asymmetry a statement about feature selection rather than about
the cohorts. Only the direction changes.

WHAT EACH SIDE PREDICTS. The forward arm's context target is `cogn_global` and its query outcome is
the SEA-AD `harmonized_composite`, so this is cognition to cognition, not residual to residual. The
reverse keeps that: SEA-AD `harmonized_composite` as the context label, ROSMAP `cogn_global` as the
query outcome.

THE NEGATIVE CONTROL IS THE CONTEXT SCRAMBLE, the same one the forward arm uses: shuffle the
context labels, refit, and the transported prediction must fall to chance. A permutation null over
many such scrambles gives the reference the point estimate is read against.

WHAT THIS CANNOT DO. It does not train the encoder on SEA-AD. 2,625,469 distinct parameters on 80
donors is not a sound estimate at any compute budget, and that is a property of the sample size
rather than a scoping decision. This bounds overfitting for the tabular base, which carries most of
the deployed accuracy.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/run_reverse_base_transport.py --n-perm 0
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.run_base_transport import (  # noqa: E402
    build_seaad_query,
)
from scripts.resdec_mhe.tabpfn._helpers import (  # noqa: E402
    filter_usable_subjects, resolve_tabpfn_cache_dir, top_k_filename,
)
from scripts.resdec_mhe.tabpfn.compute_oof import load_validated_top_k  # noqa: E402
from src.analysis.replication.base_transport import (  # noqa: E402
    select_top_k, transport_one_fold,
)
from src.data.feature_loaders import load_flat_features, load_targets  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

SEAAD_CONFIG = "configs/cohorts/seaad.yaml"
OUT = _ROOT / "outputs/replication/seaad/reverse_base_transport.json"
FEATURE_SET, TOP_K, FOLD = "A", 2000, 0
# raw is the forward arm's PRIMARY bracket; seed and device match its defaults.
BRACKET, SEED, DEVICE = "raw", 42, "cuda"
TABPFN_CACHE = "/host/milan/tank/Joon/__external_programs/tabpfn"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("reverse_transport")


def fit_predict(X_ctx: np.ndarray, y_ctx: np.ndarray, X_q: np.ndarray) -> np.ndarray:
    """The deployed transport call, so the bracket, the seed, the model version and the
    ignore_pretraining_limits setting are the forward arm's rather than re-chosen here."""
    mean, _sigma = transport_one_fold(X_ctx, y_ctx, X_q, seed=SEED, bracket=BRACKET,
                                      device=DEVICE)
    return np.asarray(mean).reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=0,
                    help="context-scramble draws per direction; 0 gives point estimates only")
    args = ap.parse_args()
    resolve_tabpfn_cache_dir(default=TABPFN_CACHE)
    t0 = time.time()

    # --- SEA-AD side, the reverse CONTEXT and the forward QUERY ---
    Xs_full, seaad_ids, ys = build_seaad_query(
        SEAAD_CONFIG, "DFC", "harmonized_composite", root=_ROOT, scored_only=True)
    Xs_full = np.asarray(Xs_full, dtype=np.float32)

    # --- ROSMAP side, the reverse QUERY and the forward CONTEXT ---
    splits = load_splits(str(_ROOT / "outputs/splits.json"))
    all_ids = sorted({s for f in splits["folds"] for s in list(f["train"]) + list(f["val"])})
    feats = load_flat_features(_ROOT / "data/precomputed", all_ids)
    targs = load_targets(_ROOT / "data/metadata_ROSMAP/metadata.csv", all_ids,
                         target_col="cogn_global")
    kept, _a, _b = filter_usable_subjects(all_ids, feats, targs)
    Xr_full = np.stack([feats[s] for s in kept]).astype(np.float32)
    yr = np.array([targs[s] for s in kept], dtype=np.float32)

    # The two cohorts must present the SAME flat width before a shared top-k can mean anything.
    if Xs_full.shape[1] != Xr_full.shape[1]:
        raise RuntimeError(f"flat width differs: SEA-AD {Xs_full.shape[1]} against ROSMAP "
                           f"{Xr_full.shape[1]}; a shared top-k index is not defined")
    idx = np.asarray(load_validated_top_k(
        top_k_filename(_ROOT / "data" / "canonical", TOP_K, FOLD, FEATURE_SET),
        Xr_full.shape[1], FEATURE_SET))
    Xs, Xr = select_top_k(Xs_full, idx), select_top_k(Xr_full, idx)
    log.info("SEA-AD DFC: %d scored donors; ROSMAP: %d usable donors; flat width %d, "
             "%d after the SHARED top-k",
             len(seaad_ids), len(kept), Xr_full.shape[1], Xr.shape[1])

    train_ids = list(splits["folds"][FOLD]["train"])
    tr_kept = [s for s in kept if s in set(train_ids)]
    pos = {s: i for i, s in enumerate(kept)}
    Xr_tr = Xr[[pos[s] for s in tr_kept]]
    yr_tr = yr[[pos[s] for s in tr_kept]]

    arms = {}
    log.info("REVERSE: SEA-AD context (%d) -> ROSMAP query (%d)", len(seaad_ids), len(kept))
    rev = fit_predict(Xs, ys.astype(np.float32), Xr)
    arms["reverse_seaad_context_rosmap_query"] = {
        "n_context": len(seaad_ids), "n_query": len(kept),
        "spearman": round(float(stats.spearmanr(rev, yr).statistic), 4),
        "pearson": round(float(stats.pearsonr(rev, yr).statistic), 4),
        "zero_shot_r2": round(float(1 - ((yr - rev) ** 2).sum()
                                    / ((yr - yr.mean()) ** 2).sum()), 4)}
    log.info("  spearman %.4f", arms["reverse_seaad_context_rosmap_query"]["spearman"])

    log.info("FORWARD, single fold %d for a matched comparison: ROSMAP context (%d) -> SEA-AD (%d)",
             FOLD, len(tr_kept), len(seaad_ids))
    fwd = fit_predict(Xr_tr, yr_tr, Xs)
    arms["forward_rosmap_context_seaad_query_fold0"] = {
        "n_context": len(tr_kept), "n_query": len(seaad_ids),
        "spearman": round(float(stats.spearmanr(fwd, ys).statistic), 4),
        "pearson": round(float(stats.pearsonr(fwd, ys).statistic), 4),
        "zero_shot_r2": round(float(1 - ((ys - fwd) ** 2).sum()
                                    / ((ys - ys.mean()) ** 2).sum()), 4),
        "note": "the deployed forward arm ensembles five folds and reports Spearman 0.4602; this "
                "is fold 0 alone, so that the two directions differ ONLY in direction"}
    log.info("  spearman %.4f", arms["forward_rosmap_context_seaad_query_fold0"]["spearman"])

    if args.n_perm > 0:
        rng = np.random.default_rng(42)
        for label, (Xc, yc, Xq, yq) in {
            "reverse_seaad_context_rosmap_query": (Xs, ys.astype(np.float32), Xr, yr),
            "forward_rosmap_context_seaad_query_fold0": (Xr_tr, yr_tr, Xs, ys),
        }.items():
            draws = np.empty(args.n_perm)
            for i in range(args.n_perm):
                p = fit_predict(Xc, rng.permutation(yc), Xq)
                draws[i] = float(stats.spearmanr(p, yq).statistic)
                log.info("  %s scramble %d/%d: %+.4f", label, i + 1, args.n_perm, draws[i])
            obs = arms[label]["spearman"]
            arms[label]["context_scramble_null"] = {
                "n_perm": args.n_perm,
                "mean": round(float(draws.mean()), 4), "sd": round(float(draws.std()), 4),
                "p_two_sided": round(float((np.sum(np.abs(draws) >= abs(obs)) + 1)
                                           / (args.n_perm + 1)), 5)}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether the snRNA-to-cognition signal transports from SEA-AD to ROSMAP as well "
                    "as it transports from ROSMAP to SEA-AD. Only the reverse separates a real "
                    "signal from one peculiar to the cohort the model was fitted on.",
        "held_fixed": f"the deployed fold-{FOLD} top-{TOP_K} of feature set {FEATURE_SET}, so any "
                      "asymmetry is about the cohorts and not about feature selection",
        "labels": "cognition to cognition, matching the forward arm: ROSMAP cogn_global and SEA-AD "
                  "harmonized_composite",
        "not_attempted": "training the encoder on SEA-AD. 2,625,469 distinct parameters on 80 "
                         "donors is not a sound estimate at any compute budget; that is the sample "
                         "size, not a scoping decision.",
        "arms": arms,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    log.info("[WROTE] %s", OUT.relative_to(_ROOT))


if __name__ == "__main__":
    main()
