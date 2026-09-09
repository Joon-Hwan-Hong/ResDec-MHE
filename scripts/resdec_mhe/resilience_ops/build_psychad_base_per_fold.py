"""Transport the ROSMAP base to PsychAD once per fold, in the schema the full-stack driver reads.

WHY PER FOLD. `run_psychad_transport.py` answers a base-only question and uses fold 0's context, which
is right for what it asks. A FULL-STACK composite is `base_f + encoder_residual_f`, so each fold's
encoder output has to meet THAT fold's base or the two halves come from different training donors.
The existing artifact carries one vector; this writes five.

NOTHING IS RE-IMPLEMENTED. `build_inputs(fold=f)` and `transport_one_fold` are imported from the
point-estimate producer, so the context, the query, the feature masks and the transport call are the
same objects it uses. The fold was two module constants there, the residual cache path and the top-k
filename, and every per-fold input they name is already on disk for folds 0 to 4.

THE OUTPUT IS THE `compute_outer` SCHEMA, which is what `run_fullstack_transport.py` expects from a
`--base-dir`: `val_subject_ids`, `y_true`, `y_tabpfn`, `sigma_tabpfn`, `train_n`. TabPFN's per-donor
spread is not returned by `transport_one_fold`'s first output, so `sigma_tabpfn` is written as NaN
rather than as a zero: the full-stack driver folds it into an ensemble spread, and a zero would
silently claim certainty this transport never measured.

THE TARGET PAIRING IS RESIDUAL TO RESIDUAL, the primary of the two the point estimate reports,
because the deployed encoder predicts a pathology-adjusted residual and the composite has to be on
one scale. PsychAD's residual is negated upstream so higher means more resilient, matching ROSMAP.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/build_psychad_base_per_fold.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.run_psychad_transport import (  # noqa: E402
    BRACKET, DEVICE, SEED, build_inputs,
)
from src.analysis.replication.base_transport import select_top_k, transport_one_fold  # noqa: E402

OUT_DIR = _ROOT / "outputs/replication/psychad/efficacy_transport/base/raw"
REPORT = _ROOT / "outputs/canonical/psychad_base_per_fold.json"
VARIANT = "primary_drop_unmeasured"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--report", type=Path, default=REPORT)
    args = ap.parse_args()
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for fold in args.folds:
        inp = build_inputs(fold=fold)
        sel = inp["idx"][inp["variants"][VARIANT]]
        Xc, Xq = select_top_k(inp["Xr"], sel), select_top_k(inp["Xq_full"], sel)
        if not np.isfinite(Xq).all():
            raise RuntimeError(f"fold {fold}: the query holds non-finite values after masking")
        ctx = inp["has_res"]
        pred = np.asarray(transport_one_fold(
            Xc[ctx], inp["res"][ctx].astype(np.float32), Xq,
            seed=SEED, bracket=BRACKET, device=DEVICE)[0]).reshape(-1)
        y_true = inp["meta"]["residual"].to_numpy(float)
        out = args.out_dir / f"tabpfn_outer_fold{fold}.npz"
        np.savez(
            out,
            val_subject_ids=np.array([str(s) for s in inp["pids"]], dtype=object),
            y_true=y_true.astype(np.float32),
            y_tabpfn=pred.astype(np.float32),
            # NaN, not zero: this transport returns no per-donor spread, and a zero would assert a
            # certainty it never measured into the driver's ensemble-sigma term.
            sigma_tabpfn=np.full(pred.shape, np.nan, dtype=np.float32),
            train_n=np.int64(int(ctx.sum())),
        )
        from scipy import stats
        rho = float(stats.spearmanr(pred, y_true).statistic)
        rows.append({"fold": fold, "n_context": int(ctx.sum()), "n_query": int(len(pred)),
                     "n_features": int(Xc.shape[1]), "spearman": round(rho, 4),
                     "path": str(out.relative_to(_ROOT))})
        print(f"  fold {fold}: context {int(ctx.sum())}, query {len(pred)}, "
              f"{Xc.shape[1]} features, Spearman {rho:+.4f}", flush=True)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "what": "the ROSMAP-to-PsychAD base transport, once per fold, in the compute_outer schema "
                "the full-stack driver reads from a --base-dir",
        "why_per_fold": "a full-stack composite pairs each fold's encoder residual with THAT fold's "
                        "base; the published psychad_transport.json carries fold 0 only",
        "pairing": "residual to residual, the primary; PsychAD's residual is negated upstream so "
                   "higher means more resilient, matching ROSMAP's orientation",
        "sigma_is_nan_not_zero": "transport_one_fold returns no per-donor spread and a zero would "
                                 "assert certainty into the driver's ensemble-sigma term",
        "variant": VARIANT,
        "folds": rows,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    print(f"\n[WROTE] {len(rows)} per-fold base files under {args.out_dir.relative_to(_ROOT)}")
    print(f"[WROTE] {args.report.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
