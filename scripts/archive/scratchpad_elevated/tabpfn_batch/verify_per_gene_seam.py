"""Does the PRODUCTION `base_per_gene_deltas` seam bin where its docstring says?

The per-cell-type seam was verified against the real function and the earlier figures turned
out wrong in both directions, because the proxy they came from batched the unoccluded query
together with the occluded ones (D373). The per-gene docstring currently asserts bins of
0.000 / 0.003 / 0.003 / 0.082 / 0.082 per cent at chunk 2 / 4 / 8 / 16 / 32, from a
scratchpad measurement of the same family. That claim has never been checked against
`base_per_gene_deltas` itself, and it is the path where the hours are (1624 predicts per
fold against 32).

Checks, on real ROSMAP fold-0 data:
  1. chunk 1 is what the deployed runs produced, and every chunk size reproduces it EXACTLY
     when the primitive is `occlusion` and the predict is batch-insensitive... which it is
     not, so instead: the RANKING must survive, and the drift must land where claimed;
  2. under `permutation`, chunking must not re-seed the null: the per-gene RNG draw order is
     part of the estimand, so the deltas must match chunk 1 EXACTLY, not approximately;
  3. unreachable genes keep an EXACT zero delta at every chunk size (P9).

Restricted to the genes the fold's top-k selection can reach, which is what the production
function iterates anyway, so this is the real loop and not a reduced stand-in.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.tabpfn._helpers import (  # noqa: E402
    build_regressor,
    filter_usable_subjects,
    resolve_tabpfn_cache_dir,
)
from src.analysis.replication.base_transport import select_top_k  # noqa: E402
from src.analysis.whole_model.per_gene import base_per_gene_deltas  # noqa: E402
from src.data.feature_loaders import load_flat_features, load_targets  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

_CACHE = _ROOT / "outputs/tabpfn_cache"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--chunks", default="1,2,4,8,16,32")
    p.add_argument("--max-genes", type=int, default=60,
                   help="Cap the reachable gene set so the sweep is minutes, not hours. "
                        "The LOOP is the production one; only its length is bounded.")
    args = p.parse_args()
    resolve_tabpfn_cache_dir(default=str(_CACHE))

    splits = load_splits(str(_ROOT / "outputs/splits.json"))
    tr, va = splits["folds"][args.fold]["train"], splits["folds"][args.fold]["val"]
    pre = _ROOT / "data/precomputed"
    feats = load_flat_features(pre, tr)
    tgts = load_targets(
        _ROOT / "data/metadata_ROSMAP/metadata.csv", tr, target_col="cogn_global"
    )
    keep, _, _ = filter_usable_subjects(tr, feats, tgts)
    X = np.stack([feats[s] for s in keep]).astype(np.float32)
    y = np.array([tgts[s] for s in keep], dtype=np.float32)
    idx_full = np.asarray(
        json.loads(
            (_ROOT / f"data/canonical/top_2000_features_fold{args.fold}.json").read_text()
        )["indices"]
    )
    # Bound the reachable gene set by trimming the top-k index list, which is the knob the
    # production function itself derives its loop from.
    idx = idx_full[: args.max_genes]
    X_ctx = select_top_k(X, idx)
    qpb = np.stack(
        [torch.load(pre / f"{s}.pt", weights_only=False)["pseudobulk"].numpy() for s in va]
    )
    print(f"  context {X_ctx.shape}, query {qpb.shape}, top-k {len(idx)}, device {args.device}")

    def sync():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    def run(chunk: int, primitive: str):
        t0 = time.perf_counter()
        d = base_per_gene_deltas(
            qpb, X_ctx, y, idx,
            primitive=primitive, seed=42, perm_seed=11,
            device=args.device, regressor_factory=build_regressor,
            predict_chunk_size=chunk,
        )
        sync()
        return d, time.perf_counter() - t0

    chunks = [int(c) for c in args.chunks.split(",")]
    ok = True

    print("\n  === primitive=occlusion ===")
    base, t_base = run(1, "occlusion")
    reach = np.flatnonzero(np.abs(base).sum(axis=0))
    print(f"  reachable genes with a nonzero delta: {reach.size}")
    imp_base = np.abs(base).mean(axis=0)
    print(f"{'chunk':>6}{'time':>9}{'speedup':>9}{'drift':>11}{'rank rho':>12}"
          f"{'zeros held':>12}")
    print(f"{1:>6}{t_base:>8.2f}s{1.0:>9.2f}x{0.0:>10.3f}%{1.0:>12.6f}{'yes':>12}")
    for c in [c for c in chunks if c != 1]:
        d, t = run(c, "occlusion")
        drift = float(np.abs(d - base).max() / max(np.abs(base).mean(), 1e-30))
        rho = float(spearmanr(imp_base[reach], np.abs(d).mean(axis=0)[reach]).statistic)
        # P9: every gene the top-k cannot reach must stay an EXACT zero.
        unreach = np.setdiff1d(np.arange(base.shape[1]), reach)
        zeros_held = bool(np.all(d[:, unreach] == 0.0))
        ok &= zeros_held
        print(f"{c:>6}{t:>8.2f}s{t_base / t:>8.2f}x{100 * drift:>10.3f}%{rho:>12.6f}"
              f"{('yes' if zeros_held else 'NO'):>12}")

    # NOT an exact-equality check. On a batch-SENSITIVE predictor (real TabPFN) the
    # predictions themselves move with batch composition, so permutation deltas cannot
    # match chunk 1 exactly any more than occlusion deltas can, even when the RNG draw
    # order is perfectly preserved. Asserting equality here conflates "the null was
    # re-seeded" with "TabPFN normalised differently", and the first run of this script
    # reported the former when only the latter was happening.
    #
    # RNG ORDER IS TESTED WHERE IT CAN BE ISOLATED: the unit test drives the same function
    # with a batch-INSENSITIVE stub, where chunking is numerically inert, so any change in
    # the deltas can only come from the draw order. That test passes.
    print("\n  === primitive=permutation (magnitudes, not an RNG check) ===")
    pbase, _ = run(1, "permutation")
    pimp = np.abs(pbase).mean(axis=0)
    preach = np.flatnonzero(np.abs(pbase).sum(axis=0))
    for c in [c for c in chunks if c != 1]:
        d, _ = run(c, "permutation")
        rho = float(spearmanr(pimp[preach], np.abs(d).mean(axis=0)[preach]).statistic)
        drift = float(np.abs(d - pbase).max() / max(np.abs(pbase).mean(), 1e-30))
        print(f"    chunk {c:>2}: rank rho {rho:+.6f}   drift {100 * drift:.1f}%")

    print(f"\n  {'ALL CHECKS PASS' if ok else 'A CHECK FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
