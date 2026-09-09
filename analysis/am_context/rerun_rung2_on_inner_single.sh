#!/usr/bin/env bash
# One guarded command for the rung-2 re-run, to be issued when the inner-single key lands.
#
# WHY A GUARD AND NOT A CHECKLIST. This arm has already been launched once with the wrong argument,
# starting a two-hour CPU run that was meant to be four minutes, and the fix for that was to make
# the driver refuse to guess. The same applies here: the whole point of the re-run is that the key
# changed, so a run against the OLD key would be silent and worthless. This refuses unless the key
# on disk carries the inner-single spread signature, which is 25 fold-by-platform ratios inside
# 0.46 to 1.25 where refit runs 0.005 to 6.85.
set -eu
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$W/outputs/canonical"
KEY="$OUT/antemortem_stacked_key_per_fold.npz"
CARD="${1:?pass the card index to run on}"

"$W/py" - "$KEY" <<'PY'
import sys
import numpy as np
sys.path.insert(0, __import__("pathlib").Path(sys.argv[0]).resolve().parents[0].as_posix())
from scripts.resdec_mhe.resilience_ops.build_serum_fused_base import (
    column_spread_by_side, load_serum_signature, platform_mask, serum_block)
from src.data.splits import load_splits
s = load_serum_signature(sys.argv[1]); sp = load_splits("outputs/splits.json")
r = []
for f in range(5):
    tr, va = list(sp["folds"][f]["train"]), list(sp["folds"][f]["val"])
    tb, _ = serum_block(tr, s, f); vb, _ = serum_block(va, s, f)
    o = column_spread_by_side(tb, vb, platform_mask(tr, s, f), platform_mask(va, s, f), s)
    r += [c for k, v in o.items() if k != "_summary"
          for c in v["heldout_over_training_sd_per_column"] if c is not None]
print(f"key spread: min {min(r):.3f} max {max(r):.3f} median {np.median(r):.3f}")
if min(r) < 0.4 or max(r) > 2.0:
    raise SystemExit("REFUSED: this key still carries the refit spread signature. The re-run "
                     "exists because the construction changed; running it on the old key would "
                     "reproduce the table already on record and report it as a new one.")
print("key looks like inner-single; proceeding")
PY

cd "$W"
./py -u analysis/am_context/preflight_retrieval.py 206 "$KEY" _stacked_is
./py -u analysis/am_context/check_tie_exposure.py "$KEY" _stacked_is
bash analysis/am_context/run_retrieval_arms.sh 206 cuda \
  "antemortem random tissue antemortem-scrambled supervised-matched" 4 4 "$CARD" \
  _stacked_is "$KEY"
./py analysis/am_context/merge_fold_reports.py parts_k206_stacked_is_cuda
./py -u scripts/resdec_mhe/resilience_ops/score_serum_fused_arms.py \
  --serum-npz "$KEY" --deployed-dir "$W/data/canonical" --no-fused --no-shuffled \
  --full-context-dir "$OUT/am_context_full_card0_cuda/raw" \
  --full-context-cpu-dir "$OUT/am_context_full_cpu/raw" \
  --retrieval-am-dir "$OUT/am_context_antemortem_k206_stacked_is_cuda/raw" \
  --retrieval-random-dir "$OUT/am_context_random_k206_stacked_is_cuda/raw" \
  --retrieval-tissue-dir "$OUT/am_context_tissue_k206_stacked_is_cuda/raw" \
  --retrieval-matched-dir "$OUT/am_context_supervised_matched_k206_stacked_is_cuda/raw" \
  --retrieval-scrambled-key-dir "$OUT/am_context_antemortem_scrambled_k206_stacked_is_cuda/raw" \
  --report "$OUT/am_context_arms_scores_k206_stacked_is_cuda.json"
