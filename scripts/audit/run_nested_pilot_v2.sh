#!/usr/bin/env bash
# Nested early-stopping pilot, v2: build the TabPFN cache the nested splits need, then train and score.
#
# WHY v1 FAILED, AND IT WAS NOT THE GPU. The first pilot reached training and died in 30 seconds on
# BOTH seeds with an identical error:
#
#   KeyError: "Val subject 'R1292795' is missing from the TabPFN outer cache
#              (fold cache has 104 subjects)."
#
# The model uses a TabPFN residual base, and its cache holds one prediction per VALIDATION subject of
# the split it was built for. `data/canonical` was built against `outputs/splits.json`, so it holds the
# 104 CANONICAL val subjects. The nested design deliberately validates on a 62-donor INNER val carved
# out of the canonical TRAIN portion, and those 62 have no entry. Verified: nested fold-0 val has ZERO
# overlap with canonical val, is a strict subset of canonical train, and R1292795 is in the first and
# not the second. So the failure is a missing input, not a bug and not contention.
#
# THIS IS PARAMETER PLUMBING, NOT A CODE CHANGE. `compute_oof.py` and `compute_outer.py` both already
# take `--splits-path` and `--output-dir`, and `train.py` already takes `--tabpfn-oof-dir` and
# `--tabpfn-outer-dir`. Nothing needed rewriting; the nested arm simply never had its cache built.
#
# THE ONE DECISION MADE HERE, STATED RATHER THAN BURIED. `--top-k-dir` stays at `data/canonical`, so the
# nested arm consumes the SAME 2000 features as the canonical arm. The alternative, selecting features
# on the inner-train only, is cleaner in isolation and WRONG for this experiment: it would change the
# feature set AND the epoch selection at once, and the whole point is to vary selection alone. The
# canonical top-k was chosen on the canonical TRAIN set, which contains the inner-val donors but NOT the
# scored fold, so the SCORED donors remain untouched by it. If a reviewer wants the stricter version it
# is a second arm, not a replacement.
#
# THE PIPELINE, and why it is two different caches:
#   TRAIN   on outputs/splits_nested.json  with data/canonical_nested   (selection on the INNER val)
#   REINFER on outputs/splits.json         with data/canonical          (score the TRUE fold, full n)
# Using one cache for both would either leave the inner val unscored or score the true fold against
# predictions built from a split that saw it.
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

SEEDS="${SEEDS:-42 21}"
FOLD="${FOLD:-0}"
NESTED_SPLITS=outputs/splits_nested.json
CANON_SPLITS=outputs/splits.json
NESTED_CACHE=data/canonical_nested
CANON_CACHE=data/canonical
OUT=outputs/audit_nested_v2
LOG=.scratchpad/evidence
mkdir -p "$OUT" "$LOG" "$NESTED_CACHE"
say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "=== STEP 0: build the TabPFN cache for the NESTED splits ==="
# SKIP IF ALREADY BUILT. The builders write all five folds in one pass, so a second fold does not need
# a second build. The guard in STEP 0b still runs every time and is what actually protects the run:
# skipping the build is a time saving, skipping the CHECK would be the mistake.
if [ -f "$NESTED_CACHE/tabpfn_oof_fold4.npz" ] && [ -f "$NESTED_CACHE/tabpfn_outer_fold4.npz" ]; then
  say "cache already present for all 5 folds in $NESTED_CACHE; skipping the build (STEP 0b still verifies it)"
else
for stage in oof outer; do
  say "building $stage cache -> $NESTED_CACHE"
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/host/milan/tank/Joon/proj_ml_snrna \
  .venv/bin/python -u "scripts/resdec_mhe/tabpfn/compute_${stage}.py" \
      --splits-path "$NESTED_SPLITS" \
      --precomputed-dir data/precomputed \
      --top-k-dir "$CANON_CACHE" \
      --output-dir "$NESTED_CACHE" \
      > "$LOG/nested_cache_${stage}.log" 2>&1
  rc=$?
  say "$stage cache rc=$rc"
  [ "$rc" -ne 0 ] && { say "FATAL: $stage cache build failed, see $LOG/nested_cache_${stage}.log"; exit 1; }
done
fi

# GUARD THAT FAILS ON ITS OWN NAMED DEFECT. v1 died because the cache lacked the inner-val subjects.
# Checking that the NEW cache contains them is the one check that would have caught v1 before it ran,
# so it runs before any training here. Comparing counts alone would not do: a cache with the right
# NUMBER of subjects but the wrong ones would pass. This compares the SUBJECT IDS.
say "=== STEP 0b: does the new cache actually cover the inner-val donors? ==="
.venv/bin/python - "$NESTED_SPLITS" "$NESTED_CACHE" "$FOLD" <<'PY'
import json, sys
import numpy as np
splits, cache, fold = sys.argv[1], sys.argv[2], int(sys.argv[3])
want = {str(s) for s in json.load(open(splits))["folds"][fold]["val"]}
z = np.load(f"{cache}/tabpfn_outer_fold{fold}.npz", allow_pickle=True)
have = {str(s) for s in z["val_subject_ids"]}
missing = want - have
print(f"  inner-val donors: {len(want)}; in the new outer cache: {len(want & have)}; missing: {len(missing)}")
if missing:
    raise SystemExit(f"  FATAL: {len(missing)} inner-val donors absent (e.g. {sorted(missing)[:3]}). "
                     "This is exactly the v1 failure; do not train.")
print("  cache covers every inner-val donor")
PY
[ $? -ne 0 ] && { say "FATAL: the nested cache does not cover the inner val"; exit 1; }

for SEED in $SEEDS; do
  say "=== seed $SEED fold $FOLD : TRAIN on nested splits (selection on the INNER val) ==="
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/host/milan/tank/Joon/proj_ml_snrna \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
  .venv/bin/python -u scripts/resdec_mhe/training/train.py \
      --config configs/resdec_mhe/canonical.yaml \
      --fold "$FOLD" --seed "$SEED" \
      --splits-path "$NESTED_SPLITS" \
      --tabpfn-oof-dir "$NESTED_CACHE" --tabpfn-outer-dir "$NESTED_CACHE" \
      --metadata-path data/metadata_ROSMAP \
      --precomputed-dir data/precomputed \
      --output-dir "$OUT/seed$SEED" \
      > "$LOG/nestedv2_s${SEED}_f${FOLD}_train.log" 2>&1
  rc=$?; say "seed $SEED train rc=$rc"
  if [ "$rc" -ne 0 ]; then
    say "TRAIN FAILED for seed $SEED. Last error:"
    grep -E 'Error|error:|Exception|raise ' "$LOG/nestedv2_s${SEED}_f${FOLD}_train.log" | tail -3
    continue
  fi

  ck=$(ls -1 "$OUT/seed$SEED/fold$FOLD/checkpoints/" 2>/dev/null | grep -v last | head -1)
  say "seed $SEED selected checkpoint: ${ck:-NONE}  (its name carries the INNER-val R2, not the scored one)"

  say "=== seed $SEED : REINFER against the CANONICAL splits, full n, donors selection never saw ==="
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/host/milan/tank/Joon/proj_ml_snrna \
  .venv/bin/python -u scripts/resdec_mhe/training/reinfer_best_ckpt.py \
      --config configs/resdec_mhe/canonical.yaml \
      --fold "$FOLD" \
      --splits-path "$CANON_SPLITS" \
      --tabpfn-oof-dir "$CANON_CACHE" --tabpfn-outer-dir "$CANON_CACHE" \
      --metadata-path data/metadata_ROSMAP \
      --precomputed-dir data/precomputed \
      --output-dir "$OUT/seed$SEED" \
      > "$LOG/nestedv2_s${SEED}_f${FOLD}_reinfer.log" 2>&1
  rc=$?; say "seed $SEED reinfer rc=$rc"
  [ "$rc" -ne 0 ] && grep -E 'Error|error:|Exception' "$LOG/nestedv2_s${SEED}_f${FOLD}_reinfer.log" | tail -3
done

say "=== RESULT: nested-selection R2 on the TRUE fold, fold-matched against TabPFN ==="
# COMPARATORS ARE READ PER FOLD FROM ARTIFACTS, not hardcoded. The first version of this block carried
# fold 0's 0.4824/0.4364 as literals, which are wrong for folds 1-4 and are the exact hardcoded-literal
# pattern the 2026-08-19 audit was called to remove.
.venv/bin/python - "$OUT" "$FOLD" "$CANON_CACHE" $SEEDS <<'PY'
import sys, numpy as np
from pathlib import Path
out, fold, cache = sys.argv[1], int(sys.argv[2]), sys.argv[3]
seeds = [int(s) for s in sys.argv[4:]]
def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
z = np.load(f"{cache}/tabpfn_outer_fold{fold}.npz", allow_pickle=True)
tab = r2(z["y_true"], z["y_tabpfn"])
tab_ids = {str(s) for s in z["val_subject_ids"]}
vals = []
for s in seeds:
    f = Path(out) / f"seed{s}" / f"fold{fold}" / "val_predictions_best.npz"
    if not f.exists():
        print(f"  seed {s}: no scored prediction produced"); continue
    m = np.load(f, allow_pickle=True)
    ids = {str(x) for x in m["subject_ids"]}
    same = "same donors" if ids == tab_ids else f"DONOR MISMATCH ({len(ids ^ tab_ids)} differ)"
    vals.append(float(m["r2"]))
    print(f"  fold {fold} seed {s}: nested {float(m['r2']):+.6f}  n={len(m['targets'])}  ({same})")
if vals:
    mean = float(np.mean(vals))
    extra = f" | seed spread {abs(vals[0]-vals[1]):.6f}" if len(vals) == 2 else ""
    print(f"  fold {fold} MEAN nested {mean:+.6f} | TabPFN {tab:+.6f} | margin {mean-tab:+.6f}" + extra)
PY
say "DONE"
