#!/usr/bin/env bash
# Nested early stopping for a RESIDUAL variant (gpath_only, multi_axis, copath_all, copath_axis_tdp_st4).
#
# WHY THIS IS A SEPARATE SCRIPT FROM THE CANONICAL ONE. The canonical arm's residual base is a single
# TabPFN cache. A residual variant's base is a STACKED cache built from a variant TabPFN cache plus a
# variant RF cache, all three keyed to the split they were built for. So the nested arm needs three
# builds, not one, and pointing training at `data/canonical_nested` would silently give it the wrong
# base entirely.
#
# THE RESIDUAL TARGET IS REUSED, NOT REFIT, AND THAT IS THE SAME DECISION AS THE TOP-K. The per-fold
# residual target was fit by OLS on the CANONICAL train subjects. Refitting it on the inner-train (350
# instead of 412) would give the nested arm a DIFFERENT TARGET to predict, so the comparison would vary
# the target AND the epoch selection at once and could not isolate either. Reusing it means the target
# for the inner-val donors was fit using those donors, which is a leak into the SELECTION set and NOT
# into the scored fold: the scored fold's own target excludes it by construction. Since the experiment
# exists to measure what epoch selection alone costs, one variable is what it must vary.
#
# THE PIPELINE:
#   caches  on outputs/splits_nested.json -> <variant>/nested_{tabpfn,rf,stacked}_cache
#   TRAIN   on outputs/splits_nested.json  with the NESTED stacked cache   (selection on the INNER val)
#   REINFER on outputs/splits.json         with the CANONICAL stacked cache (score the TRUE fold)
set -uo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna

VARIANT="${VARIANT:?set VARIANT, e.g. gpath_only}"
SEEDS="${SEEDS:-42 21}"
GPU="${GPU:-0}"          # which card to place this variant on; two variants can run at once
FOLDS="${FOLDS:-0}"
# A variant on a DERIVED cohort (the 468-donor decline target) passes its own pair, e.g.
# outputs/splits_slope468_nested.json and outputs/splits_slope468.json; the defaults are the
# 516-donor pair every earlier run used.
NESTED_SPLITS="${NESTED_SPLITS:-outputs/splits_nested.json}"
CANON_SPLITS="${CANON_SPLITS:-outputs/splits.json}"
VDIR="outputs/canonical/cogn_residual/$VARIANT"
RESID_CACHE="$VDIR/cache"                  # canonical residual target, deliberately reused
NT="$VDIR/nested_tabpfn_cache"
NR="$VDIR/nested_rf_cache"
NS="$VDIR/nested_stacked_cache"
CS="$VDIR/stacked_cache"                   # canonical stacked cache, for the reinfer
CFG="configs/resdec_mhe/cogn_residual/${VARIANT}.yaml"
OUT="${OUT:-outputs/audit_nested_variants/$VARIANT}"
LOG="${LOG:-.scratchpad/evidence}"
# CACHE_ONLY=1 builds and guards the nested caches, then exits, so two seed lanes can then train
# on separate cards without racing on the build.
CACHE_ONLY="${CACHE_ONLY:-0}"
mkdir -p "$OUT" "$LOG" "$NT" "$NR" "$NS"
say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

for p in "$CFG" "$RESID_CACHE" "$CS" "$NESTED_SPLITS"; do
  [ -e "$p" ] || { say "FATAL: missing $p"; exit 1; }
done
say "variant=$VARIANT folds=[$FOLDS] seeds=[$SEEDS]"

FOLDARG=$(echo "$FOLDS" | tr ' ' '\n' | sort -u | tr '\n' ' ')

# the stacked cache writes tabpfn_outer_fold{F}.npz, verified against the canonical dir
if [ -f "$NS/tabpfn_outer_fold$(echo $FOLDARG | awk '{print $1}').npz" ]; then
  say "nested stacked cache already present; skipping the three builds (the guard below still runs)"
else
  say "=== building the three NESTED caches for $VARIANT ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. .venv/bin/python -u \
    scripts/resdec_mhe/cogn_residual/build_tabpfn_cache_cogn_residual.py \
      --variant-name "$VARIANT" --residual-cache-dir "$RESID_CACHE" --out-dir "$NT" \
      --splits-path "$NESTED_SPLITS" --precomputed-dir data/precomputed \
      --top-k-dir data/canonical --folds $FOLDARG \
      > "$LOG/nestedvar_${VARIANT}_tabpfn.log" 2>&1
  rc=$?; say "  variant tabpfn cache rc=$rc"
  [ "$rc" -ne 0 ] && { say "FATAL: see $LOG/nestedvar_${VARIANT}_tabpfn.log"; tail -5 "$LOG/nestedvar_${VARIANT}_tabpfn.log"; exit 1; }

  PYTHONPATH=. .venv/bin/python -u \
    scripts/resdec_mhe/cogn_residual/build_rf_cache_cogn_residual.py \
      --residual-cache-dir "$RESID_CACHE" --out-dir "$NR" \
      --splits-path "$NESTED_SPLITS" --precomputed-dir data/precomputed \
      --top-k-dir data/canonical --folds $FOLDARG \
      > "$LOG/nestedvar_${VARIANT}_rf.log" 2>&1
  rc=$?; say "  variant rf cache rc=$rc"
  [ "$rc" -ne 0 ] && { say "FATAL: see $LOG/nestedvar_${VARIANT}_rf.log"; tail -5 "$LOG/nestedvar_${VARIANT}_rf.log"; exit 1; }

  PYTHONPATH=. .venv/bin/python -u \
    scripts/resdec_mhe/cogn_residual/build_stacked_cache_cogn_residual.py \
      --tabpfn-cache-dir "$NT" --rf-cache-dir "$NR" --out-dir "$NS" --folds $FOLDARG \
      > "$LOG/nestedvar_${VARIANT}_stacked.log" 2>&1
  rc=$?; say "  stacked cache rc=$rc"
  [ "$rc" -ne 0 ] && { say "FATAL: see $LOG/nestedvar_${VARIANT}_stacked.log"; tail -5 "$LOG/nestedvar_${VARIANT}_stacked.log"; exit 1; }
fi

# THE GUARD THAT FAILS ON THE DEFECT THAT KILLED THE CANONICAL v1: a cache that does not cover the
# INNER-val donors. Compared by SUBJECT ID, because a cache holding the right COUNT of the wrong
# subjects would pass a count check.
for F in $FOLDARG; do
  say "=== guard: does the nested stacked cache cover fold $F's inner val? ==="
  .venv/bin/python - "$NESTED_SPLITS" "$NS" "$F" <<'GUARD'
import json, sys, glob
import numpy as np
splits, cache, fold = sys.argv[1], sys.argv[2], int(sys.argv[3])
want = {str(s) for s in json.load(open(splits))["folds"][fold]["val"]}
cands = sorted(glob.glob(f"{cache}/*outer*fold{fold}*.npz"))
if not cands:
    raise SystemExit(f"  FATAL: no outer cache file for fold {fold} in {cache}")
z = np.load(cands[0], allow_pickle=True)
key = next((k for k in ("val_subject_ids", "subject_ids") if k in z), None)
if key is None:
    raise SystemExit(f"  FATAL: {cands[0]} has no subject-id array; keys={list(z.keys())}")
have = {str(s) for s in z[key]}
missing = want - have
print(f"  fold {fold}: inner-val {len(want)}, covered {len(want & have)}, missing {len(missing)} "
      f"[{cands[0].split('/')[-1]}]")
if missing:
    raise SystemExit(f"  FATAL: {len(missing)} inner-val donors absent (e.g. {sorted(missing)[:3]})")
GUARD
  [ $? -ne 0 ] && { say "FATAL: nested stacked cache does not cover fold $F's inner val"; exit 1; }
done
if [ "$CACHE_ONLY" = 1 ]; then say "CACHE_ONLY: nested caches built and guarded; exiting"; exit 0; fi

for F in $FOLDARG; do
 for SEED in $SEEDS; do
  say "=== $VARIANT fold $F seed $SEED : TRAIN on nested splits ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv/bin/python -u scripts/resdec_mhe/training/train.py \
      --config "$CFG" --fold "$F" --seed "$SEED" \
      --splits-path "$NESTED_SPLITS" \
      --tabpfn-oof-dir "$NS" --tabpfn-outer-dir "$NS" \
      --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed \
      --output-dir "$OUT/seed$SEED" \
      > "$LOG/nestedvar_${VARIANT}_s${SEED}_f${F}_train.log" 2>&1
  rc=$?; say "  train rc=$rc"
  if [ "$rc" -ne 0 ]; then
    grep -E 'Error|Exception|raise ' "$LOG/nestedvar_${VARIANT}_s${SEED}_f${F}_train.log" | tail -3
    continue
  fi
  say "=== $VARIANT fold $F seed $SEED : REINFER against canonical splits ==="
  CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH=. \
  .venv/bin/python -u scripts/resdec_mhe/training/reinfer_best_ckpt.py \
      --config "$CFG" --fold "$F" \
      --splits-path "$CANON_SPLITS" \
      --tabpfn-oof-dir "$CS" --tabpfn-outer-dir "$CS" \
      --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed \
      --output-dir "$OUT/seed$SEED" \
      > "$LOG/nestedvar_${VARIANT}_s${SEED}_f${F}_reinfer.log" 2>&1
  rc=$?; say "  reinfer rc=$rc"
  [ "$rc" -ne 0 ] && grep -E 'Error|Exception' "$LOG/nestedvar_${VARIANT}_s${SEED}_f${F}_reinfer.log" | tail -3
 done
done

say "=== $VARIANT : nested-selected R2 on the TRUE folds ==="
.venv/bin/python - "$OUT" "$VDIR" $FOLDARG <<'SUMMARY'
import sys, numpy as np
from pathlib import Path
out, vdir = sys.argv[1], sys.argv[2]
folds = [int(x) for x in sys.argv[3:]]
for f in folds:
    vals = []
    for d in sorted(Path(out).glob("seed*")):
        q = d / f"fold{f}" / "val_predictions_best.npz"
        if q.exists():
            z = np.load(q, allow_pickle=True)
            vals.append((d.name, float(z["r2"]), len(z["targets"])))
    for name, r2, n in vals:
        print(f"  fold {f} {name}: nested R2 {r2:+.6f} (n={n})")
    if len(vals) > 1:
        m = float(np.mean([v[1] for v in vals]))
        print(f"  fold {f} MEAN nested {m:+.6f}  spread {abs(vals[0][1]-vals[1][1]):.6f}")
SUMMARY
say "DONE"
