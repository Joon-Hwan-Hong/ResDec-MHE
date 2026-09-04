#!/usr/bin/env bash
# Feature builds for the partition comparison on the prefrontal component.
#
# The two arms run SEQUENTIALLY on purpose. Each loads the same 16.6 GB AnnData, and a cold NFS
# read of it costs minutes where a warm one costs seconds, so the second arm inherits the first
# arm's page cache. Running them in parallel pays the cold read twice and contends for it.
#
# Neither arm passes --liana-dir. The LIANA cache is keyed on Allen labels, so a native rebuild
# would make the arms differ in the communication graph as well as the partition.
set -u
cd /host/milan/tank/Joon/proj_ml_snrna
PY=.venv/bin/python
CFG=configs/archived/production_5fold_rank1.yaml
ADATA=data/snRNAseq/adata_ROSMAP_preprocessed.h5ad
SPLITS=data/precomputed_native/dlpfc_only_splits.json
LOG=logs/partition_arm

echo "=== $(date -Is) arm A, native state, 96 labels ==="
$PY scripts/data/precompute_features.py \
  --config "$CFG" --adata "$ADATA" --splits-path "$SPLITS" \
  --cell-type-column state \
  --cell-type-labels data/precomputed_native/state95_labels.npy \
  --cell-type-order data/precomputed_native/state95_roster.json \
  --output-dir data/precomputed_partition/native_state95 \
  > "$LOG/native_state95.log" 2>&1
rc_a=$?
echo "arm A rc=$rc_a  $(date -Is)"

echo "=== $(date -Is) arm B, Allen supercluster, 31 labels, same donors ==="
$PY scripts/data/precompute_features.py \
  --config "$CFG" --adata "$ADATA" --splits-path "$SPLITS" \
  --output-dir data/precomputed_partition/abc31 \
  > "$LOG/abc31.log" 2>&1
rc_b=$?
echo "arm B rc=$rc_b  $(date -Is)"
echo "DONE a=$rc_a b=$rc_b"
