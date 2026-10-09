#!/usr/bin/env bash
# Ten-region SEA-AD transport with all three pathology inputs set to zero (frozen seed-42 fold models).
set -euo pipefail
cd /host/milan/tank/Joon/proj_ml_snrna
O=outputs/canonical/meta_review_20261008/seaad_zero_pathology
mkdir -p "$O"
REGIONS=${*:-DFC MTG MEC AnG FI HIP ITG LEC STG V1C}
for R in $REGIONS; do
  echo "=== $(date +%F_%T) $R ==="
  SCIPY_ARRAY_API=1 PYTHONPATH=$PWD /home/bic/joonh/.local/bin/uv run --no-sync --quiet .venv/bin/python \
    scripts/resdec_mhe/whole_model/run_composite_predictions.py --region "$R" --pathology-mode zeros \
    --out-dir "$O/$R" --device cuda:0
done
echo "=== $(date +%F_%T) done ==="
