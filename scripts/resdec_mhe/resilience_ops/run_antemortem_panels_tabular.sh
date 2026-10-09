#!/usr/bin/env bash
# The full-rank ante-mortem panels through the TABULAR BASE seam.
#
# EXP-415 put the 723-component block through the token seam and left the other two seams on the
# eight-component compression. This runs the same block through the tabular base, arm and matched
# content-shuffled control, so the compression explanation is closed at that seam too.
set -euo pipefail
cd "$(dirname "$0")/../../.."
NPZ=outputs/canonical/antemortem_panels_per_fold.npz
PY=.venv/bin/python
echo "=== ARM  $(date -Is)"
$PY scripts/resdec_mhe/resilience_ops/build_serum_fused_base.py \
    --serum-npz "$NPZ" \
    --out-dir outputs/antemortem_panels_tabular/arm \
    --report outputs/antemortem_panels_tabular/arm/report.json
rc=$?; echo "arm rc=$rc $(date -Is)"
echo "=== SHUFFLED  $(date -Is)"
$PY scripts/resdec_mhe/resilience_ops/build_serum_fused_base.py \
    --serum-npz "$NPZ" --shuffle-serum \
    --out-dir outputs/antemortem_panels_tabular/shuffled \
    --report outputs/antemortem_panels_tabular/shuffled/report.json
rc=$?; echo "shuffled rc=$rc $(date -Is)"
