#!/usr/bin/env bash
# The same probe on the CONTROL's activations, which is what makes the arm's number attributable.
#
# WHY THIS IS NOT OPTIONAL. The tissue instrument control reads 0.4368 on the arm's activations
# against 0.7456 on the deployed model's. Two things differ between those, not one: the alignment
# loss, and a final-epoch-of-20 selection rule where the deployed run is selected by val/r2. The
# permuted-pairing control shares the second and destroys only the first, so it separates "the
# objective moved the representation away from its own inputs" from "twenty unstopped epochs did".
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
CTL=outputs/canonical/stacked_key_align_permuted/p5_seed42
SAE=outputs/canonical/sae_am_align_permuted
GPU="${GPU:-1}"
say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "=== extract the CONTROL's attended vectors at the final epoch ==="
"$ROOT/py" scripts/audit/gpu_reservation.py hold "$GPU" "am-align: control extraction" --pid $$
CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$ROOT/py" -u scripts/resdec_mhe/interpretability/extract_sae_activations.py \
  --config configs/resdec_mhe/stacked_key_align_permuted.yaml \
  --pred-root "$CTL" --ckpt-select max-epoch \
  --out-dir "$SAE" --layers attended \
  --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed
rc=$?
say "  rc=$rc"
"$ROOT/py" scripts/audit/gpu_reservation.py release "$GPU" --pid $$ || true
[ "$rc" -eq 0 ] || exit 1

say "=== the probe and its instrument control on the CONTROL's activations ==="
"$ROOT/py" -u scripts/connection/modalities/serum_vs_model_representation.py \
  --activations "$SAE/activations_attended_all_folds.npz" --basis within-fold \
  --out outputs/canonical/modalities_snapshot/serum_vs_am_align_permuted_representation.json
say "  rc=$?"
say "CONTROL PROBE DONE"
