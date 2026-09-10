#!/usr/bin/env bash
# Every readout of the alignment arm, in the order their dependencies allow.
# The gate first, then the representation, then accuracy: if the gate says the objective did not
# reach held-out donors, the later numbers are still computed and still reported, because a bounded
# accuracy null and a probe result are measurements whatever the gate says.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
ARM=outputs/canonical/stacked_key_align/p5_seed42
CTL=outputs/canonical/stacked_key_align_permuted/p5_seed42
SAE=outputs/canonical/sae_am_align
GPU="${GPU:-1}"
say(){ printf '[%s] %s\n' "$(date -Is)" "$*"; }

say "=== 1. the retrieval gate, arm against control ==="
"$ROOT/py" -u scripts/resdec_mhe/resilience_ops/score_align_retrieval.py \
  --arm "$ARM" --control "$CTL" --out outputs/canonical/am_align_retrieval_seed42.json
say "  rc=$?"

say "=== 2. accuracy, arm minus permuted control at the matched seed and final epoch ==="
"$ROOT/py" -u scripts/resdec_mhe/resilience_ops/score_serum_film_arm.py \
  --deployed "$CTL" --serum "$ARM" \
  --predictions-name val_predictions_final.npz \
  --signature outputs/canonical/antemortem_stacked_key_per_fold.npz \
  --reference-label "the permuted-pairing control at the same seed, folds, donors and epoch budget" \
  --arm-label "the ante-mortem stacked key through an alignment objective" \
  --out outputs/canonical/am_align_vs_permuted_control_seed42.json
say "  rc=$?"

say "=== 3. extract the arm's attended vectors at the FINAL epoch ==="
"$ROOT/py" scripts/audit/gpu_reservation.py hold "$GPU" "am-align readouts: extraction" --pid $$
CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$ROOT/py" -u scripts/resdec_mhe/interpretability/extract_sae_activations.py \
  --config configs/resdec_mhe/stacked_key_align.yaml \
  --pred-root "$ARM" --ckpt-select max-epoch \
  --out-dir "$SAE" --layers attended \
  --metadata-path data/metadata_ROSMAP --precomputed-dir data/precomputed
rc=$?
say "  rc=$rc"
"$ROOT/py" scripts/audit/gpu_reservation.py release "$GPU" --pid $$ || true
[ "$rc" -eq 0 ] || { say "extraction failed; the probes have nothing to read"; exit 1; }

say "=== 4. the repaired within-basis probe on THIS arm, with its instrument control ==="
"$ROOT/py" -u scripts/connection/modalities/serum_vs_model_representation.py \
  --activations "$SAE/activations_attended_all_folds.npz" --basis within-fold \
  --out outputs/canonical/modalities_snapshot/serum_vs_am_align_representation.json
say "  rc=$?"

say "=== 5. the same question with the predictor the arm was TRAINED on ==="
"$ROOT/py" -u scripts/connection/modalities/stacked_blood_vs_model_representation.py \
  --activations "$SAE/activations_attended_all_folds.npz" \
  --out-json outputs/canonical/modalities_snapshot/stacked_blood_vs_am_align_representation.json
say "  rc=$?"

say "READOUTS DONE"
