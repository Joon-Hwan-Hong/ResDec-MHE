"""Check that the twenty PsychAD frozen-model readings and four five-model ensembles
quoted by Figure 3C reproduce from their saved prediction vectors.

Reads the completed-output review record and the saved prediction archives it names.
Each archive must match its recorded SHA-256. Spearman correlation between the saved
observed target and the saved prediction (frozen model: base + correction composite;
ensemble: saved donor-mean prediction) is compared with the recorded value. This is a
read-back of recorded metrics, not a new analysis: nothing is fitted, resampled or
permuted, and the renderer plots the recorded values, never these recomputations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "docs/results/2026-10-07-psychad-repair-completed-output-review.json"
REVIEW_SHA256 = "d848adac4c252443c21e43208c77fdf5510004e91efc801c6ddecf6ffb7a8d25"
EXPECTED_ENSEMBLE = {("raw", "composite"): "0.5773", ("raw", "zeros"): "0.5656",
                     ("copath", "composite"): "0.3157", ("copath", "zeros"): "0.3053"}


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(review_path: Path = REVIEW) -> dict:
    if sha(review_path) != REVIEW_SHA256:
        raise ValueError("Completed PsychAD output review changed")
    review = json.loads(review_path.read_text())
    if (review["status"], review["n_frozen_forward_records"], review["n_ensembles"]) != ("PASS", 20, 4):
        raise ValueError("Review is not the completed twenty-reading, four-ensemble record")
    rows = []
    for record in review["frozen_forward_records"]:
        path = Path(record["path"])
        if sha(path) != record["npz_sha256"]:
            raise ValueError(f"Frozen-model prediction archive changed: {path}")
        with np.load(path, allow_pickle=True) as z:
            if not np.allclose(z["base"] + z["correction"], z["composite"], rtol=0, atol=1e-6):
                raise ValueError(f"Saved composite is not base plus correction: {path}")
            value = float(spearmanr(z["y_true"], z["composite"]).statistic)
            n = int(len(z["y_true"]))
        recorded = record["metrics"]["spearman"]
        rows.append({"kind": "frozen_model", "route": record["route"],
                     "pathology_mode": record["pathology_mode"], "fold": record["fold"],
                     "n_donors": n, "recorded_spearman": recorded, "readback_spearman": value,
                     "abs_difference": abs(value - recorded), "npz_sha256": record["npz_sha256"]})
    for record in review["ensembles"]:
        path = Path(record["path"])
        if sha(path) != record["sha256"]:
            raise ValueError(f"Ensemble prediction archive changed: {path}")
        with np.load(path, allow_pickle=True) as z:
            value = float(spearmanr(z["y_true"], z["prediction"]).statistic)
            n = int(len(z["y_true"]))
        recorded = record["metrics"]["spearman"]
        key = (record["route"], record["pathology_mode"])
        rows.append({"kind": "five_model_ensemble", "route": key[0], "pathology_mode": key[1],
                     "n_donors": n, "recorded_spearman": recorded, "readback_spearman": value,
                     "abs_difference": abs(value - recorded),
                     "recorded_rounded_4dp": f"{recorded:.4f}",
                     "expected_rounded_4dp": EXPECTED_ENSEMBLE[key], "npz_sha256": record["sha256"]})
    worst = max(row["abs_difference"] for row in rows)
    rounding = all(row["recorded_rounded_4dp"] == row["expected_rounded_4dp"]
                   for row in rows if row["kind"] == "five_model_ensemble")
    # Same saved float32 vectors and the same rank statistic; agreement is expected to
    # float64 round-off, so a 1e-12 bound separates arithmetic noise from a changed vector.
    status = "PASS" if worst < 1e-12 and rounding and all(r["n_donors"] == 762 for r in rows) else "FAIL"
    return {"status": status, "review": str(review_path), "review_sha256": REVIEW_SHA256,
            "n_frozen_model_readings": sum(r["kind"] == "frozen_model" for r in rows),
            "n_ensembles": sum(r["kind"] == "five_model_ensemble" for r in rows),
            "max_abs_difference": worst, "tolerance": 1e-12,
            "ensemble_rounding_matches_0.5773_0.5656_0.3157_0.3053": rounding,
            "rows": rows, "fits": 0, "resampling": 0, "permutations": 0}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "n_frozen_model_readings", "n_ensembles",
                                             "max_abs_difference")}))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
