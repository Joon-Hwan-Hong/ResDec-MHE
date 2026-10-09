"""Display data for the ROSMAP nested out-of-fold prediction panel.

Reads both nested technical runs with derive_manuscript_numbers.oof_pairs, keeps each donor's two
predictions and their mean, and verifies that the pooled R2 over the 1,032 rows equals the
manuscript's 0.4266 before writing.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from derive_manuscript_numbers import NESTED, oof_pairs, r2  # noqa: E402

OUT = ROOT / "outputs/canonical/meta_review_20261008/rosmap_nested_predictions_display.json"


def main() -> None:
    p21, p42 = oof_pairs(NESTED / "seed21"), oof_pairs(NESTED / "seed42")
    pooled = r2(list(p21.values()) + list(p42.values()))
    assert round(pooled, 4) == 0.4266, pooled
    donors = sorted(set(p21) & set(p42))
    assert all(abs(p21[d][1] - p42[d][1]) < 1e-9 for d in donors)
    rows = [{"donor": d, "observed": p21[d][1], "seed21": p21[d][0], "seed42": p42[d][0],
             "mean": (p21[d][0] + p42[d][0]) / 2} for d in donors]
    obs = np.array([r["observed"] for r in rows]); mean = np.array([r["mean"] for r in rows])
    OUT.write_text(json.dumps({"rows": rows, "pooled_r2_two_runs": pooled, "n_donors": len(rows),
                               "pearson_mean_vs_observed": float(np.corrcoef(obs, mean)[0, 1]),
                               "provenance": {"created_utc": datetime.now(timezone.utc).isoformat(),
                                              "script": str(Path(__file__).relative_to(ROOT)),
                                              "source": str(NESTED.relative_to(ROOT))}}, indent=1))
    print(len(rows), round(pooled, 4))


if __name__ == "__main__":
    main()
