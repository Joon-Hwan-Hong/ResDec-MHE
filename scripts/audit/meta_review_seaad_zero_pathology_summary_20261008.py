"""Summarize the ten-region SEA-AD zero-pathology transport beside the stored composite-input readings.

Per region and frozen fold model: Spearman and R2 between prediction and the harmonized cognitive
composite over donors with a finite outcome, computed identically for the stored composite-input
predictions (outputs/replication/seaad/whole_model/composite_predictions/<region>) and the
zero-pathology predictions. The composite readings must reproduce the stored Table S4 values.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
COMPOSITE = ROOT / "outputs/replication/seaad/whole_model/composite_predictions"
ZEROS = ROOT / "outputs/canonical/meta_review_20261008/seaad_zero_pathology"
OUT = ROOT / "outputs/canonical/meta_review_20261008/seaad_zero_pathology.json"
TABLE_S4_RANGE = (0.1804, 0.5521)
REGIONS = ["DFC","MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"]


def readings(directory: Path) -> dict:
    sp, r2, n, ids = [], [], [], None
    for k in range(5):
        z = np.load(directory / f"predictions_fold{k}.npz", allow_pickle=True)
        y, p = z["y_true"].astype(float), z["y_pred"].astype(float)
        if ids is None:
            ids = list(z["subject_ids"])
        assert list(z["subject_ids"]) == ids
        m = np.isfinite(y)
        sp.append(float(spearmanr(y[m], p[m]).statistic))
        r2.append(float(1 - ((y[m] - p[m]) ** 2).sum() / ((y[m] - y[m].mean()) ** 2).sum()))
        n.append(int(m.sum()))
    return {"spearman": sp, "r2": r2, "n": n, "subject_ids": ids}


def main() -> None:
    regions, shas = {}, {}
    for region in REGIONS:
        comp, zero = readings(COMPOSITE / region), readings(ZEROS / region)
        assert comp["subject_ids"] == zero["subject_ids"] and comp["n"] == zero["n"], region
        regions[region] = {"spearman": zero["spearman"], "r2": zero["r2"], "n": zero["n"],
                           "composite_spearman": comp["spearman"],
                           "mean_spearman": float(np.mean(zero["spearman"])),
                           "composite_mean_spearman": float(np.mean(comp["spearman"])),
                           "mean_change": float(np.mean(zero["spearman"]) - np.mean(comp["spearman"]))}
        for k in range(5):
            f = ZEROS / region / f"predictions_fold{k}.npz"
            shas[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
    allz = [v for r in regions.values() for v in r["spearman"]]
    allc = [v for r in regions.values() for v in r["composite_spearman"]]
    assert (round(min(allc), 4), round(max(allc), 4)) == TABLE_S4_RANGE, (min(allc), max(allc))
    OUT.write_text(json.dumps({
        "regions": regions,
        "range_zero": [min(allz), max(allz)], "range_composite": [min(allc), max(allc)],
        "regions_all_positive_zero": all(v > 0 for v in allz),
        "mean_change_range": [min(r["mean_change"] for r in regions.values()),
                              max(r["mean_change"] for r in regions.values())],
        "provenance": {"script": str(Path(__file__).relative_to(ROOT)), "zero_predictions": shas,
                       "composite_source": str(COMPOSITE.relative_to(ROOT)),
                       "pathology_mode": "zeros: all three pathology slots 0"}}, indent=1))
    for region, r in regions.items():
        print(region, round(r["composite_mean_spearman"], 4), round(r["mean_spearman"], 4))
    print("zero range", [round(x, 4) for x in (min(allz), max(allz))])


if __name__ == "__main__":
    main()
