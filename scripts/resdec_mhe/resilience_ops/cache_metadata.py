"""Filter the full ROSMAP metadata to the 516-subject DLPFC cohort defined by
splits.json, write to cache/metadata_cohort_filtered.parquet.

Cached once at preflight time so subsequent Tier-A and Tier-B tasks read the
parquet rather than re-parsing the CSV.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]

# The full DLPFC cohort baked into splits.json. Validates that this script's
# union over (folds, holdout_test, train_val_pool) recovers the expected count
# even if the splits.json schema changes downstream.
EXPECTED_COHORT_SIZE = 516


def main() -> int:
    splits_path = _ROOT / "outputs/splits.json"
    metadata_csv = _ROOT / "data/metadata_ROSMAP/metadata.csv"
    cache_path = _ROOT / "cache/metadata_cohort_filtered.parquet"

    if not splits_path.is_file():
        print(f"FAIL: splits.json missing at {splits_path}")
        return 1
    if not metadata_csv.is_file():
        print(f"FAIL: metadata.csv missing at {metadata_csv}")
        return 1

    splits = json.loads(splits_path.read_text())
    cohort_ids: set[str] = set()
    # Top-level keys carry held-out subjects that must survive into the cohort
    # even when empty today; if a future regen populates holdout_test, downstream
    # analyses must still see those subjects.
    cohort_ids.update(str(s) for s in splits.get("holdout_test", []))
    cohort_ids.update(str(s) for s in splits.get("train_val_pool", []))
    for fold in splits.get("folds", splits.get("splits", [])):
        for split_key in ("train", "val", "test"):
            cohort_ids.update(str(s) for s in fold.get(split_key, []))

    if not cohort_ids:
        print(f"FAIL: cohort_ids empty after parsing {splits_path}")
        return 1
    if len(cohort_ids) != EXPECTED_COHORT_SIZE:
        print(
            f"WARN: cohort_ids size = {len(cohort_ids)}; expected {EXPECTED_COHORT_SIZE}. "
            "splits.json schema may have changed; review before continuing."
        )

    md = pd.read_csv(metadata_csv)
    md_filtered = md[md["ROSMAP_IndividualID"].astype(str).isin(cohort_ids)].copy()

    n_missing_in_metadata = len(cohort_ids) - len(md_filtered)
    if n_missing_in_metadata > 0:
        print(
            f"FAIL: {n_missing_in_metadata} cohort subject(s) absent from "
            f"{metadata_csv}; metadata join undercounts."
        )
        return 1

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    md_filtered.to_parquet(cache_path, engine="pyarrow", compression="snappy", index=False)

    print(f"cached {len(md_filtered)} cohort subjects -> {cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
