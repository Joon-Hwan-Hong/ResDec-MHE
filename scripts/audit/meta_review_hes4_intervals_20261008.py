"""Donor-bootstrap 95% intervals for the HES4 partial-association scores of Figure 2D.

The score is the GCM statistic divided by the square root of n: the mean product of cognition
and expression residuals after separate OLS fits on global pathology, over the residual-product
SD (population variance, as in gcm_independence._gcm_test_stat). Each resample refits both
residualizations. The full-sample scores must equal the stored per_ct_gene.csv values.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.data.constants import CELL_TYPE_ORDER

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "cache/metadata_cohort_filtered.parquet"
PB = ROOT / "data/precomputed"
STORED = ROOT / "outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference/gcm_independence/per_ct_gene.csv"
OUT = ROOT / "outputs/canonical/meta_review_20261008/hes4_partial_association_intervals.json"
POPULATIONS = ["CGE interneuron", "MGE interneuron", "LAMP5-LHX6 and Chandelier",
               "Deep-layer corticothalamic and 6b", "Deep-layer intratelencephalic",
               "Deep-layer near-projecting", "Upper-layer intratelencephalic"]
B, SEED = 2000, 20261008


def score(y, x, p):
    X = np.column_stack([np.ones_like(p), p])
    ry = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    rx = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
    R = ry * rx
    return float(R.mean() / np.sqrt((R * R).mean() - R.mean() ** 2))


def main() -> None:
    meta = pd.read_parquet(META)
    ids = meta["ROSMAP_IndividualID"].astype(str).tolist()
    stored = pd.read_csv(STORED)
    stored = stored[stored.gene == "HES4"].set_index("cell_type")
    genes = np.load(ROOT / "data/precomputed/gene_names.npy", allow_pickle=True).astype(str)
    g = int(np.where(genes == "HES4")[0][0])
    pb = load_pseudobulk_matrix(PB, ids)
    y = meta["cogn_global"].to_numpy(float)
    p = meta["gpath"].to_numpy(float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(B, len(y)))
    rows = {}
    for pop in POPULATIONS:
        x = pb[:, CELL_TYPE_ORDER.index(pop), g].astype(float)
        full = score(y, x, p)
        ref = float(stored.loc[pop, "effect_size"]) * float(np.sign(stored.loc[pop, "T_stat"]))
        assert abs(full - ref) < 1e-8, (pop, full, ref)
        boots = np.array([score(y[i], x[i], p[i]) for i in idx])
        rows[pop] = {"score": full, "boot95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                     "n": int(len(y))}
        print(pop, round(full, 4), [round(v, 4) for v in rows[pop]["boot95"]])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"quantity": "HES4 GCM partial-association score (T / sqrt(n)) with donor-bootstrap 95% interval",
                               "rows": rows, "provenance": {
                                   "created_utc": datetime.now(timezone.utc).isoformat(),
                                   "script": str(Path(__file__).relative_to(ROOT)),
                                   "bootstrap": {"resamples": B, "seed": SEED},
                                   "stored_reference": str(STORED.relative_to(ROOT)),
                                   "stored_sha256": hashlib.sha256(STORED.read_bytes()).hexdigest()}}, indent=1))


if __name__ == "__main__":
    main()
