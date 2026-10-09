"""Paired donor-bootstrap differences between the transported model's ranking and Braak or CERAD
ranking of the PsychAD rating, in all donors and within the AD diagnosis category.

Same donor resample for both correlations in each draw; 2,000 resamples, seed 20261009.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
CANON = ROOT / "outputs/canonical/psychad_repair_20261007"
META = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata/NPS-AD_neuropathology_and_diagnosis_metadata.csv")
OUT = ROOT / "outputs/canonical/meta_review_20261008/psychad_paired_differences.json"


def rho(a, b):
    return spearmanr(a, b).statistic


def main() -> None:
    t = np.load(CANON / "targets/external_targets.npz", allow_pickle=True)
    ids = t["val_subject_ids"].astype(str)
    pred = np.load(CANON / "full/raw/composite/ensemble.npz", allow_pickle=True)["prediction"]
    y = t["raw"]
    dx = pd.read_csv(META, low_memory=False).set_index("IndividualID")["Tier1_crossDis_dx"].reindex(ids).to_numpy()
    rng = np.random.default_rng(20261009)
    out = {}
    for label, mask in (("all", np.ones(len(y), bool)), ("AD", dx == "AD")):
        p, yy, br, ce = pred[mask], y[mask], -t["braak"][mask], -t["cerad"][mask]
        n = len(yy)
        diffs = {"model_minus_braak": [], "model_minus_cerad": []}
        for _ in range(2000):
            i = rng.integers(0, n, n)
            m = rho(p[i], yy[i])
            diffs["model_minus_braak"].append(m - rho(br[i], yy[i]))
            diffs["model_minus_cerad"].append(m - rho(ce[i], yy[i]))
        out[label] = {"n": int(n), "model": float(rho(p, yy)), "braak": float(rho(br, yy)), "cerad": float(rho(ce, yy)),
                      **{k: {"observed": float(rho(p, yy) - rho(b, yy)),
                             "boot95": [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]}
                         for (k, v), b in zip(diffs.items(), (br, ce))}}
    out["provenance"] = {"script": str(Path(__file__).relative_to(ROOT)), "resamples": 2000, "seed": 20261009,
                         "route": "raw-cognition models, staging-composite pathology input"}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
