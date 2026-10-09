"""PsychAD transport specificity and scale from the saved repaired predictions.

Persists the repaired ensemble predictions and targets into the canonical tree, then rescoring only:
each target route against each outcome, the outcomes against Braak and CERAD, and rankings within
diagnosis categories. Donor-bootstrap 95% intervals (2,000 resamples, seed 20261008).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / ".scratchpad/psychad_repair_20261007/run_source_verified"
CANON = ROOT / "outputs/canonical/psychad_repair_20261007"
META = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata/NPS-AD_neuropathology_and_diagnosis_metadata.csv")
OUT = ROOT / "outputs/canonical/meta_review_20261008/psychad_specificity.json"
RNG = np.random.default_rng(20261008)
B = 2000


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def persist() -> None:
    for sub in ("full", "targets"):
        dst = CANON / sub
        if dst.exists():
            for f in (SRC / sub).rglob("*"):
                if f.is_file():
                    g = dst / f.relative_to(SRC / sub)
                    assert g.is_file() and sha(f) == sha(g), f"canonical copy differs: {g}"
        else:
            shutil.copytree(SRC / sub, dst)


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def boot(a, b):
    n = len(a)
    idx = RNG.integers(0, n, size=(B, n))
    vals = [rho(a[i], b[i]) for i in idx]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def reading(a, b):
    return {"spearman": rho(a, b), "boot95": boot(a, b), "n": int(len(a))}


def main() -> None:
    persist()
    t = np.load(CANON / "targets/external_targets.npz", allow_pickle=True)
    ids = t["val_subject_ids"].astype(str)
    outcome = {"raw_negative_cdr": t["raw"], "adjusted_negative_cdr": t["copath"]}
    preds = {}
    for route in ("raw", "copath"):
        for mode in ("composite", "zeros"):
            e = np.load(CANON / f"full/{route}/{mode}/ensemble.npz", allow_pickle=True)
            assert (e["val_subject_ids"].astype(str) == ids).all()
            preds[f"{route}_route_{mode}"] = e["prediction"]
    res = {"route_by_outcome": {}, "scale_reference": {}, "within_diagnosis": {}}
    for p, v in preds.items():
        for o, y in outcome.items():
            res["route_by_outcome"][f"{p}__vs__{o}"] = reading(v, y)
    for o, y in outcome.items():
        res["scale_reference"][f"{o}__vs__negative_braak"] = reading(-t["braak"], y)
        res["scale_reference"][f"{o}__vs__negative_cerad"] = reading(-t["cerad"], y)
    dx = pd.read_csv(META, low_memory=False).set_index("IndividualID")["Tier1_crossDis_dx"]
    labels = dx.reindex(ids).to_numpy()
    for cat in sorted({str(x) for x in labels if isinstance(x, str)}):
        m = labels == cat
        if m.sum() < 30:
            continue
        res["within_diagnosis"][cat] = {
            "raw_route_composite__vs__raw_negative_cdr": reading(preds["raw_route_composite"][m], t["raw"][m]),
            "copath_route_composite__vs__adjusted_negative_cdr": reading(preds["copath_route_composite"][m], t["copath"][m]),
            "negative_braak__vs__raw_negative_cdr": reading(-t["braak"][m], t["raw"][m]),
        }
    res["diagnosis_missing"] = int(sum(not isinstance(x, str) for x in labels))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({**res, "provenance": {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).relative_to(ROOT)),
        "canonical_copy": str(CANON.relative_to(ROOT)),
        "inputs": {str(p.relative_to(ROOT)): sha(p) for p in sorted(CANON.rglob("ensemble.npz"))
                   + [CANON / "targets/external_targets.npz"]},
        "diagnosis_source": str(META), "bootstrap": {"resamples": B, "seed": 20261008}}}, indent=1))
    for sec in ("route_by_outcome", "scale_reference"):
        for k, v in res[sec].items():
            print(sec, k, round(v["spearman"], 4), [round(x, 4) for x in v["boot95"]])
    for cat, d in res["within_diagnosis"].items():
        print("dx", cat, {k: (round(v["spearman"], 4), v["n"]) for k, v in d.items()})
    print("diagnosis missing", res["diagnosis_missing"])


if __name__ == "__main__":
    main()
