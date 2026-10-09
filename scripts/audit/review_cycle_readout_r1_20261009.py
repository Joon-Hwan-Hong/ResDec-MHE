"""R1: PsychAD diagnosis-stratum readouts from the saved repaired ensembles (pre-registered in
outputs/canonical/review_cycle_20261009/readouts/PLAN.md).

1. Paired model-minus-Braak (and minus-CERAD) Spearman differences with raw -CDR, in every
   diagnosis stratum, by the estimator of meta_review_psychad_paired_differences_20261008.py:
   one generator seeded 20261009, 2,000 donor resamples per stratum drawn in stratum order, the
   same resample for both correlations in a draw, percentile 2.5/97.5. The stored all-donor and AD
   values are reproduced first by running the strata in that script's order (all, AD), so its draws
   are this script's first draws.
2. The raw-route zero-pathology ensemble (all three pathology inputs set to zero) against raw -CDR
   in every stratum, with paired differences against the composite-input ensemble and against
   -Braak on the same resamples (a second generator seeded 20261009).
3. Braak standard deviation and level counts per stratum.

No model is fitted. RUN: /home/bic/joonh/.local/bin/uv run --no-sync .venv/bin/python \
    scripts/audit/review_cycle_readout_r1_20261009.py
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
CANON = ROOT / "outputs/canonical/psychad_repair_20261007"
META = Path("/host/milan/tank/Joon/__datasets/PsychAD/metadata/NPS-AD_neuropathology_and_diagnosis_metadata.csv")
STORED = ROOT / "outputs/canonical/meta_review_20261008/psychad_paired_differences.json"
SPEC = ROOT / "outputs/canonical/meta_review_20261008/psychad_specificity.json"
OUT = ROOT / "outputs/canonical/review_cycle_20261009/readouts/r1_psychad_strata.json"
B, SEED = 2000, 20261009
STRATA = ("all", "AD", "DLBD", "SCZ", "Vascular", "CTRL", "Tauopathy")


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")  # undefined: one side constant
    return float(spearmanr(a, b).statistic)


def ci(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if not ok.any():  # a reference constant within the stratum (CERAD 0 in CTRL, SCZ, Tauopathy)
        return {"boot95": None, "n_draws_finite": 0}
    return {"boot95": [float(np.quantile(v[ok], 0.025)), float(np.quantile(v[ok], 0.975))],
            "n_draws_finite": int(ok.sum())}


def main() -> None:
    t = np.load(CANON / "targets/external_targets.npz", allow_pickle=True)
    ids = t["val_subject_ids"].astype(str)
    comp_path = CANON / "full/raw/composite/ensemble.npz"
    zero_path = CANON / "full/raw/zeros/ensemble.npz"
    zc, zz = np.load(comp_path, allow_pickle=True), np.load(zero_path, allow_pickle=True)
    for z in (zc, zz):
        if "subject_ids" in z.files and not (z["subject_ids"].astype(str) == ids).all():
            raise RuntimeError("ensemble donor order differs from the target file")
    pc, pz = np.asarray(zc["prediction"], float), np.asarray(zz["prediction"], float)
    y = np.asarray(t["raw"], float)
    braak, cerad = np.asarray(t["braak"], float), np.asarray(t["cerad"], float)
    dx = pd.read_csv(META, low_memory=False).set_index("IndividualID")["Tier1_crossDis_dx"].reindex(ids).to_numpy()

    # ---- 1. paired differences, the stored script's generator and draw order --------------------
    rng = np.random.default_rng(SEED)
    paired = {}
    for label in STRATA:
        mask = np.ones(len(y), bool) if label == "all" else (dx == label)
        p, yy, br, ce = pc[mask], y[mask], -braak[mask], -cerad[mask]
        n = len(yy)
        d = {"model_minus_braak": [], "model_minus_cerad": []}
        for _ in range(B):
            i = rng.integers(0, n, n)
            m = rho(p[i], yy[i])
            d["model_minus_braak"].append(m - rho(br[i], yy[i]))
            d["model_minus_cerad"].append(m - rho(ce[i], yy[i]))
        paired[label] = {"n": int(n), "model": rho(p, yy), "braak": rho(br, yy), "cerad": rho(ce, yy),
                         **{k: {"observed": rho(p, yy) - rho(b, yy), **ci(v)}
                            for (k, v), b in zip(d.items(), (br, ce))}}
    stored = json.loads(STORED.read_text())
    for label in ("all", "AD"):
        for k in ("model_minus_braak", "model_minus_cerad"):
            a, s = paired[label][k], stored[label][k]
            if abs(a["observed"] - s["observed"]) > 1e-12 or any(
                    abs(x - y_) > 1e-12 for x, y_ in zip(a["boot95"], s["boot95"])):
                raise RuntimeError(f"cannot reproduce stored {label} {k}: {a} vs {s}")
    spec = json.loads(SPEC.read_text())["within_diagnosis"]
    for label in STRATA[1:]:
        s = spec[label]["raw_route_composite__vs__raw_negative_cdr"]
        if s["n"] != paired[label]["n"] or abs(s["spearman"] - paired[label]["model"]) > 1e-12:
            raise RuntimeError(f"{label}: stratum differs from psychad_specificity.json")

    # ---- 2. zero-pathology ensemble per stratum ---------------------------------------------------
    rng2 = np.random.default_rng(SEED)
    zeros = {}
    for label in STRATA:
        mask = np.ones(len(y), bool) if label == "all" else (dx == label)
        a, c, yy, br = pz[mask], pc[mask], y[mask], -braak[mask]
        n = len(yy)
        bz, bzc, bzb = [], [], []
        for _ in range(B):
            i = rng2.integers(0, n, n)
            rz = rho(a[i], yy[i])
            bz.append(rz)
            bzc.append(rz - rho(c[i], yy[i]))
            bzb.append(rz - rho(br[i], yy[i]))
        zeros[label] = {"n": int(n), "zeros_spearman": rho(a, yy), "zeros_spearman_ci": ci(bz),
                        "composite_spearman": rho(c, yy),
                        "zeros_minus_composite": {"observed": rho(a, yy) - rho(c, yy), **ci(bzc)},
                        "zeros_minus_braak": {"observed": rho(a, yy) - rho(br, yy), **ci(bzb)},
                        "pearson_zeros_vs_composite_prediction": float(np.corrcoef(a, c)[0, 1])}

    # ---- 3. Braak spread by stratum ---------------------------------------------------------------
    spread = {}
    for label in STRATA:
        mask = np.ones(len(y), bool) if label == "all" else (dx == label)
        b = braak[mask]
        lv, cn = np.unique(b[np.isfinite(b)], return_counts=True)
        spread[label] = {"n": int(mask.sum()), "braak_sd_ddof1": float(np.std(b, ddof=1)),
                         "braak_mean": float(np.mean(b)),
                         "braak_level_counts": {str(int(v)): int(c) for v, c in zip(lv, cn)},
                         "cdr_sd_ddof1": float(np.std(y[mask], ddof=1))}

    out = {"definition": {
        "outcome": "external_targets.npz 'raw' (negated CDR), 762 donors",
        "strata": "Tier1_crossDis_dx of NPS-AD_neuropathology_and_diagnosis_metadata.csv",
        "composite_ensemble": "full/raw/composite/ensemble.npz (raw-cognition models, staging-composite pathology input)",
        "zeros_ensemble": "full/raw/zeros/ensemble.npz (raw-cognition models, all pathology inputs zero)",
        "paired_bootstrap": f"{B} donor resamples per stratum, np.random.default_rng({SEED}) drawn in "
                            f"stratum order {list(STRATA)}; same resample for both correlations; "
                            "percentile 2.5/97.5. all and AD reproduce the stored artifact exactly.",
        "zeros_bootstrap": f"separate np.random.default_rng({SEED}), {B} resamples per stratum in the "
                           "same order; paired differences on the same resample"},
        "reproduced": {"psychad_paired_differences.json": "all and AD observed and intervals equal to 1e-12",
                       "psychad_specificity.json": "every stratum n and composite Spearman equal"},
        "paired_differences": paired, "zero_pathology": zeros, "braak_spread": spread,
        "provenance": {"created_utc": datetime.now(timezone.utc).isoformat(),
                       "script": str(Path(__file__).resolve().relative_to(ROOT)),
                       "script_sha256": sha(Path(__file__).resolve()),
                       "inputs": {str(p): sha(p) for p in (CANON / "targets/external_targets.npz",
                                                           comp_path, zero_path, META, STORED, SPEC)},
                       "seed": SEED, "resamples": B}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for label in STRATA:
        pd_, z = paired[label], zeros[label]
        print(f"{label:10s} n {pd_['n']:3d} model {pd_['model']:+.4f} braak {pd_['braak']:+.4f} "
              f"diff {pd_['model_minus_braak']['observed']:+.4f} {pd_['model_minus_braak']['boot95']} "
              f"| zeros {z['zeros_spearman']:+.4f} {z['zeros_spearman_ci']['boot95']} "
              f"z-c {z['zeros_minus_composite']['observed']:+.4f} {z['zeros_minus_composite']['boot95']} "
              f"z-b {z['zeros_minus_braak']['observed']:+.4f} {z['zeros_minus_braak']['boot95']} "
              f"| braak sd {spread[label]['braak_sd_ddof1']:.3f}")
    print(f"[WROTE] {OUT}")


if __name__ == "__main__":
    main()
