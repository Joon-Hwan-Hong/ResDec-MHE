"""Compare the blood-supervised encoder against its permuted-signature control on SEA-AD.

WHAT IS BEING COMPARED, AND WHY IT IS NOT BLOOD AGAINST THE DEPLOYED MODEL. Adding a second head
adds capacity and adds a regulariser. A blood arm that transported better than the deployed model
could owe all of that to the head rather than to the blood. The control trains the identical head on
a PERMUTED serum signature: same parameters, same gradient traffic, same supervised donors, no
correspondence between a donor and their blood. Blood minus control is the only difference that
isolates the ante-mortem information.

THE COMPARISON IS PAIRED, so it is not two correlations read side by side. Both arms score the SAME
77 SEA-AD donors against the SAME outcome, and both compose their encoder residual onto the SAME
per-fold TabPFN base, which is an in-context transport that never loads an encoder checkpoint. The
producer asserts the shared donor order and outcome before computing anything.

THE FIELD NAMED `y_tabpfn` IN AN ENSEMBLE NPZ IS NOT THE BASE. The full-stack driver reuses the
`compute_outer` schema, whose prediction field carries that name, and writes the fold-ensemble
COMPOSITE into it. Reading it as the base makes every arm look like it has its own base and makes
the composite reproduce the "base" exactly. The base is loaded here from the Phase-2 base transport,
`base/raw/tabpfn_outer_fold{f}.npz`, gathered by donor id, exactly as the driver loads it.

THE SECOND SEED IS A REFERENCE, AND IT IS ONE DRAW OF ONE. Two seeds per arm give exactly one
within-arm difference per arm, produced by identical code on identical data. That is a sample of
size one from the distribution of training noise, so it bounds nothing: the bootstrap wrapped around
it resamples DONORS and prices donor sampling only, saying nothing about how that gap would move
under a third seed. It is reported because an arm gap smaller than a single rerun's gap is plainly
not evidence, which is a one-directional read and all this design supports. Calling it a floor would
be the "a single null draw is not a null" error; deciding the arm gap is real would need seeds, not
donors.

THE BASE DILUTES THE ARM DIFFERENCE, so three readouts are reported rather than one. The deployed
composite is `base + encoder_residual` and the base carries most of the rank agreement, so a change
confined to the encoder is compressed in the composite. The residual-only and increment readouts are
arm-sensitive by construction; the composite is the like-for-like transport number that compares to
the published +0.4602.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/blood_aux_transport_contrast.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from src.analysis.replication.transport_metrics import (  # noqa: E402
    cv_recalibrated_r2, spearman, zero_shot_r2,
)

TRANSPORT_ROOT = _ROOT / "outputs/blood_aux/transport"
BASE_DIR = _ROOT / "outputs/replication/seaad/efficacy_transport/base"
DEPLOYED = (_ROOT / "outputs/replication/seaad/efficacy_transport/full"
            / "raw/composite_faithful/ensemble.npz")
OUT = _ROOT / "outputs/canonical/blood_aux_transport_contrast.json"
ARMS = ("blood", "control")
SEEDS = (42, 21)
N_BOOT = 2000


def seeded(label: str) -> np.random.Generator:
    """A generator whose stream depends only on `label`.

    Seeding from a shared generator makes an interval depend on how many draws preceded it, so two
    runs of the same code disagree on identical data. `hash()` is randomised per process and cannot
    be used for this.
    """
    digest = hashlib.sha256(label.encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(digest, "big"))


def fisher_z_mean(rs) -> float:
    """Mean of per-fold correlations on the z scale, returned as a correlation."""
    a = np.asarray(rs, dtype=float)
    return float(np.tanh(np.arctanh(np.clip(a, -0.999999, 0.999999)).mean()))


def load_base(donor_ids: list[str], n_folds: int) -> np.ndarray:
    """The per-fold Phase-2 base transport, gathered in `donor_ids` order, `[n_folds, n]`.

    This is the same load the full-stack driver performs, so the residual recovered below is the
    encoder output the driver added to it.
    """
    out = np.empty((n_folds, len(donor_ids)))
    for f in range(n_folds):
        d = np.load(BASE_DIR / "raw" / f"tabpfn_outer_fold{f}.npz", allow_pickle=True)
        pos = {str(s): i for i, s in enumerate(d["val_subject_ids"])}
        out[f] = np.asarray(d["y_tabpfn"], dtype=float)[[pos[x] for x in donor_ids]]
    return out


def load_arm(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    donor_ids = [str(s) for s in d["val_subject_ids"]]
    comps = np.asarray(d["fold_composites"], dtype=float)
    base = load_base(donor_ids, comps.shape[0])
    return {
        "donor_ids": donor_ids,
        "y_true": np.asarray(d["y_true"], dtype=float),
        "base": base,
        "fold_composites": comps,
        # What the encoder contributed, per fold, recovered by removing the base the driver added.
        "fold_residuals": comps - base,
    }


def _quantity(arm: dict, metric: str) -> np.ndarray:
    return {
        "composite": lambda d: d["fold_composites"].mean(axis=0),
        "residual_only": lambda d: d["fold_residuals"].mean(axis=0),
    }[metric](arm)


def readouts(arm: dict) -> dict:
    """The quantities each arm is scored on.

    `composite` is the deployed quantity and the one that compares to the published transport.
    `residual_only` drops the shared base, so it reads the encoder alone. `increment` is what the
    encoder adds over the base on the same donors.
    """
    y = arm["y_true"]
    comp = _quantity(arm, "composite")
    resid = _quantity(arm, "residual_only")
    n_folds = arm["fold_composites"].shape[0]
    per_fold = np.array([spearman(arm["fold_composites"][f], y) for f in range(n_folds)])
    per_fold_resid = np.array([spearman(arm["fold_residuals"][f], y) for f in range(n_folds)])
    base_rho = spearman(arm["base"].mean(axis=0), y)
    return {
        "n": int(np.isfinite(y).sum()),
        "composite_spearman": round(spearman(comp, y), 4),
        "composite_spearman_fold_fisherz": round(fisher_z_mean(per_fold), 4),
        "composite_spearman_per_fold": [round(float(v), 4) for v in per_fold],
        "residual_only_spearman": round(spearman(resid, y), 4),
        "residual_only_spearman_fold_fisherz": round(fisher_z_mean(per_fold_resid), 4),
        "residual_only_spearman_per_fold": [round(float(v), 4) for v in per_fold_resid],
        "base_alone_spearman": round(base_rho, 4),
        "increment_over_base": round(spearman(comp, y) - base_rho, 4),
        "cv_recal_r2": round(cv_recalibrated_r2(comp, y), 4),
        "zero_shot_r2": round(zero_shot_r2(comp, y), 4),
    }


def paired_difference(a: dict, b: dict, metric: str, label: str) -> dict:
    """Bootstrap the DIFFERENCE between two arms over the donors they share.

    Resampling donors once and scoring both arms on the same resample keeps the pairing, which is
    what makes the difference far better resolved than either arm's own interval. Bootstrapping the
    two arms independently would discard exactly the shared donor variation this design controls.
    """
    y = a["y_true"]
    pa, pb = _quantity(a, metric), _quantity(b, metric)
    obs = spearman(pa, y) - spearman(pb, y)

    rng = seeded(f"{label}|{metric}")
    n = len(y)
    draws = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        draws[i] = spearman(pa[idx], y[idx]) - spearman(pb[idx], y[idx])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    se = float(draws.std(ddof=1))
    return {
        "observed": round(float(obs), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "bootstrap_se": round(se, 4),
        # What a difference of this design's size has to reach to clear zero, at these donors.
        "detectable_difference": round(1.96 * se, 4),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "n_boot": N_BOOT,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transport-root", type=Path, default=TRANSPORT_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    runs: dict[str, dict] = {}
    for arm in ARMS:
        for seed in SEEDS:
            p = args.transport_root / f"{arm}_seed{seed}" / "raw/composite_faithful/ensemble.npz"
            if not p.exists():
                raise FileNotFoundError(f"{p} is missing; run run_blood_aux_transport.sh before "
                                        f"scoring the contrast")
            runs[f"{arm}_seed{seed}"] = load_arm(p)

    # The four runs must share the scored donors and the outcome, or a difference between them is
    # not a difference in the thing being compared.
    ref = runs[f"{ARMS[0]}_seed{SEEDS[0]}"]
    for name, r in runs.items():
        if r["donor_ids"] != ref["donor_ids"]:
            raise ValueError(f"{name} scored a different donor set; the arms are not paired")
        if not np.array_equal(r["y_true"], ref["y_true"]):
            raise ValueError(f"{name} carries a different outcome; the arms are not paired")

    report = {
        "question": "Does supervising the encoder on a donor's ante-mortem serum signature improve "
                    "how the model transports to SEA-AD, beyond what a second head of the same size "
                    "trained on a permuted signature achieves?",
        "why_the_control": "a second head adds capacity and a regulariser; the permuted-signature "
                           "arm holds both fixed and removes only the donor-to-blood correspondence",
        "why_paired": "both arms score the same 77 donors against the same outcome and compose onto "
                      "the same per-fold TabPFN base, asserted before scoring",
        "noise_floor": "the within-arm between-seed difference, ONE draw per arm, not a "
                       "distribution: it supports the one-directional read that an arm gap smaller "
                       "than a single rerun's gap is not evidence, and supports nothing in the "
                       "other direction. The bootstrap beside it resamples DONORS and prices donor "
                       "sampling, not training noise",
        "multiplicity": "the four contrasts and four within-arm references are eight uncorrected "
                        "intervals; read `excludes_zero` with that in mind",
        "n_donors": int(len(ref["donor_ids"])),
        "arms": {k: readouts(v) for k, v in runs.items()},
        "deployed_reference": None,
        "contrasts": {},
        "noise_floor_within_arm": {},
    }

    if DEPLOYED.exists():
        dep = load_arm(DEPLOYED)
        same = dep["donor_ids"] == ref["donor_ids"]
        report["deployed_reference"] = {
            "path": str(DEPLOYED.relative_to(_ROOT)),
            "same_donor_set": same,
            **(readouts(dep) if same else {}),
        }

    for seed in SEEDS:
        a, b = runs[f"blood_seed{seed}"], runs[f"control_seed{seed}"]
        for metric in ("composite", "residual_only"):
            report["contrasts"][f"blood_minus_control_seed{seed}::{metric}"] = paired_difference(
                a, b, metric, f"blood_minus_control_seed{seed}")

    for arm in ARMS:
        a, b = runs[f"{arm}_seed{SEEDS[0]}"], runs[f"{arm}_seed{SEEDS[1]}"]
        for metric in ("composite", "residual_only"):
            report["noise_floor_within_arm"][f"{arm}_seed42_minus_seed21::{metric}"] = (
                paired_difference(a, b, metric, f"{arm}_seed_gap"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["arms"], indent=1))
    print(json.dumps(report["contrasts"], indent=1))
    print(json.dumps(report["noise_floor_within_arm"], indent=1))
    print(f"\n[WROTE] {args.out.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
