"""What the n = 141 blood overlap actually supports, per candidate estimand.

The parked blood-to-brain plan offers three estimands and notes that they answer different
questions. n = 141 does not support them equally, and the choice should be made against numbers
rather than intuition. Nothing here needs the expression matrix: these are properties of the
sample size and the multiplicity burden.

Calibrated to this field, not to a CS benchmark. Effects in ante-mortem-blood versus post-mortem
brain comparisons are expected to be SMALL. The output below is therefore framed as "what is
detectable", not as a go/no-go. A quantity that is not detectable at 80% power is still estimable
with an interval, and an interval that excludes nothing is itself a reportable result provided it
is not dressed up as an absence.

Three readouts:

  A  single-correlation power: the smallest |rho| detectable at 80% power, alpha 0.05, n = 141,
     via the Fisher z transform. This is the bar for a targeted, pre-specified comparison, for
     example one myeloid axis score against one brain quantity.

  B  transcriptome-wide power: the same bar after Bonferroni and after a BH-style effective alpha
     over a realistic number of tested genes. This is the bar for the gene-level concordance
     estimand, which pays a multiplicity price that a targeted comparison does not.

  C  predictive-transfer floor: the R2 that 5-fold cross-validation at n = 141 can distinguish
     from zero, estimated by simulating the null directly rather than by a formula, because the
     project's own permutation nulls are the reference and a CV R2 null is not centred at zero.

The per-fold n is printed beside every CV number, because at n = 141 a 5-fold split leaves about
28 test subjects per fold and that is the number doing the work.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

N = 141
OUT = Path(__file__).resolve().parent / "blood_power_at_141.json"


def rho_detectable(n: int, alpha: float, power: float = 0.80) -> float:
    """Smallest |rho| with `power` at two-sided `alpha`, via Fisher z."""
    se = 1.0 / np.sqrt(n - 3)
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    z_r = (z_a + z_b) * se
    return float(np.tanh(z_r))


def cv_r2_null(n: int, n_features: int, n_folds: int, n_sim: int, seed: int) -> np.ndarray:
    """Simulate the 5-fold CV R2 of ridge on PURE NOISE, to locate the null.

    Uses a closed-form ridge fit rather than sklearn so the simulation stays cheap while another
    job holds the GPUs. The point is the null's LOCATION and SPREAD, which are driven by n, the
    fold count and the feature count, not by the estimator's fine details.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(n_sim, dtype=float)
    lam = 10.0
    for s in range(n_sim):
        X = rng.standard_normal((n, n_features))
        y = rng.standard_normal(n)
        idx = rng.permutation(n)
        folds = np.array_split(idx, n_folds)
        pred = np.empty(n, dtype=float)
        for f in folds:
            tr = np.setdiff1d(idx, f)
            Xt, yt = X[tr], y[tr]
            mu, sd = Xt.mean(0), Xt.std(0) + 1e-9
            Xs = (Xt - mu) / sd
            ym = yt.mean()
            A = Xs.T @ Xs + lam * np.eye(n_features)
            beta = np.linalg.solve(A, Xs.T @ (yt - ym))
            pred[f] = ((X[f] - mu) / sd) @ beta + ym
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        out[s] = 1.0 - ss_res / ss_tot
    return out


def main() -> None:
    report: dict[str, object] = {"n": N}

    # ---- A: targeted single correlation ---------------------------------
    report["A_targeted_single_correlation"] = {
        "rho_at_80pct_power_alpha_0.05": round(rho_detectable(N, 0.05), 4),
        "rho_at_80pct_power_alpha_0.01": round(rho_detectable(N, 0.01), 4),
        "rho_at_50pct_power_alpha_0.05": round(rho_detectable(N, 0.05, 0.50), 4),
        "se_of_fisher_z": round(float(1 / np.sqrt(N - 3)), 4),
        "ci_half_width_on_rho_near_zero": round(
            float(np.tanh(1.96 / np.sqrt(N - 3))), 4
        ),
        "reading": (
            "a pre-specified single comparison detects |rho| about 0.23 at 80% power, and any "
            "estimate carries a 95% interval of roughly +/-0.16 around zero. Effects smaller "
            "than that are estimable but not separable from zero at this n."
        ),
    }

    # ---- B: transcriptome-wide -----------------------------------------
    # BH's rejection threshold at the boundary is alpha * k / m, where k of m hypotheses are
    # rejected. Approximating k/m by the true non-null fraction gives an effective alpha of
    # alpha * pi1, which does NOT depend on the gene count. Two bracketing values of pi1 are used.
    # This is an approximation to BH's boundary, not BH itself.
    bh_alphas = {"1pct_nonnull": 0.05 * 0.01, "10pct_nonnull": 0.05 * 0.10}
    wide: dict[str, object] = {
        "bh_effective_alphas_used": bh_alphas,
        "bh_rho_bar": {
            k: round(rho_detectable(N, a), 4) for k, a in bh_alphas.items()
        },
        "bonferroni_rho_bar_by_gene_count": {
            str(g): round(rho_detectable(N, 0.05 / g), 4) for g in (5000, 12000, 20000)
        },
    }
    wide["reading"] = (
        "transcriptome-wide, the Bonferroni bar sits at |rho| 0.42 to 0.44 across 5k to 20k genes, "
        "far above what blood-versus-brain comparisons typically produce. The BH bar does not "
        "depend on the gene count, only on how much true signal is present: |rho| 0.35 if one "
        "percent of genes carry signal and |rho| 0.30 if ten percent do. Both remain above the "
        "targeted-comparison bar of 0.23. This is the estimand that pays the largest multiplicity "
        "price and it is the weakest of the three at this n."
    )
    report["B_transcriptome_wide"] = wide

    # ---- C: predictive transfer ----------------------------------------
    transfer: dict[str, object] = {}
    for n_feat in (20, 100):
        null = cv_r2_null(N, n_feat, n_folds=5, n_sim=400, seed=42 + n_feat)
        transfer[f"{n_feat}_features"] = {
            "null_mean_cv_r2": round(float(null.mean()), 4),
            "null_sd": round(float(null.std()), 4),
            "null_p95": round(float(np.quantile(null, 0.95)), 4),
            "n_sim": 400,
        }
    transfer["per_fold_test_n"] = [len(f) for f in np.array_split(np.arange(N), 5)]
    transfer["reading"] = (
        "the 5-fold CV R2 null at n = 141 is NOT centred at zero; it sits well below it, and its "
        "upper tail is what an observed R2 must clear. With about 28 test subjects per fold, a "
        "predictive-transfer claim needs its own permutation null exactly as every other arm in "
        "this project does, and a raw positive R2 is not by itself evidence."
    )
    report["C_predictive_transfer"] = transfer

    report["bottom_line"] = (
        "n = 141 comfortably supports a TARGETED, pre-specified comparison (bar |rho| about 0.23) "
        "and supports a predictive-transfer arm only with its own permutation null. It supports a "
        "transcriptome-wide scan least: the multiplicity bar lands near |rho| 0.40 under "
        "Bonferroni. This orders the three estimands by what the sample can carry, and does not "
        "say the weaker ones are worthless: an interval that excludes nothing is still a result "
        "provided it is reported as an interval and not as an absence."
    )

    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
