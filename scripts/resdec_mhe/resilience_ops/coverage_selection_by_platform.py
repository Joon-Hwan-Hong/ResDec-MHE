"""Who was sent for each ante-mortem assay, and whether that choice tracks the outcome.

WHY THIS EXISTS. Partial coverage is the normal condition of a cohort and never a defect. What it
can be is INFORMATIVE: if the donors who received an assay differ from those who did not in the
outcome itself, then the missingness pattern is a predictor, and any comparison across assay arms
rests on rosters that are not exchangeable. That is a property of the sampling and it belongs beside
the arms rather than inside a caveat.

The number this emits was previously computed once and written into a registry entry, where nothing
could re-derive it. A value that exists only as a line of prose has no source, so this is the
producer that gives it one.

WHAT IT MEASURES. For each platform, the mean outcome among the donors it covers, the mean among
those it does not, their difference, a Mann-Whitney p, and the difference in standard deviations of
the whole cohort. The unit is the donor and the denominator is every donor in the modelling cohort,
not only those with an assay.

COVERAGE IS PER FOLD IN THE FILE AND CONSTANT ACROSS FOLDS IN FACT, because a donor's blood draw does
not depend on the split. This asserts that rather than assuming it, and refuses a file where it
fails, since a per-fold coverage mask would mean the roster itself is fold-dependent and the pooled
table would be a mixture.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/coverage_selection_by_platform.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from src.data.feature_loaders import load_targets  # noqa: E402
from src.data.splits import all_subject_ids, load_splits  # noqa: E402
from src.utils.provenance import git_sha  # noqa: E402


def coverage_masks(npz_path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Donor ids, platform names, and the ``[D, P]`` coverage mask shared by every fold."""
    d = np.load(npz_path, allow_pickle=True)
    if "has_platform" not in d.files:
        raise KeyError(
            f"{npz_path} carries no has_platform key, so it is the single-platform signature and "
            "has no per-platform coverage to report. Point at the multi-assay file."
        )
    has = np.asarray(d["has_platform"], dtype=bool)
    for f in range(1, has.shape[0]):
        if not np.array_equal(has[f], has[0]):
            raise ValueError(
                f"{npz_path}: fold {f}'s coverage differs from fold 0's. A donor's blood draw does "
                "not depend on the split, so a per-fold mask means the roster is fold-dependent and "
                "one pooled table over it would be a mixture of different cohorts."
            )
    return ([str(s) for s in d["subject_ids"]], [str(p) for p in d["platforms"]], has[0])


def platform_row(name: str, covered: np.ndarray, y: np.ndarray) -> dict:
    """One platform's covered-versus-absent contrast on the outcome."""
    a, b = y[covered], y[~covered]
    if a.size < 2 or b.size < 2:
        return {"platform": name, "n_covered": int(a.size), "n_absent": int(b.size),
                "note": "one side is too small to contrast"}
    sd = float(np.std(y, ddof=1))
    return {
        "platform": name,
        "n_covered": int(a.size), "mean_covered": round(float(a.mean()), 4),
        "n_absent": int(b.size), "mean_absent": round(float(b.mean()), 4),
        "gap": round(float(a.mean() - b.mean()), 4),
        "gap_in_sd_of_cohort": round(abs(float(a.mean() - b.mean())) / sd, 4),
        "mannwhitney_p": float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
    }


def main(args) -> None:
    splits = load_splits(args.splits_path)
    model_ids = all_subject_ids(splits)
    donors, platforms, has = coverage_masks(Path(args.signature))
    pos = {s: i for i, s in enumerate(donors)}
    missing = [s for s in model_ids if s not in pos]
    if missing:
        raise KeyError(
            f"{len(missing)} modelling donor(s) are absent from the signature roster, e.g. "
            f"{missing[:5]}. The table's denominator is the modelling cohort, so a roster that does "
            "not cover it would report a different denominator than it claims."
        )
    rows = np.array([pos[s] for s in model_ids])
    cov = has[rows]
    targets = load_targets(Path(args.metadata_csv), model_ids, args.outcome)
    y = np.array([targets[s] for s in model_ids], dtype=float)
    finite = np.isfinite(y)
    y, cov, kept = y[finite], cov[finite], [s for s, f in zip(model_ids, finite) if f]

    n_platforms = cov.sum(axis=1)
    # The union the SIGNATURE can use, which is smaller than the union of donors holding an assay
    # wherever a platform's usable subset is narrower than its biospecimen roster. Both counts are
    # real and they answer different questions, so both are emitted and named.
    n_union = int((n_platforms > 0).sum())
    rho = stats.spearmanr(n_platforms, y)
    print(f"{len(kept)} donors with a finite {args.outcome}; platforms carried correlates with it "
          f"at Spearman {rho.statistic:+.4f}, p {rho.pvalue:.4f}\n")
    print(f"{'platform':14s} {'n cov':>6s} {'mean':>9s} {'n abs':>6s} {'mean':>9s} "
          f"{'gap':>8s} {'sd':>6s} {'p':>10s}")
    table = []
    for p_i, name in enumerate(platforms):
        row = platform_row(name, cov[:, p_i], y)
        table.append(row)
        if "gap" in row:
            print(f"{name:14s} {row['n_covered']:>6d} {row['mean_covered']:>+9.4f} "
                  f"{row['n_absent']:>6d} {row['mean_absent']:>+9.4f} {row['gap']:>+8.4f} "
                  f"{row['gap_in_sd_of_cohort']:>6.2f} {row['mannwhitney_p']:>10.2e}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "what": "per-platform ante-mortem coverage against the outcome, over every donor in the "
                "modelling cohort",
        "why": "partial coverage is the normal condition of a cohort; what matters is whether the "
               "donors an assay reached differ from those it did not in the outcome itself, since "
               "then the missingness pattern is a predictor and arms rest on rosters that are not "
               "exchangeable",
        "estimand": "mean outcome among covered donors minus among absent donors, and that "
                    "difference in standard deviations of the whole cohort",
        "not_a_defect": "a selected roster does not invalidate a correlation computed within those "
                        "donors; it bears on comparisons ACROSS arms and on any analysis that "
                        "treats one arm's donors as a sample of the cohort",
        "outcome": args.outcome,
        "n_donors": len(kept),
        "n_donors_carrying_any_platform": n_union,
        "n_donors_carrying_none": int(len(kept) - n_union),
        "union_note": "the donors this SIGNATURE can use; a roster count of donors holding any "
                      "assay is larger wherever a platform ships more donors than a model can use",
        "donors_by_n_platforms": {str(k): int(v) for k, v in
                                  sorted(__import__('collections').Counter(
                                      n_platforms.tolist()).items())},
        "signature": str(args.signature),
        "platforms_carried_vs_outcome": {
            "spearman": round(float(rho.statistic), 4), "p": float(rho.pvalue),
        },
        "per_platform": table,
        "git_commit": git_sha(_ROOT),
    }, indent=1) + "\n")
    print(f"\n[WROTE] {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--signature",
                   default=str(_ROOT / "outputs/canonical/multiassay_signature_per_fold.npz"))
    p.add_argument("--splits-path", default=str(_ROOT / "outputs/splits.json"))
    p.add_argument("--metadata-csv", default=str(_ROOT / "data/metadata_ROSMAP/metadata.csv"))
    p.add_argument("--outcome", default="cogn_global")
    p.add_argument("--out", default=str(_ROOT / "outputs/canonical/coverage_selection_by_platform.json"))
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
