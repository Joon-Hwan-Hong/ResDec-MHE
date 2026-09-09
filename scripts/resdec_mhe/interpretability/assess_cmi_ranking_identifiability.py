"""Assess whether the per-cell-type CMI ranking is identifiable ON A GIVEN TARGET.

IDENTIFIABILITY IS A PROPERTY OF THE TARGET, NOT OF THE COHORT SIZE, and this script
exists to measure it per target rather than settle it once. Measured at the SAME n=516
with the same 200 Politis-Romano subsamples at m=400: the COMPOSITE (raw cogn_global)
target gives a NEGATIVE implied true between-cell-type variance (-2.69e-04) with 0 of
465 pairs separating, while the multi_axis RESIDUAL target gives a POSITIVE one
(+2.92e-04) with 71 of 465 separating. On the composite every cell type sits near CMI
0.20 so there is nothing to separate; residualizing pathology out removes that shared
component and the remainder varies by cell type. Reusing one target's verdict on
another silently deletes a method that carries real signal (EXP-123, D357).

The cross-method consensus scores cell types on
``conditional_mi_given_pathology`` and turns that into a RANK. A rank is only
meaningful if the between-cell-type spread of the estimates exceeds the
estimation error of a single estimate. This script tests that directly from the
subsample-bootstrap artifact, so it needs no new bootstrap run.

Three independent readouts, because no single one of them is conclusive alone:

1. PAIRWISE RESOLVABILITY. The fraction of cell-type pairs whose 95% CIs do not
   overlap. This is a marginal statement and deliberately not the only readout:
   CI overlap does not by itself bound rank stability, because noise shared
   across cell types can cancel in a ranking.

2. VARIANCE DECOMPOSITION. The observed between-cell-type variance minus the
   mean per-cell-type estimation variance gives the implied TRUE between-cell-type
   variance. The Politis-Romano subsample SD is converted to the full-sample SE
   by the ``sqrt(m/n)`` scaling the producer itself applies. A NEGATIVE implied
   variance means the spread among the point estimates is smaller than pure
   estimation noise would produce, i.e. no detectable between-cell-type signal.

3. PREDICTED REPLICATE CORRELATION. The reliability implies the correlation two
   independent replicates of the whole 31-vector should show. Comparing that
   prediction against an OBSERVED correlation between two real vintages of the
   artifact discriminates the two explanations for a low observed correlation:
   a noise-dominated estimator predicts it, whereas a genuine change in the
   underlying quantity does not have to.

Reads only existing artifacts and writes one JSON summary. It scores whichever
field the consensus scores, passed explicitly rather than assumed, so that a
change of scored field cannot silently invalidate the conclusion.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

logger = logging.getLogger(__name__)

_DEFAULT_BOOTSTRAP = (
    "outputs/canonical/interpretability/ct_ranking_nulls/"
    "cmi_subsample_bootstrap_ci.json"
)
_DEFAULT_OUT = (
    "outputs/canonical/interpretability/whole_model/cmi_identifiability/"
    "cmi_ranking_identifiability.json"
)
# 95% normal quantile spread, used only to convert a CI width back to an SE for
# the artifacts that report a CI but no SD.
_CI95_WIDTH_IN_SE = 2 * 1.959963984540054


def _load_per_ct_field(path: Path, field: str) -> dict[str, float]:
    """Return ``{cell_type: value}`` for ``field`` from a per-cell-type JSON."""
    payload = json.loads(path.read_text())
    if "per_cell_type" not in payload:
        raise ValueError(
            f"{path} has no 'per_cell_type' block, so it is not a per-cell-type "
            f"summary; top-level keys are {sorted(payload)}"
        )
    out: dict[str, float] = {}
    for entry in payload["per_cell_type"]:
        if field not in entry:
            raise ValueError(
                f"{path} per-cell-type records carry no {field!r}; available "
                f"fields are {sorted(entry)}"
            )
        out[entry["cell_type"]] = float(entry[field])
    return out


def _standard_errors(bootstrap: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (cell types, observed estimates, full-sample SEs).

    The subsample SD is the SD of an ``m``-of-``n`` estimate, so it is converted
    to the ``n``-sample SE by ``sqrt(m/n)``, which is the same scaling the
    producer applies to build its Politis-Romano interval.
    """
    per_ct = bootstrap["per_ct"]
    n_sub = bootstrap.get("n_subsample")
    n_subj = bootstrap.get("n_subjects")
    if n_sub is None or n_subj is None:
        raise ValueError(
            "bootstrap artifact must carry 'n_subsample' and 'n_subjects' to "
            "convert a subsample SD into a full-sample SE; got "
            f"n_subsample={n_sub!r}, n_subjects={n_subj!r}"
        )
    scale = float(np.sqrt(n_sub / n_subj))
    # THE FIELD NAME IS A TRAP AND IT HAS ALREADY CAUGHT ONE PRODUCER. The artifact stores
    # `scale_m_over_n`, which despite its name holds sqrt(m/n), while the un-rooted ratio sits
    # beside it as `m_over_n`. `scripts/archive/scratchpad_elevated/cmi_resid/analyse.py` read the
    # first as m/n and square-rooted it again, scaling by (m/n)^(1/4); that is where EXP-126's
    # implied variance of -2.446e-05 comes from, against +4.030e-06 under this scaling. Pinning the
    # meaning here means a future artifact that stores the ratio under that name refuses rather than
    # silently producing a fourth root.
    stored = bootstrap.get("scale_m_over_n")
    if stored is not None and abs(float(stored) - scale) > 1e-6:
        raise ValueError(
            f"the artifact's 'scale_m_over_n' is {float(stored):.7f} where sqrt(n_subsample/"
            f"n_subjects) is {scale:.7f}. That field holds a SQUARE ROOT despite its name, and the "
            f"un-rooted ratio is stored separately as 'm_over_n'. A mismatch means the field's "
            f"meaning has changed, so refusing rather than guessing which one this is."
        )
    cell_types = [
        ct for ct in per_ct if per_ct[ct].get("subsample_std") is not None
    ]
    if not cell_types:
        raise ValueError(
            "no cell type in the bootstrap artifact carries a 'subsample_std', "
            "so no estimation SE can be recovered"
        )
    observed = np.array(
        [float(per_ct[ct]["observed_cmi"]) for ct in cell_types], dtype=np.float64
    )
    se = scale * np.array(
        [float(per_ct[ct]["subsample_std"]) for ct in cell_types], dtype=np.float64
    )
    return cell_types, observed, se


def _pairwise_resolvability(
    per_ct: dict, cell_types: list[str], lo_key: str, hi_key: str
) -> dict:
    """Count cell-type pairs whose CIs do not overlap."""
    usable = [
        ct for ct in cell_types
        if per_ct[ct].get(lo_key) is not None and per_ct[ct].get(hi_key) is not None
    ]
    separated = 0
    total = 0
    for a, b in combinations(usable, 2):
        total += 1
        if (
            per_ct[a][hi_key] < per_ct[b][lo_key]
            or per_ct[b][hi_key] < per_ct[a][lo_key]
        ):
            separated += 1
    widths = np.array(
        [per_ct[ct][hi_key] - per_ct[ct][lo_key] for ct in usable], dtype=np.float64
    )
    return {
        "interval": f"{lo_key}..{hi_key}",
        "n_cell_types": len(usable),
        "n_pairs": total,
        "n_pairs_separated": separated,
        "frac_pairs_separated": (separated / total) if total else None,
        "ci_width_median": float(np.median(widths)),
        "ci_width_min": float(widths.min()),
        "ci_width_max": float(widths.max()),
    }


def assess(
    bootstrap_path: Path,
    scored_field: str,
    vintage_paths: dict[str, Path] | None = None,
) -> dict:
    """Assess identifiability of the per-cell-type ranking. Returns a summary."""
    bootstrap = json.loads(bootstrap_path.read_text())
    per_ct = bootstrap["per_ct"]
    cell_types, observed, se = _standard_errors(bootstrap)

    var_observed = float(observed.var(ddof=1))
    var_noise = float(np.mean(se**2))
    var_true = var_observed - var_noise
    # Reliability is a variance RATIO and cannot exceed [0, 1]; a negative
    # implied true variance is reported as-is AND clipped for the prediction,
    # because the informative fact is that it went negative, not its magnitude.
    reliability_raw = var_true / var_observed if var_observed > 0 else None
    reliability = (
        float(min(max(reliability_raw, 0.0), 1.0))
        if reliability_raw is not None else None
    )
    rho_se = 1.0 / np.sqrt(len(cell_types) - 1)

    summary: dict = {
        "bootstrap_artifact": str(bootstrap_path),
        "scored_field": scored_field,
        "n_boot": bootstrap.get("n_boot"),
        "n_subjects": bootstrap.get("n_subjects"),
        "n_subsample": bootstrap.get("n_subsample"),
        "bootstrap_method": bootstrap.get("method"),
        "n_cell_types": len(cell_types),
        "estimation_se": {
            "median": float(np.median(se)),
            "min": float(se.min()),
            "max": float(se.max()),
        },
        "variance_decomposition": {
            "between_cell_type_variance_observed": var_observed,
            "mean_estimation_variance": var_noise,
            "implied_true_between_cell_type_variance": var_true,
            "implied_true_variance_is_negative": bool(var_true < 0),
            "noise_sd_over_observed_sd": float(
                np.sqrt(var_noise) / np.sqrt(var_observed)
            ) if var_observed > 0 else None,
        },
        "reliability": {
            "raw": reliability_raw,
            "clipped_to_unit_interval": reliability,
            "predicted_replicate_correlation": reliability,
            "spearman_se_at_this_n": float(rho_se),
        },
        "pairwise_resolvability": [
            _pairwise_resolvability(per_ct, cell_types, "ci_pr_lo", "ci_pr_hi"),
            _pairwise_resolvability(per_ct, cell_types, "ci_se_lo", "ci_se_hi"),
        ],
    }

    if vintage_paths:
        vintages = {
            name: _load_per_ct_field(path, scored_field)
            for name, path in vintage_paths.items()
        }
        # The bootstrap's own observed values identify WHICH vintage it was run
        # on, so a later refresh cannot be silently compared against the wrong
        # interval widths.
        boot_obs = dict(zip(cell_types, observed, strict=True))
        matches = {
            name: sum(
                1 for ct in cell_types
                if ct in vals and abs(vals[ct] - boot_obs[ct]) < 1e-12
            )
            for name, vals in vintages.items()
        }
        summary["bootstrap_vintage_match"] = {
            "n_cell_types_matched_exactly": matches,
            "note": (
                "the vintage whose count equals n_cell_types is the one the "
                "bootstrap intervals describe; comparisons against any other "
                "vintage borrow those widths"
            ),
        }
        names = sorted(vintages)
        pairs = []
        for a, b in combinations(names, 2):
            shared = [ct for ct in cell_types if ct in vintages[a] and ct in vintages[b]]
            va = np.array([vintages[a][ct] for ct in shared])
            vb = np.array([vintages[b][ct] for ct in shared])
            rho = float(spearmanr(va, vb).statistic)
            shift = np.abs(va - vb)
            widths = np.array(
                [per_ct[ct]["ci_pr_hi"] - per_ct[ct]["ci_pr_lo"] for ct in shared]
            )
            pairs.append({
                "vintages": [a, b],
                "n_cell_types": len(shared),
                "observed_spearman": rho,
                "predicted_spearman_from_reliability": reliability,
                "deviation_in_spearman_se": (
                    abs(rho - reliability) / rho_se if reliability is not None else None
                ),
                "abs_shift_median": float(np.median(shift)),
                "abs_shift_max": float(shift.max()),
                "n_cell_types_whose_shift_exceeds_own_ci_width": int(
                    (shift > widths).sum()
                ),
                "shift_over_ci_width_median": float(np.median(shift / widths)),
            })
        summary["vintage_comparisons"] = pairs

    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bootstrap", default=_DEFAULT_BOOTSTRAP)
    p.add_argument(
        "--scored-field", default="conditional_mi_given_pathology",
        help="the per-cell-type field the consensus ranks on",
    )
    p.add_argument(
        "--vintage", action="append", default=None, metavar="NAME=PATH",
        help="a per-cell-type summary to compare, repeatable",
    )
    p.add_argument("--out-path", default=_DEFAULT_OUT)
    return p


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = build_parser().parse_args()
    vintage_paths = None
    if args.vintage:
        vintage_paths = {}
        for item in args.vintage:
            if "=" not in item:
                raise ValueError(
                    f"--vintage expects NAME=PATH; got {item!r}"
                )
            name, _, path = item.partition("=")
            vintage_paths[name] = Path(path)

    summary = assess(Path(args.bootstrap), args.scored_field, vintage_paths)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))

    vd = summary["variance_decomposition"]
    pr = summary["pairwise_resolvability"][0]
    logger.info(
        "scored field %s over %d cell types", summary["scored_field"],
        summary["n_cell_types"],
    )
    logger.info(
        "  estimation SE median %.5f; between-CT observed SD %.5f",
        summary["estimation_se"]["median"],
        np.sqrt(vd["between_cell_type_variance_observed"]),
    )
    logger.info(
        "  implied true between-CT variance %.3e (negative=%s); noise/observed SD %.2f",
        vd["implied_true_between_cell_type_variance"],
        vd["implied_true_variance_is_negative"],
        vd["noise_sd_over_observed_sd"],
    )
    logger.info(
        "  pairs with separated CIs: %d/%d (%s)",
        pr["n_pairs_separated"], pr["n_pairs"], pr["interval"],
    )
    logger.info(
        "  reliability %.4f -> predicted replicate rho %.3f",
        summary["reliability"]["raw"],
        summary["reliability"]["predicted_replicate_correlation"],
    )
    for cmp_ in summary.get("vintage_comparisons", []):
        logger.info(
            "  %s vs %s: observed rho %.4f, %.2f SE from prediction; "
            "%d/%d cell types shift beyond their own CI",
            cmp_["vintages"][0], cmp_["vintages"][1], cmp_["observed_spearman"],
            cmp_["deviation_in_spearman_se"],
            cmp_["n_cell_types_whose_shift_exceeds_own_ci_width"],
            cmp_["n_cell_types"],
        )
    logger.info("Wrote %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
