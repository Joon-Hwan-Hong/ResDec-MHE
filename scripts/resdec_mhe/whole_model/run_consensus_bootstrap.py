"""Bootstrap the RESIDUAL rank consensus itself, not just its inputs.

`attention_identifiability.py` and `gradient_identifiability.py` measure how stable each
METHOD's top-5 set is. That is not the reported quantity. The consensus tallies
`top5_counts` across methods, and a tally over several individually-noisy rankings can be
considerably more stable than any one of them, which is the whole reason to take a
consensus. Reporting the input instabilities as though they bounded the output would be
the same category error as reading an argmax share off a top-5 statistic.

Eight of the eleven consensus methods persist per-subject arrays and are resampled here
JOINTLY on a shared subject index, which preserves the between-method dependence. The
three that do not (Wasserstein, CMI, LOCO) are not per-subject decomposable: Wasserstein
is a distributional distance between groups, CMI an information estimate over the cohort,
LOCO a refit. Their recorded votes are held FIXED rather than dropped, so the tally keeps
its real denominator of eleven and only the eight resampleable methods contribute
variance. That makes the reported stability an UPPER bound, and the bound is stated
rather than hidden.

Every method's reduction is anchored against its RECORDED top-5 set before resampling.
Anchoring on the score values alone would not catch a reduction that ranks correctly but
selects a different five.
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from src.analysis.whole_model.method_registry import score_captum  # noqa: E402
from src.analysis.whole_model.occlusion import (  # noqa: E402
    consensus_top_k_stability,
)

ROOT = pathlib.Path(__file__).resolve().parents[3]
N_BOOT = 10000

ATTENTION = {"AttnLRP": "attnlrp", "GMAR": "gmar", "GAF AF": "gaf_af",
             "GAF AGF": "gaf_agf", "GAF GF": "gaf_gf"}
GRADIENT = {
    "IG": ("captum_ig/composite_attributions.npz",
           "captum_ig/composite_attribution_summary.json"),
    "GradientSHAP": ("captum_robustness/gradientshap_attributions.npz",
                     "captum_robustness/gradientshap_attribution_summary.json"),
    "SmoothGrad": ("captum_robustness/smoothgrad_attributions.npz",
                   "captum_robustness/smoothgrad_attribution_summary.json"),
}
FIXED_METHODS = ("Wasserstein", "CMI", "LOCO")


def _cell_type_order() -> list[str]:
    from src.data.constants import CELL_TYPE_ORDER

    return list(CELL_TYPE_ORDER)


# The composite target lives at the top of the interpretability tree; the two residual
# targets hang off `cogn_residual/<target>/`. Same producers, same file names.
TARGET_ROOTS = {
    "composite": "outputs/canonical/interpretability",
    "multi_axis": "outputs/canonical/cogn_residual/multi_axis/interpretability",
    "gpath_only": "outputs/canonical/cogn_residual/gpath_only/interpretability",
}


def build_per_subject(target: str, cts: list[str]) -> dict[str, np.ndarray]:
    """Return {method: [N, C] per-subject score}, columns aligned to ``cts``."""
    base = ROOT / TARGET_ROOTS[target]
    out: dict[str, np.ndarray] = {}

    with np.load(
        base / "attention_attribution/per_subject_attribution.npz", allow_pickle=True
    ) as z:
        for label, readout in ATTENTION.items():
            # Absolute value is the registry's definition, not a safeguard: attnlrp is
            # signed and its signed mean differs from its scored mean by 30 to 60%.
            out[label] = np.abs(np.asarray(z[readout], dtype=np.float64))

    for label, (npz_rel, json_rel) in GRADIENT.items():
        summary = json.loads((base / json_rel).read_text())
        recorded = score_captum(summary)
        with np.load(base / npz_rel, allow_pickle=True) as z:
            attr = np.abs(np.asarray(z["attributions"], dtype=np.float64))
        per_gene_mean = attr.mean(axis=0)
        lists = summary["top_genes_per_cell_type"]
        ks = {c: len(g) for c, g in lists.items() if g}
        cols = np.full((attr.shape[0], len(cts)), np.nan)
        for cell_type, k in ks.items():
            j = cts.index(cell_type)
            sel = np.argsort(-per_gene_mean[j])[:k]
            cols[:, j] = attr[:, j, :][:, sel].mean(axis=1)
            got, want = float(cols[:, j].mean()), recorded[cell_type]
            if abs(got - want) / max(abs(want), 1e-30) > 1e-5:
                raise SystemExit(
                    f"{target}/{label}/{cell_type}: reduction {got:.6e} does not "
                    f"reproduce recorded {want:.6e}"
                )
        out[label] = cols
    return out


def top5(scores: np.ndarray, cts: list[str]) -> set[str]:
    finite = np.where(np.isfinite(scores))[0]
    order = finite[np.argsort(-scores[finite])][:5]
    return {cts[i] for i in order}


def bootstrap_tally(
    per_subject: dict[str, np.ndarray],
    observed_sets: dict[str, set[str]],
    fixed: Counter,
    cts: list[str],
    *,
    n_methods_total: int,
    n_held_fixed: int,
) -> dict:
    """Adapter over `consensus_top_k_stability`, which owns the tally logic and its guards.

    Only the name-to-index mapping and the reporting shape live here. Keeping a second
    copy of the bootstrap in a scratchpad script is how the thirteen path-table
    restatements happened, and this file is not going to add a fourteenth.
    """
    res = consensus_top_k_stability(
        per_subject,
        k=5,
        fixed_votes={cts.index(c): v for c, v in fixed.items()},
        n_boot=N_BOOT,
        seed=42,
        report_set_sizes=(1, 3, 5),
    )
    counts = res["observed_counts"]
    order = np.argsort(-counts, kind="stable")
    leaders = [cts[i] for i in res["observed_leaders"]]
    return {
        "n_methods_total": n_methods_total,
        "n_resampled": len(per_subject),
        "n_held_fixed": n_held_fixed,
        "observed_top3": [cts[i] for i in order[:3]],
        "observed_counts": [int(counts[i]) for i in order[:3]],
        "observed_leaders": leaders,
        "observed_is_tied": res["observed_is_tied"],
        "consensus_top1": leaders[0] if len(leaders) == 1 else "/".join(leaders),
        "p_strict_lead": {c: float(res["p_strict_lead"][cts.index(c)]) for c in leaders},
        "p_at_least_tied": {
            c: float(res["p_at_least_tied"][cts.index(c)]) for c in leaders
        },
        "p_any_tie_at_top": res["p_any_tie_at_top"],
        "set_exact": {str(k): v for k, v in res["set_exact"].items()},
        # True where the OBSERVED set of that size is itself decided by a boundary tie,
        # so its low stability is an ambiguity in the point estimate and not sampling.
        "observed_set_ambiguous": {
            str(k): v for k, v in res["observed_set_ambiguous"].items()
        },
    }


def main() -> None:
    cts = _cell_type_order()
    report: dict[str, dict] = {}

    for target in TARGET_ROOTS:
        heat = (
            ROOT / TARGET_ROOTS[target]
            / "figures/consensus_heatmap/consensus_heatmap_data.json"
        )
        if not heat.exists():
            print(f"  {target}: no consensus artifact yet, skipping")
            continue
        rec = json.loads(heat.read_text())
        # `rank_consensus_methods` postdates the registry centralisation, so an
        # artifact written before it carries only `methods`. gpath_only is currently
        # the older shape because its rebuild is still gated on the CMI bootstrap.
        methods = list(rec.get("rank_consensus_methods") or rec["methods"])

        # ANCHOR on `top5_counts`, which spans the FULL roster in both artifact shapes.
        # NOT on `ranks`: in the pre-centralisation shape that dict is truncated to the
        # figure's display rows and stores null elsewhere, so a cell type outside the
        # displayed ten is indistinguishable there from one no method ranked. Reading
        # membership off it counts on the retained rows and so conditions on the
        # figure's own selection, which is exactly what the newer artifact's
        # `selection_note` says never to do.
        recorded_counts = Counter(rec["top5_counts"])

        per_subject = build_per_subject(target, cts)
        observed_sets = {m: top5(arr.mean(axis=0), cts) for m, arr in per_subject.items()}

        # A truncated artifact cannot support a full-roster anchor at all: gpath_only's
        # records 10 of 31 cell types and its tally sums to 48 of the 55 placements
        # eleven methods cast, so seven votes are simply absent. Fall back to the
        # EIGHT-method consensus, which is self-contained in the per-subject arrays and
        # needs no artifact. It answers a narrower question and is labelled as such.
        n_expected = 5 * len(methods)
        truncated = sum(recorded_counts.values()) != n_expected
        if truncated:
            print(f"  {target}: artifact truncated ({len(recorded_counts)} cell types, "
                  f"{sum(recorded_counts.values())} of {n_expected} votes). "
                  f"Falling back to the {len(per_subject)}-method self-contained arm.")
            report[target] = bootstrap_tally(
                per_subject, observed_sets, Counter(), cts,
                n_methods_total=len(per_subject), n_held_fixed=0,
            )
            report[target]["artifact_truncated"] = True
            report[target]["artifact_votes_recorded"] = sum(recorded_counts.values())
            report[target]["artifact_votes_expected"] = n_expected
            continue

        # The three non-resampleable methods contribute by SUBTRACTION rather than by
        # a second read: their votes are whatever the recorded full-roster tally has
        # left once the eight reproduced ones are removed. A negative residual would
        # mean the eight do not match the votes the builder actually cast, so this is
        # the anchor as well as the construction.
        fixed = Counter(recorded_counts)
        for s in observed_sets.values():
            fixed.subtract({c: 1 for c in s})
        negative = {c: v for c, v in fixed.items() if v < 0}
        if negative:
            print(f"  {target}: ANCHOR FAILED, negative residual votes {negative}")
            continue
        fixed = Counter({c: v for c, v in fixed.items() if v > 0})
        n_fixed_votes = sum(fixed.values())
        expected = 5 * len([m for m in methods if m in FIXED_METHODS])
        if n_fixed_votes != expected:
            print(f"  {target}: ANCHOR FAILED, residual holds {n_fixed_votes} votes, "
                  f"expected {expected} from {FIXED_METHODS}")
            continue

        report[target] = bootstrap_tally(
            per_subject, observed_sets, fixed, cts,
            n_methods_total=len(methods),
            n_held_fixed=len(methods) - len(per_subject),
        )
        report[target]["artifact_truncated"] = False

    print(f"{'target':<12}{'meth':>5}{'resamp':>7}  {'consensus leader':<28}"
          f"{'strict':>8}{'>=tied':>8}{'tie@top':>9}{'set@3':>8}{'set@5':>8}")
    for t, r in report.items():
        lead = r["consensus_top1"] + (" (TIE)" if r["observed_is_tied"] else "")
        strict = min(r["p_strict_lead"].values())
        tied = min(r["p_at_least_tied"].values())
        print(f"{t:<12}{r['n_methods_total']:>5}{r['n_resampled']:>7}  {lead[:28]:<28}"
              f"{strict:>8.3f}{tied:>8.3f}{r['p_any_tie_at_top']:>9.3f}"
              f"{r['set_exact']['3']:>8.3f}{r['set_exact']['5']:>8.3f}")
        note = "  ARTIFACT TRUNCATED" if r.get("artifact_truncated") else ""
        amb = [k for k, v in r.get("observed_set_ambiguous", {}).items() if v]
        amb_s = f"  set sizes decided by a TIE: {amb}" if amb else ""
        print(f"    observed top3: {r['observed_top3']} counts={r['observed_counts']}"
              f"  ({r['n_held_fixed']} held fixed){note}{amb_s}")

    out = ROOT / "outputs/canonical/interpretability/whole_model/consensus_bootstrap/consensus_bootstrap.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
