"""Does the moderation-consensus per-cell-type ordering survive an abundance-preserving floor?

THE ARM. The four-method moderation-only consensus ranks cell types by how many genes reach
RRA Storey q < 0.10 in that cell type. Measured against median cells per donor over the 16
cell types present in the tissue, that count correlates at Spearman +0.7314 (p 0.0013), the
companion CCT count at +0.7676 (p 0.0005), and the threshold-free strength statistic
-log10(min RRA p) at +0.6186 (p 0.0106). A count at a threshold inherits power, so the
ordering could be an abundance ranking rather than a substrate result.

THE FLOOR. Built by ``moderation_abundance_floor.py``: one permutation of the donor axis of
the pseudobulk, shared across every cell type and gene, with the cohort table untouched, and
the four moderation methods re-run in full on each permuted draw. That holds cells per donor,
per-(CT, gene) marginals, coverage, cross-cell-type dependence, the pathology-to-cognition
relation and the 148,335-test Storey calibration EXACTLY, and destroys only the alignment
between expression and the two outcome variables. See the arm x variable table in that
module's docstring.

WHAT RRA IS, so the numbers below can be read. Robust rank aggregation (Kolde 2012) asks, per
gene, whether that gene ranks better across the four methods than a random-rank null: the
four p-values become normalized ranks over all 148,335 rows, the sorted ranks are scored
against Beta order statistics, and the per-gene minimum is Bonferroni-corrected across the
four order statistics. It is a RANK statistic, which is why the scoped per-method shuffle is
the null that discriminates: p-combiners saturate at the ~1e-300 clip floor and stop
separating cell types, while the rank basis keeps working. A method returning few tiny
p-values has not "found nothing"; it has hit the clip floor.

STATISTICS SCORED, five per cell type, because they fail differently:

  n_sig_rra_q                    the deployed count, which is what the substrate ranking IS
  n_sig_cct_q                    its CCT companion, the second count the arm's audit scored
  neglog10_min_rra_p             the strength of the single best gene, threshold-free
  n_rra_p_below_arm_threshold    the same count with the DECISION RULE held fixed at the arm's
                                 own realized RRA p cut instead of a global error rate
  neglog10_rra_p_10th_smallest   strength at the 10th-smallest gene, steadier than a minimum

The first three are what the arm's abundance audit measured. The last two come from
``moderation_abundance_floor_aux`` and exist because Storey's q is calibrated globally over
all 148,335 rows, so a null draw can send the entire roster to zero at once and leave the
deployed count with no ordering to compare against. Their threshold is calibrated on the arm
alone and fixed before any floor draw is read.

READING THE FLOOR. If the floor reproduces the observed ordering, the ordering is what power
alone produces. If the floor produces no counts, the count statistic is not self-generating
and the observed correlation with abundance describes power MODULATING a real signal rather
than manufacturing a false one; the fixed-rule and strength statistics then carry the
ordering test. Both outcomes are results. Neither is assumed here.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
LOCO_TABLE = ROOT / "outputs/canonical/interpretability/loco_reporting_table.json"
CONSENSUS = (
    ROOT
    / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "moderation_only_consensus/per_ct_localization.csv"
)
DRAWS_DIR = ROOT / "outputs/canonical/interpretability/moderation_abundance_floor"
OUT = ROOT / "outputs/canonical/interpretability/moderation_abundance_floor_report.json"

# Same precondition the abundance producer carries: the abundance vector must reproduce a
# value this project already reports, or we are reading the wrong roster.
ANCHOR_CELL_TYPE = "Deep-layer intratelencephalic"
ANCHOR_MEDIAN_CELLS = 391.0

# Stored values of the default (unadjusted) arm, reproduced before anything derived from them
# is computed. Another arm has no stored values; its identity draw certifies the arm file.
ARM_EXPECTED = {
    "n_sig_rra_q": 0.7314,
    "n_sig_cct_q": 0.7676,
    "neglog10_min_rra_p": 0.6186,
}

# Cell-type classes, taken verbatim from the section comments in
# src/data/constants.py::CELL_TYPE_ORDER. "Splatter" is a taxonomy leftover row rather than
# a biological class, so it sits in `other` and takes no part in the neuron-versus-glia
# contrast.
CLASS_OF: dict[str, str] = {
    "Astrocyte": "glia",
    "Oligodendrocyte": "glia",
    "Oligodendrocyte precursor": "glia",
    "Committed oligodendrocyte precursor": "glia",
    "Microglia": "glia",
    "Bergmann glia": "glia",
    "Upper-layer intratelencephalic": "neuron",
    "Deep-layer intratelencephalic": "neuron",
    "Deep-layer corticothalamic and 6b": "neuron",
    "Deep-layer near-projecting": "neuron",
    "CGE interneuron": "neuron",
    "MGE interneuron": "neuron",
    "LAMP5-LHX6 and Chandelier": "neuron",
    "Midbrain-derived inhibitory": "neuron",
}

# The two sparse deep-layer projection populations the arm's residual structure rests on.
DEEP_PROJECTION = ("Deep-layer corticothalamic and 6b", "Deep-layer near-projecting")


def load_abundance() -> dict[str, float]:
    """Median cells per donor, from the artifact the LOCO abundance control uses."""
    payload = json.loads(LOCO_TABLE.read_text())

    def find_rows(obj):
        if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "median_cells" in obj[0]:
            return obj
        if isinstance(obj, dict):
            for value in obj.values():
                found = find_rows(value)
                if found:
                    return found
        return None

    rows = find_rows(payload)
    if rows is None:
        raise SystemExit(f"no rows carrying `median_cells` in {LOCO_TABLE}")
    return {row["cell_type"]: float(row["median_cells"]) for row in rows}


# Every statistic scored, and how it is read off a per-cell-type row. The first three are the
# deployed count, its CCT companion and the strength of the single best gene, which is what
# the arm's abundance audit measured. The last two come from `moderation_abundance_floor_aux`
# and exist because Storey's q is a GLOBAL calibration that can send the whole roster to zero
# on a null draw, leaving the deployed count with no ordering to compare. They hold the
# DECISION RULE fixed instead: the arm's own realized RRA p cut, applied identically to every
# draw. They are additions, not replacements.
STATISTIC_READERS = {
    "n_sig_rra_q": lambda r: float(r["n_sig_rra_q"]),
    "n_sig_cct_q": lambda r: float(r["n_sig_cct_q"]),
    "neglog10_min_rra_p": lambda r: -np.log10(float(r["min_rra_p"])),
    "n_rra_p_below_arm_threshold": lambda r: float(r["n_rra_p_below_arm_threshold"]),
    "neglog10_rra_p_10th_smallest": lambda r: -np.log10(float(r["rra_p_10th_smallest"])),
}


def statistics_from_rows(rows: dict[str, dict], present: list[str]) -> dict[str, np.ndarray]:
    """Every readable statistic, in `present` order, from a per-cell-type row map.

    A statistic whose field is absent from the rows is skipped rather than faked, so the
    report degrades to the three deployed statistics when the auxiliary pass has not run.
    """
    out: dict[str, np.ndarray] = {}
    for name, read in STATISTIC_READERS.items():
        try:
            out[name] = np.array([read(rows[c]) for c in present])
        except KeyError:
            continue
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho, or nan when either vector is constant (rho is undefined there).

    A degenerate floor vector (every cell type at zero significant genes) is a real and
    reportable outcome, so it returns nan rather than raising or silently becoming 0.0.
    """
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def _residual_from_abundance_trend(values: np.ndarray, abundance: np.ndarray) -> np.ndarray:
    """Residual of rank(values) on rank(abundance), by least squares over the roster.

    Ranks on both sides so the trend being removed is the monotone one the Spearman
    correlation reports, not a linear fit to raw counts whose scale differs by two orders of
    magnitude across the roster. A constant `values` vector gives all-zero residuals.
    """
    y = stats.rankdata(values)
    x = stats.rankdata(abundance)
    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.zeros_like(y, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    return y - (slope * x + intercept)


def _add_one_p_ge(null: np.ndarray, observed: float) -> float:
    """One-sided add-one empirical p: how often the floor reaches the observed value.

    ``(1 + #{null >= observed}) / (N + 1)``. The minimum attainable value is 1/(N+1); a
    reported p equal to that floor means "no floor draw reached it", never "p is smaller".
    """
    null = np.asarray(null, dtype=float)
    finite = null[np.isfinite(null)]
    n = int(finite.size)
    if n == 0:
        return float("nan")
    return float((1 + int((finite >= observed).sum())) / (n + 1))


def load_draws(draws_dir: Path) -> tuple[dict | None, list[dict]]:
    """Return (identity_draw_or_None, floor_draws), each with its auxiliary fields merged.

    THREE of the five scored statistics live in ``aux.json`` and NONE of them is in a draw's
    own ``summary.json``, so a draw without one cannot be scored. An earlier version said such
    a draw "keeps only its deployed statistics", which was never true downstream: the report
    died on ``KeyError: 'n_rra_p_below_arm_threshold'`` with nothing naming the aux pass. It
    happened for real when the floor run finished at 21 draws and the aux pass had last run at
    six.

    Refusing is right rather than scoring the subset that happens to be complete. The floor's
    n is the whole claim, and a report that silently drops fifteen draws reads exactly like one
    that used them.
    """
    identity = None
    floors: list[dict] = []
    lacking: list[str] = []
    for path in sorted(draws_dir.glob("draw_*/summary.json")):
        payload = json.loads(path.read_text())
        aux_path = path.parent / "aux.json"
        if aux_path.is_file():
            aux = json.loads(aux_path.read_text())["per_cell_type"]
            for row in payload["per_cell_type"]:
                row.update(aux.get(row["cell_type"], {}))
        else:
            lacking.append(path.parent.name)
        if payload.get("is_identity"):
            identity = payload
        else:
            floors.append(payload)
    if lacking:
        raise SystemExit(
            f"{len(lacking)} draw(s) have no aux.json and cannot be scored: "
            f"{', '.join(lacking[:6])}{' ...' if len(lacking) > 6 else ''}\n"
            f"Run scripts/audit/moderation_abundance_floor_aux.py first. It caches the arm's "
            f"absolute RRA threshold in arm_aux.json, so backfilling later draws does NOT "
            f"recalibrate the decision rule on the floor."
        )
    return identity, floors


def rows_of(payload: dict) -> dict[str, dict]:
    return {r["cell_type"]: r for r in payload["per_cell_type"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--strict", action="store_true",
        help="exit non-zero unless the abundance anchor reproduces, the default arm's three "
             "correlations reproduce their stored values, the identity draw reproduces the "
             "arm's per-cell-type counts, and at least one floor draw is present",
    )
    parser.add_argument("--draws-dir", type=Path, default=DRAWS_DIR)
    parser.add_argument("--arm-localization", type=Path, default=CONSENSUS,
                        help="observed-arm per-cell-type localization the draws are compared with")
    parser.add_argument(
        "--out", type=Path, default=OUT,
        help="Where to write the artifact. Overridable so a dry run against synthetic draws "
             "cannot overwrite the canonical one.",
    )
    args = parser.parse_args()
    out_path = args.out

    failures: list[str] = []

    median_cells = load_abundance()
    anchor = median_cells.get(ANCHOR_CELL_TYPE)
    if anchor != ANCHOR_MEDIAN_CELLS:
        raise SystemExit(
            f"PRECONDITION FAILED: {ANCHOR_CELL_TYPE} median cells is {anchor}, expected "
            f"{ANCHOR_MEDIAN_CELLS}. The abundance vector is not the one this project "
            f"reports; refusing to compute anything derived from it."
        )

    arm_rows = {r["cell_type"]: r for r in csv.DictReader(args.arm_localization.open())}
    arm_aux_path = args.draws_dir / "arm_aux.json"
    arm_threshold = None
    if arm_aux_path.is_file():
        arm_aux = json.loads(arm_aux_path.read_text())
        arm_threshold = float(arm_aux["arm_realized_rra_p_threshold"])
        for ct, row in arm_rows.items():
            row.update(arm_aux["per_cell_type"].get(ct, {}))
    present = [c for c in arm_rows if c in median_cells]
    abundance = np.array([median_cells[c] for c in present])
    arm_stats = statistics_from_rows(arm_rows, present)
    expected_for_arm = (
        ARM_EXPECTED if args.arm_localization.resolve() == Path(CONSENSUS).resolve() else {}
    )

    # --- 1. the arm, reproduced from its own primary file -------------------------------
    arm_vs_abundance = {}
    for name, values in arm_stats.items():
        rho, pval = stats.spearmanr(abundance, values)
        arm_vs_abundance[name] = {"spearman": float(rho), "p": float(pval), "n": len(present)}
        expected = expected_for_arm.get(name)
        if expected is not None and abs(float(rho) - expected) > 5e-5:
            failures.append(
                f"arm correlation {name} is {float(rho):+.4f}, stored value {expected:+.4f}"
            )

    identity, floors = load_draws(args.draws_dir)

    # --- 2. the identity draw, which certifies the re-run path is the same measurement ---
    identity_check: dict = {"available": identity is not None}
    if identity is not None:
        irows = rows_of(identity)
        shared = [c for c in arm_rows if c in irows]
        arm_counts = np.array([float(arm_rows[c]["n_sig_rra_q"]) for c in shared])
        id_counts = np.array([float(irows[c]["n_sig_rra_q"]) for c in shared])
        arm_minp = np.array([float(arm_rows[c]["min_rra_p"]) for c in shared])
        id_minp = np.array([float(irows[c]["min_rra_p"]) for c in shared])
        n_exact = int((arm_counts == id_counts).sum())
        identity_check.update({
            "n_cell_types_compared": len(shared),
            "n_sig_rra_q_exact_matches": n_exact,
            "n_sig_rra_q_max_abs_diff": float(np.abs(arm_counts - id_counts).max()),
            "n_sig_rra_q_total_arm": float(arm_counts.sum()),
            "n_sig_rra_q_total_identity": float(id_counts.sum()),
            # min RRA p spans 5e-07 to 1e-03 across the roster, so an absolute or
            # max-normalized difference would be dominated by the largest entry and say
            # nothing about the smallest. Compared per element on the log10 scale, which is
            # the scale the statistic is read on.
            "min_rra_p_max_abs_log10_diff": float(
                np.abs(np.log10(id_minp) - np.log10(arm_minp)).max()
            ),
            "spearman_arm_vs_identity": _spearman(arm_counts, id_counts),
        })
        if n_exact < len(shared):
            identity_check["note"] = (
                "The count is an integer threshold crossing, so a float difference of order "
                "1e-16 in one p-value can move a gene across q < 0.10 and change a count by "
                "one. Read the max abs diff and the Spearman, not only the exact-match count."
            )
    else:
        failures.append("no identity draw (draw_000) on disk")

    # --- 3. the floor --------------------------------------------------------------------
    n_floor = len(floors)
    floor_block: dict = {
        "n_draws": n_floor,
        "empirical_p_floor": (1.0 / (n_floor + 1.0)) if n_floor else None,
        "p_floor_note": (
            "Every empirical p below is add-one, (1 + #{floor >= observed}) / (N + 1). A "
            "value equal to the floor means no floor draw reached the observed value; it is "
            "not evidence for any smaller p."
        ),
    }
    if n_floor == 0:
        failures.append("no floor draws on disk")
    else:
        floor_stats = {name: [] for name in arm_stats}
        for payload in floors:
            frows = rows_of(payload)
            fs = statistics_from_rows(frows, present)
            for name in arm_stats:
                floor_stats[name].append(fs[name])
        floor_arr = {name: np.vstack(v) for name, v in floor_stats.items()}  # [n_draw, 16]

        for name in arm_stats:
            arr = floor_arr[name]
            obs = arm_stats[name]

            rho_floor = np.array([_spearman(abundance, arr[k]) for k in range(n_floor)])
            rho_reprod = np.array([_spearman(obs, arr[k]) for k in range(n_floor)])
            resid_obs = _residual_from_abundance_trend(obs, abundance)
            resid_floor = np.vstack(
                [_residual_from_abundance_trend(arr[k], abundance) for k in range(n_floor)]
            )
            resid_reprod = np.array(
                [_spearman(resid_obs, resid_floor[k]) for k in range(n_floor)]
            )

            def _summ(v: np.ndarray) -> dict:
                f = v[np.isfinite(v)]
                return {
                    "n_defined": int(f.size),
                    "n_undefined": int(v.size - f.size),
                    "mean": float(f.mean()) if f.size else None,
                    "sd": float(f.std(ddof=1)) if f.size >= 2 else None,
                    "min": float(f.min()) if f.size else None,
                    "max": float(f.max()) if f.size else None,
                }

            per_ct = {}
            for i, ct in enumerate(present):
                col = arr[:, i]
                sd = float(col.std(ddof=1)) if n_floor >= 2 else float("nan")
                per_ct[ct] = {
                    "median_cells": float(abundance[i]),
                    "observed": float(obs[i]),
                    "floor_mean": float(col.mean()),
                    "floor_sd": sd,
                    "floor_max": float(col.max()),
                    "z_over_floor": (
                        float((obs[i] - col.mean()) / sd)
                        if np.isfinite(sd) and sd > 0 else None
                    ),
                    "p_add_one": _add_one_p_ge(col, obs[i]),
                    "residual_observed": float(resid_obs[i]),
                    "residual_floor_mean": float(resid_floor[:, i].mean()),
                    "residual_p_add_one": _add_one_p_ge(resid_floor[:, i], resid_obs[i]),
                }

            # Neuron versus glia at matched abundance: the gap in mean abundance-residual.
            neuron_idx = [i for i, c in enumerate(present) if CLASS_OF.get(c) == "neuron"]
            glia_idx = [i for i, c in enumerate(present) if CLASS_OF.get(c) == "glia"]
            gap_obs = float(resid_obs[neuron_idx].mean() - resid_obs[glia_idx].mean())
            gap_floor = resid_floor[:, neuron_idx].mean(axis=1) - resid_floor[
                :, glia_idx
            ].mean(axis=1)

            floor_block[name] = {
                "arm_vs_abundance": arm_vs_abundance[name],
                "floor_vs_abundance": {
                    **_summ(rho_floor),
                    "p_arm_rho_vs_floor_rho": _add_one_p_ge(
                        rho_floor, arm_vs_abundance[name]["spearman"]
                    ),
                    "reading": (
                        "Spearman between the FLOOR's per-cell-type statistic and median "
                        "cells per donor. This is the abundance correlation that power "
                        "alone produces once the biology is gone. Compare it to the arm's; "
                        "the p is a test OF THE DIFFERENCE, the arm's rho scored against "
                        "the floor's own distribution."
                    ),
                },
                "floor_reproduces_the_ordering": {
                    **_summ(rho_reprod),
                    "reference": (
                        "An ordering unrelated to the arm's has expected rho 0 with sd "
                        f"1/sqrt(n-1) = {1.0 / np.sqrt(len(present) - 1):.4f} at n="
                        f"{len(present)}."
                    ),
                },
                "floor_reproduces_the_deviation_from_the_abundance_trend": _summ(resid_reprod),
                "neuron_minus_glia_abundance_residual": {
                    "n_neuron": len(neuron_idx),
                    "n_glia": len(glia_idx),
                    "observed_gap_rank_units": gap_obs,
                    "floor_mean": float(gap_floor.mean()),
                    "floor_sd": float(gap_floor.std(ddof=1)) if n_floor >= 2 else None,
                    "p_add_one": _add_one_p_ge(gap_floor, gap_obs),
                },
                "deep_projection_populations": {
                    ct: per_ct[ct] for ct in DEEP_PROJECTION if ct in per_ct
                },
                "per_cell_type": per_ct,
            }

        # Which cell types clear their OWN floor, on the two graded statistics that stay
        # defined when the deployed count collapses. A cell type clears when no floor draw
        # reached its observed value, so its p sits at the add-one floor. The p cannot
        # discriminate further at this N, which is why the standardized gap is carried
        # beside it and is the quantity to read.
        graded = [
            n for n in ("n_rra_p_below_arm_threshold", "neglog10_rra_p_10th_smallest")
            if n in floor_block
        ]
        if graded:
            p_floor = 1.0 / (n_floor + 1.0)
            clears = {
                name: {
                    ct: r for ct, r in floor_block[name]["per_cell_type"].items()
                    if r["p_add_one"] <= p_floor + 1e-12
                }
                for name in graded
            }
            both = sorted(set.intersection(*[set(v) for v in clears.values()]))
            classes = sorted({CLASS_OF.get(c, "other") for c in present})
            floor_block["clears_its_own_floor"] = {
                "criterion": (
                    "no floor draw reached the cell type's observed value, on BOTH graded "
                    "statistics independently"
                ),
                "statistics_used": graded,
                "n_clearing": len(both),
                "cell_types": both,
                "by_class": {
                    cls: {
                        "n_in_roster": sum(
                            1 for c in present if CLASS_OF.get(c, "other") == cls
                        ),
                        "n_clearing": sum(1 for c in both if CLASS_OF.get(c, "other") == cls),
                        "clearing": [c for c in both if CLASS_OF.get(c, "other") == cls],
                    }
                    for cls in classes
                },
                "median_cells_of_clearing": {
                    c: float(median_cells[c]) for c in both
                },
                "median_cells_of_not_clearing": {
                    c: float(median_cells[c]) for c in present if c not in both
                },
            }

    out = {
        "estimand": (
            "Whether the moderation-consensus per-cell-type ordering survives a floor that "
            "holds cells per donor, coverage and the global test calibration exactly and "
            "destroys the alignment between expression and (gpath, cogn_global)."
        ),
        "roster": f"{len(present)} cell types present in the tissue (median cells per donor >= 1)",
        "arm_realized_rra_p_threshold": arm_threshold,
        "n_present": len(present),
        "n_consensus_rows": len(arm_rows),
        "anchor_check": {
            "cell_type": ANCHOR_CELL_TYPE, "median_cells": anchor, "reproduces": True,
        },
        "floor_construction": (
            "One permutation of the donor axis of the (516, 31, 4785) pseudobulk, shared "
            "across every cell type and gene, cohort table untouched; the four moderation "
            "methods re-run in full per draw. Holds abundance, per-(CT, gene) marginals, "
            "coverage, cross-cell-type dependence, the pathology-to-cognition relation and "
            "the 148,335-test Storey calibration; destroys only the expression-to-outcome "
            "alignment."
        ),
        "identity_reproduction": identity_check,
        "arm_stored_correlations_checked": bool(expected_for_arm),
        "arm_localization": str(args.arm_localization),
        "arm_vs_abundance": arm_vs_abundance,
        "floor": floor_block,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    # --- console report ------------------------------------------------------------------
    print(f"roster {len(present)} present of {len(arm_rows)} consensus rows\n")
    print("ARM vs median cells per donor")
    for name, r in arm_vs_abundance.items():
        print(f"  rho {r['spearman']:+.4f}  p {r['p']:.4f}  n {r['n']}   {name}")

    if identity is not None:
        ic = identity_check
        print(
            f"\nIDENTITY DRAW  n_sig_rra_q exact {ic['n_sig_rra_q_exact_matches']}/"
            f"{ic['n_cell_types_compared']}  max abs diff {ic['n_sig_rra_q_max_abs_diff']:.0f}  "
            f"rho(arm, identity) {ic['spearman_arm_vs_identity']:+.6f}  "
            f"totals {ic['n_sig_rra_q_total_arm']:.0f} vs {ic['n_sig_rra_q_total_identity']:.0f}"
        )

    def fmt(value: float | None, spec: str = "+.4f") -> str:
        """Format a summary entry that is legitimately None when the floor is degenerate."""
        return "undefined" if value is None else format(value, spec)

    if n_floor:
        print(f"\nFLOOR  N = {n_floor} draws, add-one p floor {1 / (n_floor + 1):.4f}")
        for name in arm_stats:
            b = floor_block[name]
            fa, fr = b["floor_vs_abundance"], b["floor_reproduces_the_ordering"]
            print(f"\n  [{name}]")
            print(
                f"    vs abundance   arm {b['arm_vs_abundance']['spearman']:+.4f}   "
                f"floor mean {fmt(fa['mean'])}   sd {fmt(fa['sd'], '.4f')}   "
                f"defined {fa['n_defined']}/{n_floor}   p {fa['p_arm_rho_vs_floor_rho']}"
            )
            print(
                f"    floor reproduces arm ordering   rho mean {fmt(fr['mean'])}   "
                f"sd {fmt(fr['sd'], '.4f')}   defined {fr['n_defined']}/{n_floor}"
            )
            ng = b["neuron_minus_glia_abundance_residual"]
            print(
                f"    neuron minus glia residual   observed {ng['observed_gap_rank_units']:+.3f}"
                f"   floor mean {ng['floor_mean']:+.3f}   p {ng['p_add_one']}"
                f"   (n {ng['n_neuron']} neuronal, {ng['n_glia']} glial)"
            )
            print("    per cell type (observed / floor mean / z / p):")
            for ct, r in sorted(
                b["per_cell_type"].items(), key=lambda kv: -kv[1]["observed"]
            ):
                z = "   n/a" if r["z_over_floor"] is None else f"{r['z_over_floor']:+6.2f}"
                print(
                    f"      {ct:38s} {r['median_cells']:6.0f} cells  "
                    f"{r['observed']:9.3f} / {r['floor_mean']:8.3f}  z {z}  "
                    f"p {r['p_add_one']:.4f}"
                )

    if n_floor and "clears_its_own_floor" in floor_block:
        cf = floor_block["clears_its_own_floor"]
        print(
            f"\nCLEARS ITS OWN FLOOR on both graded statistics: {cf['n_clearing']} of "
            f"{len(present)} present cell types"
        )
        for cls, blk in cf["by_class"].items():
            names = ", ".join(blk["clearing"]) or "none"
            print(f"  {cls:8s} {blk['n_clearing']}/{blk['n_in_roster']}   {names}")

    print(f"\nwrote {out_path}")

    if args.strict:
        if failures:
            for f in failures:
                print(f"STRICT FAILURE: {f}")
            raise SystemExit(1)
        print("strict: all preconditions reproduced")


if __name__ == "__main__":
    main()
