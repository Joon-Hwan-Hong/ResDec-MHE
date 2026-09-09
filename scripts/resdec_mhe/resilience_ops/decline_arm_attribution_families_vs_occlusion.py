"""Does a SECOND instrument agree with the occlusion about which cell types carry DECLINE?

THE ASYMMETRY THIS CLOSES. The decline arm's cell-type ordering rests on ONE instrument, a
leave-one-cell-type-out occlusion, where the level arm's ordering has been read by an occlusion, an
attention family, an integrated-gradients family and a GradientSHAP/SmoothGrad family. A single
instrument saying decline and level rely on different cell types is the weakest form the claim can
take, and the fix is not a caveat: it is running the other producers on the ante-mortem-supervised
checkpoints, which are fully parameterised and need only argument plumbing.

WHAT IS COMPARED, AND IN WHICH DIRECTION. The occlusion's per-cell-type quantity is
``delta_r2_vs_canonical``: how much accuracy is LOST when that cell type is zeroed, so the value is
NEGATIVE for a cell type the prediction relies on and lower means more relied on. Every attribution
family reports a non-negative IMPORTANCE, where higher means more relied on. Both are therefore put
into one DELTA-LIKE orientation here, importance entering as its negation, so a POSITIVE Spearman
always means the two instruments agree about the ordering and the same top-k helper serves both.

THE CONTROL IS THE SAME COMPARISON WITH THE TARGET HELD FIXED. A cross-instrument agreement has no
natural scale: an occlusion removes a cell type and re-scores, an attention readout weights a softmax
over cell types, and a gradient family integrates an input-times-gradient. These need not agree even
on one target. So every family is run TWICE, once against the decline arm's occlusion and once
against the LEVEL arm's, using each arm's own artifacts. The level column is what agreement this pair
of instruments reaches when the phenotype does not change, and the decline column is only readable
beside it.

AND THE GRADIENT FAMILIES CARRY A KNOWN CONFOUND, WHICH IS MEASURED HERE RATHER THAN ASSUMED. Under
the zero reference point the input term IS the expression, so an attribution magnitude ranks cell
types largely by how many cells they have (measured at rho about +0.94 on the level arm's gene-level
artifact). Every family is therefore also correlated against the roster's own abundance vector, from
the project's coverage measurement, so a family that turns out to be an abundance ranking is not read
as a biological second opinion.

THE PRESENT ROSTER IS THE READING. "31 cell types" is 16 present plus 15 whose median donor has zero
cells; every instrument sits near zero on those 15 and they rank together for want of anything to
rank, which inflates every agreement in the table. Both rosters are computed and the 16 is the one to
read.

RUN: .venv/bin/python -u \
     scripts/resdec_mhe/resilience_ops/decline_arm_attribution_families_vs_occlusion.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.decline_vs_level_celltypes import (  # noqa: E402
    agreement,
    gap,
    load,
    median_zero_cell_types,
    topk_overlap,
)

_DECLINE = _ROOT / "outputs/canonical/cogn_residual/panel_slope_cogn_global/interpretability"
_LEVEL = _ROOT / "outputs/canonical/interpretability"

# The two arms' occlusion orderings, the reference each family is read against. Same producer, same
# field, each on its own cohort (468 donors with three or more dated visits, against 516).
OCCLUSION = {
    "decline": _DECLINE / "loco/loco_per_celltype.json",
    "level": _LEVEL / "whole_model/loco/loco_per_celltype.json",
    "decline_seed21": _DECLINE / "loco_seed21/loco_per_celltype.json",
}
OCCLUSION_FIELD = "delta_r2_vs_canonical"

# The arms every family is read on. ``decline_seed21`` is the SAME phenotype through a retrain and
# supplies the floor; it is optional, and a family absent there is reported as unrun rather than
# quietly dropping the floor column.
ARMS = ("decline", "level", "decline_seed21")

# Where each family's per-cell-type summary lives, per arm. The level arm's trio sits under
# whole_model/ because that tree is the one regenerated whole beside its two structural floors, which
# is the arm the decline trio was built to mirror.
_ATTENTION_FILE = "attention_attribution_summary.json"
SUMMARIES: dict[str, dict[str, Path]] = {
    "attention": {
        "decline": _DECLINE / "attention_attribution" / _ATTENTION_FILE,
        "level": (_LEVEL / "whole_model/attention_family/rosmap/attention_attribution"
                  / _ATTENTION_FILE),
        "decline_seed21": _DECLINE / "attention_attribution_seed21" / _ATTENTION_FILE,
    },
    "ig": {
        "decline": _DECLINE / "gradient_trio/captum_ig/composite_attribution_summary.json",
        "level": (_LEVEL / "whole_model/gradient_trio/rosmap/captum_ig"
                  / "composite_attribution_summary.json"),
        "decline_seed21": _DECLINE / "gradient_trio_seed21/captum_ig"
                                     / "composite_attribution_summary.json",
    },
    "gradientshap": {
        "decline": (_DECLINE / "gradientshap_smoothgrad"
                    / "gradientshap_attribution_summary.json"),
        "level": (_LEVEL / "whole_model/gradient_trio/rosmap/captum_robustness"
                  / "gradientshap_attribution_summary.json"),
        "decline_seed21": (_DECLINE / "gradientshap_smoothgrad_seed21"
                           / "gradientshap_attribution_summary.json"),
    },
    "smoothgrad": {
        "decline": (_DECLINE / "gradientshap_smoothgrad"
                    / "smoothgrad_attribution_summary.json"),
        "level": (_LEVEL / "whole_model/gradient_trio/rosmap/captum_robustness"
                  / "smoothgrad_attribution_summary.json"),
        "decline_seed21": (_DECLINE / "gradientshap_smoothgrad_seed21"
                           / "smoothgrad_attribution_summary.json"),
    },
}

# The five per-cell-type readouts one attention run writes. AttnLRP is the only signed one and the
# summary already takes its magnitude, so all five arrive as importances.
ATTENTION_READOUTS = ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf")

# THE STRUCTURAL FLOORS, and they decide whether a family is usable as a second opinion at all. Each
# is the SAME attribution recomputed on an input whose biological structure is destroyed and whose
# stated marginal is preserved. A family whose observed ordering is reproduced by its own floor is
# not reading biology, so its agreement with anything else is a property of the instrument. Both
# producers write a floor to a SIBLING directory suffixed ``_shuffle_<kind>``, which is what makes
# this a path derivation rather than a second table to keep in step.
SHUFFLE_KINDS = ("gene_axis", "marginal_matched")


def floor_path(observed: Path, kind: str) -> Path:
    """The sibling directory one structural-floor arm of ``observed`` writes to."""
    return observed.parent.with_name(f"{observed.parent.name}_shuffle_{kind}") / observed.name

# The project's own per-cell-type coverage measurement, for the abundance check. Computed on the
# parent 516-donor cohort; the decline arm is a 468-donor SUBSET of it with folds preserved, so the
# roster's abundance ORDER is the same measurement for both arms and the rank statistic below is
# unaffected by the 48 donors that carry no slope.
COVERAGE = _LEVEL / "ct_coverage_full_cohort.json"

OUT = _ROOT / "outputs/canonical/decline_arm_attribution_families_vs_occlusion.json"

# The sparse SST/NPY/NOS1 population the manuscript leads on. Named here because its rank is the one
# specific cell-type claim the decline arm has already been read as moving, so it is pulled out of the
# rank table rather than left for a reader to find.
HEADLINE_CELL_TYPE = "Splatter"


def attention_orderings(path: Path) -> dict[str, dict[str, float]]:
    """One delta-like score dict per attention readout, from one attention summary."""
    summary = json.loads(path.read_text())
    out: dict[str, dict[str, float]] = {}
    for readout in ATTENTION_READOUTS:
        rows = summary[readout]["rank_by_mean_importance"]
        out[f"attention_{readout}"] = {
            r["cell_type"]: -float(r["mean_importance"]) for r in rows
        }
    return out


def gradient_ordering(path: Path) -> dict[str, float]:
    """The delta-like score dict from an IG / GradientSHAP / SmoothGrad summary."""
    rows = json.loads(path.read_text())["cell_types_ranked_by_total_attribution"]
    return {r["cell_type"]: -float(r["total_abs_attribution"]) for r in rows}


def abundance_ordering() -> dict[str, float]:
    """Delta-like abundance: the negated median cells per donor, so more abundant ranks first."""
    per_ct = json.loads(COVERAGE.read_text())["per_ct"]
    return {c: -float(v["median_cells"]) for c, v in per_ct.items()}


def families_for_arm(arm: str, *, shuffle: str | None = None) -> dict[str, dict[str, float]]:
    """Every attribution family present on disk for one arm, as delta-like score dicts.

    ``shuffle`` selects a structural-floor arm instead of the observed one, by the sibling-directory
    derivation the producers themselves use.

    A family whose producer has not been run for this arm is SKIPPED rather than faked, and the
    caller reports which. An absent artifact is an unrun producer, never a measured zero.
    """
    out: dict[str, dict[str, float]] = {}
    for family, paths in SUMMARIES.items():
        path = paths[arm] if shuffle is None else floor_path(paths[arm], shuffle)
        if not path.exists():
            continue
        if family == "attention":
            out.update(attention_orderings(path))
        else:
            out[family] = gradient_ordering(path)
    return out


def _fmt(entry: dict | None) -> str:
    """One agreement cell: the estimate with its bootstrap interval, or that it was not run."""
    if entry is None:
        return "not run"
    return (f"{entry['spearman']:+.4f} "
            f"[{entry['ci95'][0]:+.3f},{entry['ci95'][1]:+.3f}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    occ = {arm: load(path, OCCLUSION_FIELD)
           for arm, path in OCCLUSION.items() if path.exists()}
    fams = {arm: families_for_arm(arm) for arm in ARMS}
    floors = {(arm, kind): families_for_arm(arm, shuffle=kind)
              for arm in ARMS for kind in SHUFFLE_KINDS}
    abundance = abundance_ordering()

    shared = sorted(set(occ["decline"]) & set(occ["level"]) & set(abundance))
    for arm, by_family in fams.items():
        for name, scores in by_family.items():
            missing = [c for c in shared if c not in scores]
            if missing:
                raise RuntimeError(
                    f"{arm}/{name} carries no score for {len(missing)} cell type(s) the occlusion "
                    f"does (e.g. {missing[:3]}); an ordering comparison over a partial roster is "
                    f"not like for like")
    mz = median_zero_cell_types()
    present = [c for c in shared if c not in mz]
    rosters = {"present_16": present, "all_31": shared}

    rows: dict[str, dict] = {}
    for roster_name, roster in rosters.items():
        block: dict[str, dict] = {}
        for name in sorted(set(fams["decline"]) | set(fams["level"])):
            entry: dict[str, object] = {}
            for arm in ("decline", "level"):
                if name not in fams[arm]:
                    entry[f"vs_{arm}_occlusion"] = None
                    continue
                entry[f"vs_{arm}_occlusion"] = agreement(
                    roster, fams[arm][name], occ[arm], f"{roster_name}|{name}|{arm}")
            # THE CROSS-TARGET READING: the SAME instrument on the two targets. This is the
            # second-instrument form of the question the occlusion answered at +0.0971, and it is the
            # number the verdict turns on.
            if name in fams["decline"] and name in fams["level"]:
                entry["decline_vs_level"] = agreement(
                    roster, fams["decline"][name], fams["level"][name],
                    f"{roster_name}|{name}|decline_vs_level")
                # Two floors, both same-phenotype and each differing from the cross-target
                # comparison in ONE variable. The instrument floor swaps the instrument and holds
                # the target; the retrain floor swaps the training draw and holds both. The gap is
                # bootstrapped with both correlations recomputed per draw, because reading one
                # estimate against another is not a test that they differ.
                entry["gap_vs_instrument_floor"] = gap(
                    roster, fams["decline"][name], fams["level"][name],
                    fams["decline"][name], occ["decline"], f"{roster_name}|{name}|instr")
                entry["gap_vs_instrument_floor"]["what"] = (
                    "same-target cross-INSTRUMENT agreement (family vs the decline occlusion) MINUS "
                    "the same family's decline-versus-level agreement")
                # DO THE TWO INSTRUMENTS DISAGREE ABOUT HOW DIFFERENT THE TARGETS ARE? The occlusion
                # puts the cross-target agreement near zero; a family that puts it higher is not
                # shown to differ by the two estimates sitting apart, so the difference itself is
                # resampled with both correlations recomputed on each draw.
                entry["gap_vs_occlusion_cross_target"] = gap(
                    roster, occ["decline"], occ["level"],
                    fams["decline"][name], fams["level"][name],
                    f"{roster_name}|{name}|vs_occlusion_cross")
                entry["gap_vs_occlusion_cross_target"]["what"] = (
                    "this family's decline-versus-level agreement MINUS the occlusion's")
                if name in fams["decline_seed21"]:
                    entry["decline_seed42_vs_seed21"] = agreement(
                        roster, fams["decline"][name], fams["decline_seed21"][name],
                        f"{roster_name}|{name}|across_seed")
                    entry["gap_vs_retrain_floor"] = gap(
                        roster, fams["decline"][name], fams["level"][name],
                        fams["decline"][name], fams["decline_seed21"][name],
                        f"{roster_name}|{name}|retrain")
            # IS THE ORDERING FLOOR-REPRODUCED? Measured on every arm that has a floor on disk. A
            # family reproduced by its own structural floor is not reading biology, so its
            # cross-target agreement above is a property of the instrument and not an answer.
            for arm in ARMS:
                for kind in SHUFFLE_KINDS:
                    fl = floors[(arm, kind)]
                    if name not in fams.get(arm, {}) or name not in fl:
                        continue
                    entry[f"{arm}_vs_own_{kind}_floor"] = agreement(
                        roster, fams[arm][name], fl[name],
                        f"{roster_name}|{name}|{arm}|floor_{kind}")
            if name in fams["decline"]:
                entry["abundance"] = agreement(
                    roster, fams["decline"][name], abundance,
                    f"{roster_name}|{name}|abundance")
                if roster_name == "present_16":
                    entry["topk_vs_decline_occlusion"] = [
                        topk_overlap(roster, fams["decline"][name], occ["decline"], k)
                        for k in (3, 5)]
                    if name in fams["level"]:
                        entry["topk_decline_vs_level"] = [
                            topk_overlap(roster, fams["decline"][name], fams["level"][name], k)
                            for k in (3, 5)]
            block[name] = entry
        block["_occlusion_vs_abundance"] = {
            arm: agreement(roster, occ[arm], abundance, f"{roster_name}|occlusion_{arm}|abundance")
            for arm in ("decline", "level")}
        # The occlusion's OWN cross-target and retrain numbers, recomputed here through the same
        # estimator rather than quoted, so the family rows are read against a value this file
        # produced from the same files on the same roster.
        block["_occlusion_reference"] = {
            "decline_vs_level": agreement(
                roster, occ["decline"], occ["level"], f"{roster_name}|occlusion|decline_vs_level"),
            "decline_seed42_vs_seed21": (
                agreement(roster, occ["decline"], occ["decline_seed21"],
                          f"{roster_name}|occlusion|across_seed")
                if "decline_seed21" in occ else None),
        }
        rows[roster_name] = block

    # THE PER-INSTRUMENT RANK TABLE, present roster. A rank correlation over 16 units is dominated by
    # the middle of the ordering where every instrument carries values near zero, so the ranks
    # themselves are what a reader can check a specific population against.
    def _ranks(scores: dict[str, float]) -> dict[str, int]:
        order = sorted(present, key=lambda c: scores[c])
        return {c: order.index(c) + 1 for c in present}

    rank_table: dict[str, dict[str, int]] = {}
    for arm in ARMS:
        if arm in occ:
            rank_table[f"occlusion|{arm}"] = _ranks(occ[arm])
        for name, scores in fams[arm].items():
            rank_table[f"{name}|{arm}"] = _ranks(scores)

    report = {
        "question": "Does a second attribution instrument agree with the occlusion about which cell "
                    "types the DECLINE prediction relies on, and does it agree any less than the "
                    "same pair of instruments agree on the LEVEL target?",
        "orientation": "every score is DELTA-LIKE (lower means more relied on): the occlusion enters "
                       "as delta_r2_vs_canonical and every attribution importance enters NEGATED, so "
                       "a positive Spearman means the instruments agree",
        "READ_THE_PRESENT_ROSTER": "the 31 roster is 16 present cell types plus 15 whose median "
                                   "donor has zero cells; every instrument sits near zero on those "
                                   "15 and they rank together for want of anything to rank, which "
                                   "inflates every number in all_31. present_16 is the reading.",
        "READ_AGAINST_THE_LEVEL_COLUMN": "vs_level_occlusion is the same pair of instruments with "
                                         "the target held fixed, so it is what agreement this "
                                         "comparison reaches when nothing about the phenotype "
                                         "changed. A decline value below it is only informative "
                                         "beside it.",
        "THE_GRADIENT_FAMILIES_CARRY_AN_ABUNDANCE_CONFOUND": "under the zero reference point the "
                                                             "input term is the expression, so an "
                                                             "attribution magnitude ranks cell types "
                                                             "partly by cell count. The abundance "
                                                             "column measures it on this roster.",
        "cohorts_differ_and_that_is_the_sample": "the decline artifacts score the 468 donors with at "
                                                 "least three dated visits, the level artifacts all "
                                                 "516, folds preserved; what is compared is each "
                                                 "arm's ordering within its own cohort",
        "agreement": rows,
        "rank_table_present_roster": rank_table,
        # The manuscript's headline population, pulled out because its rank is the one specific
        # cell-type claim the decline arm has already been read as moving, and because a reader
        # should not have to scan a 16-row table to check one row.
        "headline_population": {
            "cell_type": HEADLINE_CELL_TYPE,
            "rank_of_16_by_instrument_and_arm": {
                k: ranks[HEADLINE_CELL_TYPE] for k, ranks in sorted(rank_table.items())
                if HEADLINE_CELL_TYPE in ranks},
        },
        "n_cell_types": len(shared),
        "n_present": len(present),
        "median_zero_cell_types": sorted(mz),
        "families_found": {arm: sorted(by_family) for arm, by_family in fams.items()},
        "families_missing": {
            arm: sorted(
                ({f"attention_{r}" for r in ATTENTION_READOUTS}
                 | {f for f in SUMMARIES if f != "attention"})
                - set(by_family))
            for arm, by_family in fams.items()},
        "sources": {
            "occlusion": {a: str(p.relative_to(_ROOT)) for a, p in OCCLUSION.items()},
            "families": {f: {a: str(p.relative_to(_ROOT)) for a, p in d.items()}
                         for f, d in SUMMARIES.items()},
            "coverage": str(COVERAGE.relative_to(_ROOT)),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    for roster_name in ("present_16", "all_31"):
        block = rows[roster_name]
        n = len(rosters[roster_name])
        print(f"\n=== {roster_name} (n {n}) "
              f"{'THE READING' if roster_name == 'present_16' else 'INFLATED, context only'} ===")
        print(f"{'family':22s} {'vs DECLINE occlusion':>34s} {'vs LEVEL occlusion':>34s} "
              f"{'vs abundance':>22s}")
        for name, entry in block.items():
            if name.startswith("_"):
                continue
            cells = []
            for key in ("vs_decline_occlusion", "vs_level_occlusion"):
                e = entry[key]
                cells.append("not run" if e is None else
                             f"{e['spearman']:+.4f} [{e['ci95'][0]:+.3f},{e['ci95'][1]:+.3f}]")
            a = entry.get("abundance")
            cells.append("-" if a is None else f"{a['spearman']:+.4f}")
            print(f"{name:22s} {cells[0]:>34s} {cells[1]:>34s} {cells[2]:>22s}")
        oa = block["_occlusion_vs_abundance"]
        print(f"{'occlusion vs abundance':22s} {oa['decline']['spearman']:+34.4f} "
              f"{oa['level']['spearman']:+34.4f}")

        print(f"\n-- the cross-target reading: the SAME instrument on the two targets, {roster_name}")
        print(f"{'instrument':22s} {'decline vs LEVEL':>30s} {'same target, other instr':>30s} "
              f"{'same target, retrain':>30s}")
        for name, entry in block.items():
            if name.startswith("_") or "decline_vs_level" not in entry:
                continue
            print(f"{name:22s} {_fmt(entry['decline_vs_level']):>30s} "
                  f"{_fmt(entry['vs_decline_occlusion']):>30s} "
                  f"{_fmt(entry.get('decline_seed42_vs_seed21')):>30s}")
        ref = block["_occlusion_reference"]
        print(f"{'occlusion':22s} {_fmt(ref['decline_vs_level']):>30s} {'(is the instrument)':>30s} "
              f"{_fmt(ref['decline_seed42_vs_seed21']):>30s}")

        print(f"\n-- is the ordering FLOOR-REPRODUCED? (observed vs its own structural floor), "
              f"{roster_name}")
        print(f"{'instrument':22s} {'decline gene_axis':>30s} {'decline marginal':>30s} "
              f"{'level gene_axis':>30s} {'level marginal':>30s}")
        any_floor = False
        for name, entry in block.items():
            if name.startswith("_"):
                continue
            keys = [f"{a}_vs_own_{k}_floor" for a in ("decline", "level") for k in SHUFFLE_KINDS]
            if not any(k in entry for k in keys):
                continue
            any_floor = True
            print(f"{name:22s} " + " ".join(f"{_fmt(entry.get(k)):>30s}" for k in keys))
        if not any_floor:
            print("  (no structural-floor arm on disk for any family)")

        print(f"\n-- bootstrapped GAP, floor MINUS the decline-versus-level agreement, {roster_name}")
        for name, entry in block.items():
            if name.startswith("_") or "gap_vs_instrument_floor" not in entry:
                continue
            for key, tag in (("gap_vs_instrument_floor", "instrument floor"),
                             ("gap_vs_retrain_floor", "retrain floor"),
                             ("gap_vs_occlusion_cross_target", "MINUS occlusion")):
                g = entry.get(key)
                if g is None:
                    continue
                print(f"  {name:22s} {tag:16s} {g['observed']:+.4f} "
                      f"CI [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}] "
                      f"excludes zero: {g['excludes_zero']}")

    print("\ntop-k overlap, present roster:")
    for tag in ("topk_vs_decline_occlusion", "topk_decline_vs_level"):
        for name, entry in rows["present_16"].items():
            if name.startswith("_") or tag not in entry:
                continue
            for e in entry[tag]:
                print(f"  {tag:26s} {name:22s} k {e['k']}: {e['overlap']} of {e['k']} "
                      f"(chance {e['chance']:.2f}, P>= {e['p_at_least_this_many']:.4f}) "
                      f"{e['shared']}")
    print("\nrank of each cell type per instrument and arm, present roster (1 = most relied on):")
    keys = sorted(rank_table)
    print(f"{'cell type':44s}" + "".join(f"{k.replace('attention_', '')[-14:]:>15s}" for k in keys))
    for c in sorted(present, key=lambda c: rank_table["occlusion|decline"][c]):
        print(f"{c:44s}" + "".join(f"{rank_table[k][c]:15d}" for k in keys))
    print(f"\n[WROTE] {args.out.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
