"""What do the ABC/Siletti superclusters correspond to in SEA-AD's OWN taxonomy?

WHY THIS EXISTS. Two labels in the reproducible LOCO ordering, `Splatter` and `Miscellaneous`, are
ABC/Siletti bookkeeping names rather than biological ones, and a manuscript cannot call a finding
"the model relies on Splatter". The ROSMAP-side translation is already recorded, but it joins only
4.9 percent of Splatter's cells, so it is the weak reading. SEA-AD carries its own
`Class`/`Subclass`/`Supertype` annotation for every nucleus it sequenced, which makes it the strong
one: a second consortium's independent naming of the same cells at full coverage.

The resulting cross-tab was computed once, inline, and its numbers reached
`docs/results/2026-08-23-abc-labels-in-rosmap-terms.md` with **no script and no artifact behind
them**. That is the gap this closes. Until this runs, those numbers carry an UNVERIFIED marker.

**NO EXPRESSION MATRIX AND NO h5ad IS READ.** The join already exists on disk. `reannotate_seaad.py`
wrote `per_nucleus_annotation.parquet` per region, carrying the ABC `supercluster_name` beside the
native `native_class` / `native_subclass` / `native_supertype` for the same nucleus, already joined on
`cell_id`. Rebuilding that join here would duplicate it and risk a SECOND join convention disagreeing
with the one every other SEA-AD artifact was built on. This script is a groupby over that parquet.

**IT RUNS ALL TEN REGIONS, not just DFC.** The recorded claim is DFC-only, which leaves the obvious
question unanswered: is "Splatter is Sst Chodl" a property of the population or of one tissue? Ten
regions from the same approximately 84 donors are not ten independent replicates, so agreement across
them is a CONSISTENCY measure and is reported as such, never as a significance test.

**PRECONDITION.** DFC's recorded values are reproduced before anything new is printed. A cross-tab
that cannot reproduce the record is not evidence about the taxonomy, it is evidence about this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
ANNOT = ROOT / "outputs/replication/seaad/annotation"
OUT = ROOT / "outputs/canonical/interpretability/seaad_abc_native_crosstab.json"

REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")

# The four ABC labels the manuscript has to name. The first two are the bookkeeping bins that
# motivated this; the second two are the rest of the reproducible LOCO top-3 plus its companion,
# carried so the comparison is against labels whose meaning is not in doubt.
TARGETS = ("Splatter", "Miscellaneous", "Fibroblast", "LAMP5-LHX6 and Chandelier")

TOP_N = 6

# What the inline run recorded for DFC, from
# docs/results/2026-08-23-abc-labels-in-rosmap-terms.md, "Update 2". Reproducing these is the
# precondition. Shares are fractions of the label's nuclei IN DFC.
RECORDED_DFC = {
    "n_nuclei_total": 1357145,
    "join_coverage": 1.0,
    "top_subclass": {
        "Splatter": ("Sst Chodl", 0.721),
        "Miscellaneous": ("L5 ET", 0.598),
        "Fibroblast": ("VLMC & Perivascular", 1.000),
        "LAMP5-LHX6 and Chandelier": ("Lamp5 Lhx6", 0.608),
    },
}
SHARE_TOL = 0.005          # the record is quoted to one decimal place in percent
COVERAGE_TOL = 1e-9


def load_region(region: str) -> pd.DataFrame | None:
    """The already-joined per-nucleus annotation for one region, or None if absent."""
    p = ANNOT / region / "per_nucleus_annotation.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(
        p, columns=["cell_id", "supercluster_name", "supercluster_bootstrapping_probability",
                    "subcluster_name", "native_class", "native_subclass"])


def crosstab_one(df: pd.DataFrame, label: str) -> dict | None:
    """Composition of one ABC supercluster in SEA-AD's own Subclass and Class vocabulary."""
    sel = df[df["supercluster_name"] == label]
    n = int(len(sel))
    if n == 0:
        return None

    # Coverage is the share of this label's nuclei that actually carry a native call. It is
    # reported rather than assumed: a join that silently dropped rows would otherwise look like a
    # clean result computed on whatever survived.
    named = sel["native_subclass"].notna().sum()

    def top(col: str) -> list[dict]:
        vc = sel[col].value_counts(dropna=True)
        return [{"name": str(k), "n": int(v), "share": float(v / n)} for k, v in vc.head(TOP_N).items()]

    subs = sel["subcluster_name"].value_counts()
    return {
        "n_nuclei": n,
        "n_with_native_call": int(named),
        "join_coverage": float(named / n),
        "native_subclass": top("native_subclass"),
        "native_class": top("native_class"),
        # A confident ABC assignment and a borderline one dumped into a residual bin look identical
        # in a share table, so the bootstrap probability is carried beside every row.
        "median_abc_bootstrap_probability": float(
            sel["supercluster_bootstrapping_probability"].median()),
        # Fragmentation: a label spread over many subclusters with no dominant one is a residual
        # bin, which is the specific worry about Splatter and Miscellaneous.
        "n_abc_subclusters": int(subs.size),
        "largest_abc_subcluster_share": float(subs.iloc[0] / n) if subs.size else 0.0,
    }


def check_precondition(dfc: dict, n_total: int) -> None:
    """Reproduce the recorded DFC numbers, or refuse to report anything derived."""
    if n_total != RECORDED_DFC["n_nuclei_total"]:
        raise SystemExit(
            f"PRECONDITION FAILED: DFC has {n_total:,} nuclei, the record says "
            f"{RECORDED_DFC['n_nuclei_total']:,}. The parquet is not the one the record was built "
            f"from; stop and find out which changed before trusting any number below.")

    for label, (want_name, want_share) in RECORDED_DFC["top_subclass"].items():
        rec = dfc.get(label)
        if rec is None:
            raise SystemExit(f"PRECONDITION FAILED: DFC has no nuclei labelled {label!r}")
        if abs(rec["join_coverage"] - RECORDED_DFC["join_coverage"]) > COVERAGE_TOL:
            raise SystemExit(
                f"PRECONDITION FAILED: {label} join coverage {rec['join_coverage']:.6f}, "
                f"record says {RECORDED_DFC['join_coverage']:.6f}")
        got_name = rec["native_subclass"][0]["name"]
        got_share = rec["native_subclass"][0]["share"]
        if got_name != want_name or abs(got_share - want_share) > SHARE_TOL:
            raise SystemExit(
                f"PRECONDITION FAILED: {label} top SEA-AD Subclass is {got_name!r} at "
                f"{got_share:.4f}; the record says {want_name!r} at {want_share:.4f}")
    print(f"precondition holds: DFC reproduces the recorded cross-tab over {n_total:,} nuclei "
          f"for all {len(RECORDED_DFC['top_subclass'])} labels\n", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regions", nargs="+", default=list(REGIONS),
                    help="regions to cross-tabulate (default: all ten)")
    ap.add_argument("--out", type=Path, default=OUT, help="where to write the JSON summary")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS),
                    help="ABC labels to cross-tabulate. The four the precondition covers are always "
                         "added, so widening this cannot weaken the guard (default: those four)")
    args = ap.parse_args()

    # The precondition reproduces recorded numbers for four labels, so those four must be present
    # whatever the caller asks for; otherwise widening the target list would silently disarm it.
    targets = list(dict.fromkeys(list(args.targets) + list(RECORDED_DFC["top_subclass"])))

    if "DFC" not in args.regions:
        raise SystemExit("DFC must be included: it carries the precondition that guards every "
                         "other region's numbers.")

    results: dict[str, dict] = {}
    totals: dict[str, int] = {}
    for region in args.regions:
        df = load_region(region)
        if df is None:
            print(f"{region:<5} no per_nucleus_annotation.parquet, skipped", flush=True)
            continue
        totals[region] = int(len(df))
        results[region] = {t: crosstab_one(df, t) for t in targets}
        print(f"{region:<5} {len(df):>10,} nuclei", flush=True)

        if region == "DFC":
            check_precondition(results["DFC"], totals["DFC"])
        del df

    print(f"\n{'label':<28}{'region':<7}{'n':>9}{'cover':>7}  top SEA-AD Subclass")
    for label in targets:
        for region in results:
            rec = results[region].get(label)
            if rec is None:
                print(f"{label[:27]:<28}{region:<7}{0:>9}{'-':>7}  absent from this region")
                continue
            t = rec["native_subclass"][0] if rec["native_subclass"] else {"name": "-", "share": 0.0}
            print(f"{label[:27]:<28}{region:<7}{rec['n_nuclei']:>9,}"
                  f"{rec['join_coverage']*100:>6.1f}%  {t['name']} {t['share']*100:.1f}%"
                  f"  (ABC bootstrap median {rec['median_abc_bootstrap_probability']:.3f})")
        print()

    # Consistency across regions: in how many does the same SEA-AD Subclass come first? This is a
    # count, not a test, for the reason stated in the module docstring.
    agreement = {}
    for label in targets:
        tops = [results[r][label]["native_subclass"][0]["name"]
                for r in results
                if results[r].get(label) and results[r][label]["native_subclass"]]
        if not tops:
            continue
        modal = max(set(tops), key=tops.count)
        agreement[label] = {"modal_subclass": modal, "regions_agreeing": tops.count(modal),
                            "regions_with_the_label": len(tops)}
        print(f"  {label:<28} {modal!r} leads in {tops.count(modal)} of {len(tops)} regions")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "regions": list(results),
        "n_nuclei_per_region": totals,
        "targets": list(targets),
        "per_region": results,
        "modal_agreement_across_regions": agreement,
        "source": ("outputs/replication/seaad/annotation/<REGION>/per_nucleus_annotation.parquet, "
                   "written by scripts/resdec_mhe/resilience_ops/reannotate_seaad.py, which joined "
                   "the cell_type_mapper 1.6.1 output to SEA-AD's native obs on cell_id. No h5ad "
                   "and no expression matrix is read here, and no second join convention is "
                   "introduced."),
        "estimand": ("For each ABC/Siletti supercluster, the composition of its nuclei in SEA-AD's "
                     "own Subclass and Class vocabulary, per region. This says what a deployed "
                     "label CONTAINS according to an independent annotation of the same cells."),
        "bounds": ("The ten regions are ten tissues from the same approximately 84 donors, so "
                   "agreement across them is CONSISTENCY, not replication, and no count here is a "
                   "significance test. The ABC side and the native side are two annotations of one "
                   "set of nuclei, so this measures label correspondence and cannot adjudicate "
                   "which taxonomy is right. Shares are within-label fractions and say nothing "
                   "about how abundant a label is."),
    }, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
