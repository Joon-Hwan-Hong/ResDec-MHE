"""Build the seven supplementary tables from artifacts, into one workbook.

WHY ONE WORKBOOK. The operator attaches a single file alongside the manuscript when sharing with
coauthors, so the deliverable is `docs/manuscript/supplementary_tables.xlsx` with one sheet per
table. Per-table CSVs are written beside it because a CSV diffs and a workbook does not.

EVERY CELL COMES FROM AN ARTIFACT. Nothing here is transcribed from prose or from a results
document. Where a column the caption promises has no artifact, the builder says so in its report
rather than inventing the column, because a supplementary table is the auditable half of the paper.

RUN: .venv/bin/python scripts/manuscript/build_supplementary_tables.py
"""

from __future__ import annotations

import csv
import json
from importlib import metadata
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import ttest_rel
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/manuscript/supplementary_tables"
XLSX = ROOT / "docs/manuscript/supplementary_tables.xlsx"

# The one arm every result in the manuscript is computed on.
DEPLOYED_TARGET = "copath_all"

TITLES = {
    1: "Cohort characteristics",
    2: "Per-cell-type ablation cost against the equal-share figure",
    3: "Ante-mortem assay roster and per-assay donor counts",
    4: "Every model run on the same folds, feature tensors and donors",
    5: "Per-supercluster label purity against native annotation",
    6: "Software manifest, Python version and random seeds",
    7: "Prediction accuracy across the residual targets and the alternative cognitive measures",
}


def load(rel: str):
    return json.loads((ROOT / rel).read_text())


def st1() -> pd.DataFrame:
    """Cohort characteristics over the 516 modelling donors, and the ante-mortem subsets."""
    splits = load("outputs/splits.json")
    donors = set(splits["train_val_pool"])
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md = md.drop_duplicates("ROSMAP_IndividualID")
    md = md[md["ROSMAP_IndividualID"].isin(donors)]
    surface = load("outputs/canonical/modalities_snapshot/antemortem_surface.json")

    def block(frame: pd.DataFrame, label: str) -> dict:
        row = {"group": label, "n donors": len(frame)}
        for col, name in (("age_death", "age at death"), ("educ", "years of education"),
                          ("cogn_global", "global cognitive composite"), ("gpath", "global pathology"),
                          ("braaksc", "Braak stage")):
            if col in frame:
                v = pd.to_numeric(frame[col], errors="coerce").dropna()
                row[f"{name}, median"] = round(float(v.median()), 3) if len(v) else None
                row[f"{name}, IQR"] = (f"{v.quantile(.25):.3g} to {v.quantile(.75):.3g}"
                                       if len(v) else None)
        if "msex" in frame:
            s = pd.to_numeric(frame["msex"], errors="coerce")
            row["female, n"] = int((s == 0).sum())
        return row

    # The caption promises which donors contribute prefrontal cortex alone and which contribute
    # the multiregion resource, and the table carried neither until now.
    part = load("outputs/canonical/interpretability/"
                "splatter_marker_identity_deployed_by_component.json")["cohort_partition"]
    strata = part["strata"]
    first = block(md, "modelling cohort")
    first["contributing prefrontal cortex alone"] = strata["dlpfc_only"]
    first["contributing the multiregion resource alone"] = strata["multiregion_only"]
    first["contributing both"] = strata["both"]

    # Per-assay demographics would need the donor list behind each assay, and
    # antemortem_surface.json carries counts only. Supplementary Table 3 owns the counts.
    rows = [first, {"group": "carrying at least one ante-mortem assay",
                    "n donors": surface["counts"]["union"]}]
    return pd.DataFrame(rows)


def st2() -> pd.DataFrame:
    """Removal cost per cell type, its own detectable drop, and the equal-share figure."""
    rep = load("outputs/canonical/interpretability/loco_reporting_table.json")["per_cell_type"]
    pw = load("outputs/canonical/interpretability/loco_present_roster_power.json")
    power = {r["cell_type"]: r for r in pw["per_cell_type"]}
    share = pw["by_denominator"]["present: median_cells >= 1"]["equal_share"]
    rows = []
    for r in rep:
        p = power.get(r["cell_type"], {})
        rows.append({
            "cell type": r["cell_type"],
            "median nuclei per donor": r["median_cells"],
            "removal cost, mean of 5 seeds": round(r["loco_mean_5seeds"], 5),
            "removal cost, min": round(r["loco_min"], 5),
            "removal cost, max": round(r["loco_max"], 5),
            "seeds in the leading three": r["n_seeds_top3"],
            "seeds ranked first": r["n_seeds_rank1"],
            "P(top three) under donor resampling": r["p_top3_bootstrap"],
            "drop this cell type could resolve": round(p["detectable_drop"], 5) if p else None,
            "equal share among the present roster": round(share, 5),
            "absent from the median donor": (r["median_cells"] == 0),
        })
    return pd.DataFrame(rows).sort_values("removal cost, mean of 5 seeds", ascending=False)


def st3() -> pd.DataFrame:
    """Every ante-mortem assay, its platform, the modelling donors carrying it, and how long
    before death it was drawn.

    The platform is carried by the artifact's own key, "serum metabolome (Metabolon HD4)", so it
    is split out rather than typed in from the Methods. The interval column carries its own n
    because the monocyte manifest dates only some of the donors it holds.
    """
    s = load("outputs/canonical/modalities_snapshot/antemortem_surface.json")
    t = load("outputs/canonical/cogn_residual/antemortem_draw_to_death.json")
    # Who was sent for each assay, and whether that choice tracks the outcome. Partial coverage is
    # the normal condition of a cohort; what matters is whether the donors an assay reached differ
    # from those it did not in cognition itself, since then the missingness pattern is a predictor
    # and a comparison across assay arms rests on rosters that are not exchangeable.
    cov = load("outputs/canonical/coverage_selection_by_platform.json")

    def selection(assay: str, platform: str) -> dict:
        """The coverage row for this assay, matched on the platform the artifact names."""
        hay = f"{assay} {platform}".lower()
        for row in cov["per_platform"]:
            if row["platform"].lower() in hay:
                return {"donors the signature uses": row["n_covered"],
                        "cognition gap, covered minus absent, in cohort sd":
                            row["gap_in_sd_of_cohort"],
                        "p for that gap": float(f"{row['mannwhitney_p']:.2g}")}
        return {}

    def timing(key: str) -> dict:
        v = t["arms"].get(key) if key != "union" else t["union_earliest_draw"]
        if v is None:
            return {}
        return {"donors with a dated draw": v["n"],
                "years from draw to death, median": round(v["median_years"], 2),
                "years from draw to death, Q1": round(v["q1_years"], 2),
                "years from draw to death, Q3": round(v["q3_years"], 2)}

    rows = []
    for k, v in sorted(s["counts"].items()):
        if k == "union":
            continue
        assay, _, platform = k.partition(" (")
        rows.append({"assay": assay.strip(),
                     "platform": platform.rstrip(")").strip(),
                     "donors in the modelling cohort carrying it": v,
                     **selection(assay.strip(), platform.rstrip(")").strip()),
                     **timing(assay.strip().replace(" ", "_"))})
    rows.append({"assay": "any of the above", "platform": "",
                 "donors in the modelling cohort carrying it": s["counts"]["union"],
                 "donors the signature uses": cov["n_donors_carrying_any_platform"],
                 **timing("union")})
    return pd.DataFrame(rows)


def st4() -> pd.DataFrame:
    """Every model run on the same folds and feature tensors."""
    rows = list(csv.DictReader((ROOT / "tables/baseline_table.csv").open()))
    keep = ("model", "display_name", "n_folds", "r2_mean", "r2_std", "r2_sem", "mae_mean")
    out = []
    for r in rows:
        d = {k: r.get(k) for k in keep if k in r}
        d["arm"] = "reported model or its variant" if r["model"].startswith(("p5_", "current_")) \
            else "external baseline"
        out.append(d)
    return pd.DataFrame(out)


def st5() -> pd.DataFrame:
    """Label purity against an independent annotation, with each supercluster's sampling depth.

    The two ROSMAP components carry native vocabularies of different depth, 95 states in DLPFC
    against 67 subtypes in the multiregion resource, and a coarser vocabulary raises purity
    mechanically. Their fine-tier columns therefore sit side by side and are never differenced.
    The neuronal share is read from each component's own class column rather than parsed out of
    a label, and it is pooled over nuclei, so it follows whichever component holds more of that
    supercluster.
    """
    ab = load("outputs/canonical/interpretability/_abc_purity_16.json")
    rep = {r["cell_type"]: r for r in
           load("outputs/canonical/interpretability/loco_reporting_table.json")["per_cell_type"]}
    nat = load("outputs/canonical/interpretability/native_class_crosswalk.json")["per_cell_type"]
    rows = []
    for ct, pur in ab["purity"].items():
        med = rep.get(ct, {}).get("median_cells")
        n = nat.get(ct, {})
        d, m = n.get("DLPFC", {}), n.get("multiregion", {})
        rows.append({
            "supercluster": ct,
            "SEA-AD subclass purity, mean over ten regions": round(pur, 4),
            "modal SEA-AD subclass": ab["modal"].get(ct),
            "modal ROSMAP state, DLPFC (95 levels)": d.get("modal_fine_label"),
            "its share of DLPFC nuclei":
                round(d["modal_fine_share"], 4) if d.get("modal_fine_share") else None,
            "modal ROSMAP subtype, multiregion (67 levels)": m.get("modal_fine_label"),
            "its share of multiregion nuclei":
                round(m["modal_fine_share"], 4) if m.get("modal_fine_share") else None,
            "neuronal share, both components pooled":
                round(n["pooled_neuronal_share"], 4)
                if n.get("pooled_neuronal_share") is not None else None,
            "median nuclei per donor": med,
            "absent from the median donor": (med == 0) if med is not None else None,
        })
    return pd.DataFrame(rows).sort_values("SEA-AD subclass purity, mean over ten regions")


def st6() -> pd.DataFrame:
    """Every package the analyses import, at the version installed in this environment."""
    # xgboost ranks the 2,000 features the tabular base is fitted on and backs three rows of S4,
    # so a manifest without it does not pin the environment the results came from.
    pkgs = ["scanpy", "anndata", "liana", "tabpfn", "torch", "pytorch-lightning",
            "torch-geometric", "captum", "pydeseq2", "scikit-learn", "statsmodels",
            "xgboost", "scipy", "numpy", "pandas", "openpyxl", "h5py"]
    rows = []
    for p in pkgs:
        try:
            rows.append({"package": p, "version": metadata.version(p)})
        except metadata.PackageNotFoundError:
            rows.append({"package": p, "version": "not installed in this environment"})
    import hashlib
    import sys
    rows.append({"package": "python", "version": sys.version.split()[0]})
    # The caption promises the environment files that pin these versions, so they are named with
    # a digest a reader can check against the repository rather than merely mentioned.
    # NAME THE FILE THAT EXISTS. This read pyproject.toml and uv.lock, neither of which is in
    # the repository, so both rows shipped as "absent" under a caption promising the files that
    # pin the versions. The repository pins with requirements.lock.txt.
    for name in ("requirements.lock.txt",):
        f = ROOT / name
        rows.append({"package": f"environment file: {name}",
                     "version": (f"sha256 {hashlib.sha256(f.read_bytes()).hexdigest()[:16]}, "
                                 f"{f.stat().st_size} bytes") if f.exists() else "absent"})
    for s in (42, 21, 67, 426, 2000):
        rows.append({"package": "random seed", "version": str(s)})
    return pd.DataFrame(rows)


def _perm(arm: str):
    f = (ROOT / f"outputs/canonical/cogn_residual/{arm}"
                f"/permutation_test_n20_stacked/permutation_summary.json")
    return json.loads(f.read_text()) if f.exists() else None


def _folds(arm: str):
    """Each arm's five oracle-epoch folds, which is the only place its donor count is recorded."""
    f = ROOT / f"outputs/canonical/cogn_residual/{arm}/p5_seed42/best_vs_tabpfn_summary.json"
    return json.loads(f.read_text())["per_fold"] if f.exists() else None


def st7() -> pd.DataFrame:
    """The four residual targets and the two alternative cognitive measures.

    The oracle figure is not stored per target; it is the deployable figure plus that target's
    own selection premium, which is how the premium is defined, so it is reconstructed rather
    than left out. A target whose permutation null was never run says so.

    THE TWO ALTERNATIVE MEASURES ARE ON A DIFFERENT PROTOCOL AND THE TABLE SAYS SO. The caption
    promised them and the sheet shipped four rows, while both runs sat on disk complete. They
    carry one seed at the oracle epoch where the four residual targets carry two seeds under both
    stopping rules, so their held-out column reads "not run" rather than borrowing a figure that
    was never computed. Their configs residualise on the same fifteen columns; the slope arm's
    cohort is 468 rather than 516, because a slope needs three visits and 48 donors do not have
    them, which is why every row now carries its own donor count.
    """
    n = load("outputs/canonical/cogn_residual/nested_variant_summary.json")
    rows = []
    for arm, d in n.items():
        null = ROOT / f"outputs/canonical/cogn_residual/{arm}/permutation_test_n20_stacked/permutation_summary.json"
        perm = json.loads(null.read_text()) if null.exists() else None
        rows.append({
            "residual target": arm,
            "folds": d["n_folds"],
            "seeds": len(d["seeds"]) if isinstance(d.get("seeds"), list) else d.get("seeds"),
            "accuracy, epoch chosen on held-out donors": round(d["nested_mean"], 4),
            "accuracy, epoch chosen on the scored fold": round(d["nested_mean"] + d["mean_inflation"], 4),
            "selection premium": round(d["mean_inflation"], 4),
            "its own tabular base": round(d["base_mean"], 4),
            "margin": round(d["margin"], 4),
            "paired p": round(d["paired_t_p"], 4),
            "folds where the margin is positive": d["folds_positive"],
            "permutation null mean": round(perm["null_mean"], 4) if perm else "not run",
            "permutation null SD": round(perm["null_std"], 4) if perm else "not run",
            "permutation p": round(perm["p_value_one_sided"], 4) if perm else "not run",
            # A p AT THE FLOOR IS NOT A MEASURED p. Every arm that ran reports 0.0476, which is
            # 1/21 with zero draws reaching the observed value, and the artifact stores
            # p_min_achievable_at_n beside it. Shipping the p alone invites a reader to take it
            # for a measurement just under 0.05.
            "permutation draws": perm["n_permutations"] if perm else "not run",
            "draws at or above observed": perm["n_null_ge_canonical"] if perm else "not run",
            "smallest p these draws allow": (round(perm["p_min_achievable_at_n"], 4)
                                             if perm else "not run"),
        })

    for arm in ("panel_cts_mmse30_lv", "panel_slope_cogn_global"):
        pf = _folds(arm)
        if pf is None:
            continue
        ours = [x["ours"]["r2"] for x in pf]
        base = [x["tab_ge"]["r2"] for x in pf]
        margin = [a - b for a, b in zip(ours, base)]
        perm = _perm(arm)
        rows.append({
            "residual target": arm,
            "folds": len(pf),
            "seeds": 1,
            "accuracy, epoch chosen on held-out donors": "not run",
            "accuracy, epoch chosen on the scored fold": round(sum(ours) / len(ours), 4),
            "selection premium": "not run",
            "its own tabular base": round(sum(base) / len(base), 4),
            "margin": round(sum(margin) / len(margin), 4),
            "paired p": round(float(ttest_rel(ours, base).pvalue), 4),
            "folds where the margin is positive": sum(1 for m in margin if m > 0),
            "permutation null mean": round(perm["null_mean"], 4) if perm else "not run",
            "permutation null SD": round(perm["null_std"], 4) if perm else "not run",
            "permutation p": round(perm["p_value_one_sided"], 4) if perm else "not run",
            "permutation draws": perm["n_permutations"] if perm else "not run",
            "draws at or above observed": perm["n_null_ge_canonical"] if perm else "not run",
            "smallest p these draws allow": (round(perm["p_min_achievable_at_n"], 4)
                                             if perm else "not run"),
        })

    # THE CAPTION PROMISED THE AXES AND THE SHEET SHIPPED A RAW ARM KEY. Every arm's cache
    # records the design it was residualised against and the cognitive measure it residualises,
    # so the two columns a reader needs to tell the arms apart are read rather than described.
    for r in rows:
        arm = r["residual target"]
        pf = _folds(arm)
        r["donors"] = sum(x["n"] for x in pf) if pf else "not recorded"
        cache = ROOT / f"outputs/canonical/cogn_residual/{arm}/cache/summary.json"
        if cache.exists():
            c = json.loads(cache.read_text())
            r["cognitive measure"] = c["target"]
            r["design columns"] = len(c["axes"])
            r["axes residualised against"] = ", ".join(c["axes"])
        r["deployed in this manuscript"] = (arm == DEPLOYED_TARGET)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    builders = {1: st1, 2: st2, 3: st3, 4: st4, 5: st5, 6: st6, 7: st7}
    frames = {}
    for n, fn in builders.items():
        df = fn()
        frames[n] = df
        df.to_csv(OUT / f"supplementary_table_{n}.csv", index=False)
        print(f"  ST{n} {TITLES[n][:52]:<52} {df.shape[0]:>3} rows x {df.shape[1]} cols")

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for n, df in frames.items():
        ws = wb.create_sheet(f"S{n}")
        ws.cell(1, 1, f"Supplementary Table {n} | {TITLES[n]}").font = Font(bold=True)
        for j, col in enumerate(df.columns, 1):
            c = ws.cell(3, j, str(col))
            c.font = Font(bold=True)
            c.alignment = Alignment(wrap_text=True, vertical="top")
        for i, (_, row) in enumerate(df.iterrows(), 4):
            for j, v in enumerate(row, 1):
                ws.cell(i, j, None if (isinstance(v, float) and np.isnan(v)) else v)
        for j, col in enumerate(df.columns, 1):
            width = max(12, min(40, int(df[col].astype(str).str.len().max() or 12) + 2,
                                max(12, len(str(col)) + 2)))
            ws.column_dimensions[get_column_letter(j)].width = width
        ws.freeze_panes = "A4"
    wb.save(XLSX)
    print(f"\nwrote {XLSX.relative_to(ROOT)} with {len(frames)} sheets")
    print(f"wrote {len(frames)} CSVs to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
