"""Phase 7 Task 7.1 + heterogeneity deep-dive: SEA-AD moderation-replication report.

PURE AGGREGATION of already-committed result files. No re-fitting, no GPU, no
randomness. Reads the frozen ROSMAP substrate plus, for each SEA-AD region
(DFC, MTG, MEC), the observed/null replication JSONs, the primary-cell signs
CSV, the random-effects pooling JSON, and the negative-control (control-CT)
null JSON, then assembles a single report of:

1. concordance_matrix -- per region, the 6-cell 3x2 (cognition x pathology)
   table: observed sign-concordance on the sign_interpretable subset, the
   composition-matched null median fraction (the marginal baseline), the
   null-calibrated gap (obs - null_median), and the permutation p_interp.
2. per_ct_concordance -- for the PRIMARY cell, per cell type, how many frozen
   interpretable pairs are evaluable and concordant, ranked. Assembled into a
   cell-type x region matrix.
3. cross_region_sign_agreement -- for the PRIMARY cell, whether the three
   SEA-AD regions agree with EACH OTHER (pairwise + 3-way) and, among the
   pairs where all three agree, whether the SEA-AD consensus matches ROSMAP
   (separates a cohort-level shift from cross-region small-N noise).
4. outcome_comparison -- per region, the 3 cognition outcomes side by side
   within each pathology (with the differing n per outcome). Reported straight.
5. pooling_readout -- per region, the I2 distribution, heterogeneity fraction,
   directional agreement, and the fraction of pooled pairs whose 95% CI
   excludes 0.
6. specificity_readout -- per region, the primary-cell substrate concordance
   vs the control-CT concordance side by side.

Outputs (under ``--out-dir``, default = the SEA-AD outputs dir):
- ``replication_report.json`` -- all sections above.
- ``replication_report.md`` -- straight-Markdown tables.
- ``MASTER_INFO_ENTRY.md`` -- a draft ``## EXP-0XX`` block (the user assigns the
  number and registers it; this script does NOT touch MASTER-INFO).
- ``forest_data.json`` -- per primary pair, ROSMAP beta/se + per-region SEA-AD
  beta/se + pooled beta/se/CI (for later forest plots; no PNGs rendered here).

The report is a PARTIAL, region-heterogeneous replication and is presented
honestly: the pre-registered DFC primary cell is not significant, MTG is
strongest, and the raw concordance is largely a marginal (composition) effect.
No pass/fail verdict is asserted.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("make_replication_report")

_ROOT = Path(__file__).resolve().parents[3]

REGIONS = ["DFC", "MTG", "MEC"]
OUTCOMES = ["harmonized_composite", "casi", "mmse"]
PATHOLOGIES = ["neuropath_gpath_mirror", "cps"]
PRIMARY_CELL = (OUTCOMES[0], PATHOLOGIES[0])
PRIMARY_KEY = f"{PRIMARY_CELL[0]}__{PRIMARY_CELL[1]}"

DEFAULT_SEAAD_DIR = _ROOT / "outputs" / "replication" / "seaad"
DEFAULT_FROZEN = _ROOT / "outputs" / "replication" / "frozen_substrate.csv"


# --------------------------------------------------------------------------
# Pure aggregation helpers (each unit-testable).
# --------------------------------------------------------------------------
def concordance_matrix(observed: dict, null: dict) -> list[dict]:
    """Per-region 6-cell concordance table (observed vs composition-matched null).

    For each of the 6 cognition x pathology cells returns the observed
    sign-concordance on the frozen ``sign_interpretable`` subset, the null
    median expressed as a FRACTION (``null_q50`` count / ``n_valid_interp``,
    the marginal baseline), the null-calibrated ``gap = obs - null_median``,
    and the permutation ``p_interp``. ``null`` is authoritative for the
    permutation quantities; ``observed`` supplies the raw non-NaN outcome count.
    """
    obs_lookup = {
        (c["outcome"], c["pathology"]): c for c in observed.get("cells", [])
    }
    rows: list[dict] = []
    for key, cell in null["cells"].items():
        outcome, pathology = key.split("__", 1)
        n_valid = int(cell["n_valid_interp"])
        q50 = cell.get("null_q50")
        q95 = cell.get("null_q95")
        obs = cell["obs_concordance_interp"]
        q50_frac = (q50 / n_valid) if (q50 is not None and n_valid) else float("nan")
        q95_frac = (q95 / n_valid) if (q95 is not None and n_valid) else float("nan")
        ocell = obs_lookup.get((outcome, pathology), {})
        rows.append(
            {
                "region": null.get("region"),
                "outcome": outcome,
                "pathology": pathology,
                "is_primary": bool(cell.get("is_primary", False)),
                "n_valid_interp": n_valid,
                "n_donors_included": cell.get("n_donors_included"),
                "n_outcome_nonnan": ocell.get("n_outcome_nonnan"),
                "obs_concordance_interp": obs,
                "null_q50_frac": q50_frac,
                "null_q95_frac": q95_frac,
                "gap": obs - q50_frac,
                "p_interp": cell["p_interp"],
            }
        )
    return rows


def per_ct_concordance(
    signs_df: pd.DataFrame, frozen_df: pd.DataFrame
) -> pd.DataFrame:
    """Per-cell-type observed concordance on the frozen interpretable subset.

    Restricts the frozen substrate to ``sign_interpretable == True``, merges the
    SEA-AD signs onto it by ``(cell_type, gene)``, and per cell type counts
    ``n_evaluable`` (both the ROSMAP and SEA-AD signs finite and non-zero) and
    ``n_concordant`` (same sign). Uses the SAME evaluable/concordant definition
    as ``src.analysis.replication.sign_concordance.sign_concordance`` so the
    per-CT counts sum to the committed ``concordance_interp``. Returns a table
    ranked by concordance (then n_evaluable) descending.
    """
    interp = frozen_df.loc[
        frozen_df["sign_interpretable"].fillna(False).astype(bool),
        ["cell_type", "gene", "effect_sign"],
    ].rename(columns={"effect_sign": "rosmap_sign"})
    merged = interp.merge(
        signs_df[["cell_type", "gene", "effect_sign"]].rename(
            columns={"effect_sign": "seaad_sign"}
        ),
        on=["cell_type", "gene"],
        how="left",
        validate="one_to_one",
    )
    rosmap = merged["rosmap_sign"].to_numpy(dtype=float)
    seaad = merged["seaad_sign"].to_numpy(dtype=float)
    evaluable = (
        np.isfinite(rosmap) & np.isfinite(seaad) & (rosmap != 0) & (seaad != 0)
    )
    concordant = evaluable & (np.sign(rosmap) == np.sign(seaad))
    merged["_eval"] = evaluable
    merged["_conc"] = concordant

    grp = (
        merged.groupby("cell_type", sort=False)
        .agg(n_evaluable=("_eval", "sum"), n_concordant=("_conc", "sum"))
        .reset_index()
    )
    denom = grp["n_evaluable"].where(grp["n_evaluable"] > 0)
    grp["concordance"] = grp["n_concordant"] / denom
    grp["n_evaluable"] = grp["n_evaluable"].astype(int)
    grp["n_concordant"] = grp["n_concordant"].astype(int)
    grp = grp.sort_values(
        ["concordance", "n_evaluable", "cell_type"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)
    return grp[["cell_type", "n_evaluable", "n_concordant", "concordance"]]


def cross_region_sign_agreement(
    signs_dfc: pd.DataFrame,
    signs_mtg: pd.DataFrame,
    signs_mec: pd.DataFrame,
    frozen_df: pd.DataFrame,
) -> dict:
    """Cross-region SEA-AD sign agreement for the PRIMARY cell.

    On the frozen ``sign_interpretable`` subset, keeps the pairs that are
    evaluable (SEA-AD sign finite non-zero) in ALL three regions, then reports:
    pairwise region agreement (DFC-MTG, DFC-MEC, MTG-MEC), the 3-way agreement
    fraction (all three regions equal), and, among the pairs where all three
    regions agree, the concordance of that SEA-AD consensus sign with the ROSMAP
    sign. High cross-region agreement combined with low ROSMAP concordance among
    the agreeing pairs points to a cohort-level shift rather than cross-region
    small-N noise.
    """
    interp = frozen_df.loc[
        frozen_df["sign_interpretable"].fillna(False).astype(bool),
        ["cell_type", "gene", "effect_sign"],
    ].rename(columns={"effect_sign": "rosmap_sign"})
    merged = interp
    for name, sdf in (("DFC", signs_dfc), ("MTG", signs_mtg), ("MEC", signs_mec)):
        merged = merged.merge(
            sdf[["cell_type", "gene", "effect_sign"]].rename(
                columns={"effect_sign": f"sign_{name}"}
            ),
            on=["cell_type", "gene"],
            how="left",
            validate="one_to_one",
        )

    r = merged["rosmap_sign"].to_numpy(dtype=float)
    a = merged["sign_DFC"].to_numpy(dtype=float)
    b = merged["sign_MTG"].to_numpy(dtype=float)
    c = merged["sign_MEC"].to_numpy(dtype=float)

    def _ok(x: np.ndarray) -> np.ndarray:
        return np.isfinite(x) & (x != 0)

    triple = _ok(a) & _ok(b) & _ok(c) & _ok(r)
    n_triple = int(triple.sum())
    sa, sb, sc, sr = (
        np.sign(a[triple]),
        np.sign(b[triple]),
        np.sign(c[triple]),
        np.sign(r[triple]),
    )

    def _frac(mask: np.ndarray) -> float:
        return float(mask.sum()) / n_triple if n_triple else float("nan")

    all_agree = (sa == sb) & (sb == sc)
    n_all_agree = int(all_agree.sum())
    conc_among = (
        float((sa[all_agree] == sr[all_agree]).sum()) / n_all_agree
        if n_all_agree
        else float("nan")
    )
    return {
        "n_evaluable_triple": n_triple,
        "agree_dfc_mtg": _frac(sa == sb),
        "agree_dfc_mec": _frac(sa == sc),
        "agree_mtg_mec": _frac(sb == sc),
        "three_way_agreement": _frac(all_agree),
        "n_all_agree": n_all_agree,
        "rosmap_concordance_among_agreeing": conc_among,
    }


def outcome_comparison(observed: dict, null: dict) -> dict:
    """Per-region concordance by pathology x cognition outcome (reported straight).

    Re-pivots the 6 cells to ``{pathology: {outcome: {...}}}`` so the three
    cognition outcomes (harmonized_composite, CASI, MMSE) sit side by side within
    each pathology, each with its observed concordance, permutation p, valid-pair
    count, and the differing per-outcome donor count. No outcome is asserted to be
    "better".
    """
    obs_lookup = {
        (c["outcome"], c["pathology"]): c for c in observed.get("cells", [])
    }
    result: dict[str, dict] = {}
    for key, cell in null["cells"].items():
        outcome, pathology = key.split("__", 1)
        ocell = obs_lookup.get((outcome, pathology), {})
        result.setdefault(pathology, {})[outcome] = {
            "obs_concordance_interp": cell["obs_concordance_interp"],
            "p_interp": cell["p_interp"],
            "n_valid_interp": int(cell["n_valid_interp"]),
            "n_donors_included": cell.get("n_donors_included"),
            "n_outcome_nonnan": ocell.get("n_outcome_nonnan"),
        }
    return result


def pooling_readout(pooling_json: dict) -> dict:
    """Random-effects pooling summary for one region.

    Surfaces the I2 median/q75, heterogeneity fraction, directional agreement,
    and counts the pooled pairs whose 95% CI excludes 0 (a consistent-nonzero
    pooled effect). The low-I2-at-small-N caveat (low power to DETECT
    heterogeneity, not proven homogeneity) is carried in the report prose.
    """
    agg = pooling_json.get("aggregate", {})
    pairs = pooling_json.get("pairs", [])
    n_excl = 0
    for p in pairs:
        lo, hi = p.get("ci_lo"), p.get("ci_hi")
        if lo is None or hi is None:
            continue
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        if lo > 0 or hi < 0:
            n_excl += 1
    n_pooled = agg.get("n_pairs_pooled")
    frac_excl = (n_excl / n_pooled) if n_pooled else float("nan")
    return {
        "region": pooling_json.get("region"),
        "n_pairs_pooled": n_pooled,
        "i2_median": agg.get("i2_median"),
        "i2_q75": agg.get("i2_q75"),
        "n_heterogeneous": agg.get("n_heterogeneous"),
        "frac_heterogeneous": agg.get("frac_heterogeneous"),
        "n_directional_evaluable": agg.get("n_directional_evaluable"),
        "n_directional_concordant": agg.get("n_directional_concordant"),
        "directional_agreement": agg.get("directional_agreement"),
        "n_ci_excludes_zero": n_excl,
        "frac_ci_excludes_zero": frac_excl,
    }


def _gap(cell: dict) -> tuple[float, float]:
    """(null median as a fraction, observed minus that fraction) for one cell."""
    n_valid = int(cell["n_valid_interp"])
    q50 = cell.get("null_q50")
    if q50 is None or not n_valid:
        return float("nan"), float("nan")
    q50_frac = q50 / n_valid
    return q50_frac, cell["obs_concordance_interp"] - q50_frac


def specificity_readout(
    substrate_null: dict, control_null: dict, primary_key: str = PRIMARY_KEY
) -> dict:
    """Primary-cell substrate vs control-CT concordance, side by side.

    Both nulls share the same 6-cell keying; this reads the PRIMARY cell from
    each so the resilience substrate and the negative-control cell types are
    directly comparable (observed concordance + permutation p + n).

    Reports the margin BOTH ways, because they can disagree in sign. ``delta`` is the
    raw concordance difference. ``delta_gap`` is the difference of the null-calibrated
    gaps, and it is the one consistent with how this report reads every other result:
    the frozen substrate is predominantly protective, so its composition-matched null
    baseline is already high, and the control substrate has a DIFFERENT composition and
    therefore a different baseline. Subtracting two raw concordances compares two
    numbers standing on different floors, which can show the substrate beating a
    control whose excess over its own null is in fact the larger of the two.

    The two margins are not interchangeable and neither is a test of the difference:
    they are point estimates over different pair sets with different denominators, and
    no uncertainty is attached to either.
    """
    s = substrate_null["cells"][primary_key]
    c = control_null["cells"][primary_key]
    s_null, s_gap = _gap(s)
    c_null, c_gap = _gap(c)
    return {
        "region": substrate_null.get("region"),
        "substrate_concordance": s["obs_concordance_interp"],
        "substrate_p": s["p_interp"],
        "substrate_n_valid": int(s["n_valid_interp"]),
        "substrate_null_q50_frac": s_null,
        "substrate_gap": s_gap,
        "control_concordance": c["obs_concordance_interp"],
        "control_p": c["p_interp"],
        "control_n_valid": int(c["n_valid_interp"]),
        "control_null_q50_frac": c_null,
        "control_gap": c_gap,
        "delta": s["obs_concordance_interp"] - c["obs_concordance_interp"],
        "delta_gap": s_gap - c_gap,
    }


# --------------------------------------------------------------------------
# Assembly helpers.
# --------------------------------------------------------------------------
def assemble_ct_region_matrix(per_ct_by_region: dict) -> list[dict]:
    """Pivot the per-region per-CT tables to a cell-type x region matrix.

    One row per cell type carrying each region's concordance and n_evaluable,
    plus the mean concordance across the regions where the cell type is
    evaluable (used only for ranking). Cell types are listed in descending mean
    concordance (missing means last).
    """
    order: list[str] = []
    seen: set[str] = set()
    lookups: dict[str, dict] = {}
    for region in REGIONS:
        df = per_ct_by_region.get(region)
        if df is None:
            continue
        lookups[region] = {r["cell_type"]: r for r in df.to_dict("records")}
        for ct in df["cell_type"]:
            if ct not in seen:
                seen.add(ct)
                order.append(ct)

    rows: list[dict] = []
    for ct in order:
        row: dict = {"cell_type": ct}
        vals: list[float] = []
        for region in REGIONS:
            rec = lookups.get(region, {}).get(ct)
            conc = rec["concordance"] if rec else None
            row[f"{region}_concordance"] = conc
            row[f"{region}_n_evaluable"] = rec["n_evaluable"] if rec else None
            row[f"{region}_n_concordant"] = rec["n_concordant"] if rec else None
            if conc is not None and np.isfinite(conc):
                vals.append(float(conc))
        row["mean_concordance"] = float(np.mean(vals)) if vals else float("nan")
        rows.append(row)

    rows.sort(
        key=lambda r: (
            np.isnan(r["mean_concordance"]),
            -np.nan_to_num(r["mean_concordance"], nan=-1.0),
        )
    )
    return rows


def build_forest_data(
    pooling_by_region: dict, primary_cell: tuple[str, str] = PRIMARY_CELL
) -> dict:
    """Per primary pair: ROSMAP beta/se + per-region SEA-AD beta/se + pooled.

    Assembled from the per-region pooling JSONs (each pooling JSON is the
    PRIMARY cell: ROSMAP cogn_global x gpath vs SEA-AD harmonized_composite x
    neuropath_gpath_mirror). The ROSMAP beta/se are identical across regions and
    kept once; the SEA-AD and pooled quantities are kept per region. No figure is
    rendered.
    """
    order: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    rosmap: dict[tuple[str, str], dict] = {}
    per_region: dict[tuple[str, str], dict] = {}
    for region in REGIONS:
        pj = pooling_by_region.get(region)
        if pj is None:
            continue
        for p in pj.get("pairs", []):
            key = (p["cell_type"], p["gene"])
            if key not in seen:
                seen.add(key)
                order.append(key)
                rosmap[key] = {
                    "rosmap_beta": p.get("rosmap_beta"),
                    "rosmap_se": p.get("rosmap_se"),
                }
            per_region.setdefault(key, {})[region] = {
                "seaad_beta": p.get("seaad_beta"),
                "seaad_se": p.get("seaad_se"),
                "beta_pool": p.get("beta_pool"),
                "se_pool": p.get("se_pool"),
                "ci_lo": p.get("ci_lo"),
                "ci_hi": p.get("ci_hi"),
            }

    pairs = []
    for key in order:
        ct, gene = key
        pairs.append(
            {
                "cell_type": ct,
                "gene": gene,
                "rosmap_beta": rosmap[key]["rosmap_beta"],
                "rosmap_se": rosmap[key]["rosmap_se"],
                "regions": per_region.get(key, {}),
            }
        )
    return {
        "primary_cell": {"outcome": primary_cell[0], "pathology": primary_cell[1]},
        "regions": REGIONS,
        "pairs": pairs,
    }


def load_region_inputs(
    seaad_dir: Path, region: str, primary_outcome: str = PRIMARY_CELL[0]
) -> tuple:
    """Load the committed inputs for one region (observed/null/pooling/control/signs)."""
    seaad_dir = Path(seaad_dir)
    observed = json.loads(
        (seaad_dir / f"replication_observed_{region}.json").read_text()
    )
    null = json.loads((seaad_dir / f"replication_null_{region}.json").read_text())
    pooling = json.loads((seaad_dir / f"pooling_{region}.json").read_text())
    control = json.loads(
        (seaad_dir / "negctrl_control_ct" / f"replication_null_{region}.json").read_text()
    )
    signs_name = f"signs_{region}_{primary_outcome}_{PRIMARY_CELL[1]}.csv"
    signs = pd.read_csv(seaad_dir / signs_name)
    return observed, null, pooling, control, signs


def build_report(
    seaad_dir: Path,
    frozen_df: pd.DataFrame,
    outcomes: list[str] | None = None,
) -> tuple[dict, dict]:
    """Assemble the full report dict + the forest-data dict from committed files.

    ``outcomes`` selects the cognition constructs, so the co-pathology-corrected arm
    assembles through this same path instead of a one-off script. Its first entry is
    the PRIMARY outcome, matching the two replication drivers' ``--outcomes``
    convention, and it determines the signs CSV name and the primary cell every
    section keys off. Defaults to the shipped 3-outcome list.
    """
    outcomes = list(outcomes) if outcomes else list(OUTCOMES)
    primary_cell = (outcomes[0], PATHOLOGIES[0])
    primary_key = f"{primary_cell[0]}__{primary_cell[1]}"

    concordance: dict = {}
    per_ct_records: dict = {}
    per_ct_dfs: dict = {}
    outcome_cmp: dict = {}
    pooling_rd: dict = {}
    specificity: dict = {}
    signs_by_region: dict = {}
    pooling_by_region: dict = {}
    headline: dict = {}

    for region in REGIONS:
        observed, null, pooling, control, signs = load_region_inputs(
            seaad_dir, region, primary_cell[0]
        )
        concordance[region] = concordance_matrix(observed, null)
        ct_df = per_ct_concordance(signs, frozen_df)
        per_ct_dfs[region] = ct_df
        per_ct_records[region] = ct_df.to_dict("records")
        outcome_cmp[region] = outcome_comparison(observed, null)
        pooling_rd[region] = pooling_readout(pooling)
        specificity[region] = specificity_readout(null, control, primary_key)
        signs_by_region[region] = signs
        pooling_by_region[region] = pooling
        headline[region] = next(
            r for r in concordance[region] if r["is_primary"]
        )

    ct_region_matrix = assemble_ct_region_matrix(per_ct_dfs)
    cross_region = cross_region_sign_agreement(
        signs_by_region["DFC"],
        signs_by_region["MTG"],
        signs_by_region["MEC"],
        frozen_df,
    )
    forest = build_forest_data(pooling_by_region, primary_cell)

    report = {
        "primary_cell": {"outcome": primary_cell[0], "pathology": primary_cell[1]},
        "outcomes": outcomes,
        "regions": REGIONS,
        "concordance_matrix": concordance,
        "per_ct_concordance": per_ct_records,
        "ct_region_matrix": ct_region_matrix,
        "cross_region_agreement": cross_region,
        "outcome_comparison": outcome_cmp,
        "pooling": pooling_rd,
        "specificity": specificity,
        "headline": headline,
    }
    return report, forest


# --------------------------------------------------------------------------
# Serialization + Markdown rendering.
# --------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serializable: {type(o)!r}")


def _f(x, nd: int = 3) -> str:
    if x is None:
        return "NA"
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return str(x)
    if np.isnan(xf):
        return "NA"
    return f"{xf:.{nd}f}"


def _i(x) -> str:
    if x is None:
        return "NA"
    try:
        xf = float(x)
        if np.isnan(xf):
            return "NA"
        return str(int(xf))
    except (TypeError, ValueError):
        return str(x)


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    pc = report["primary_cell"]
    lines.append("# SEA-AD moderation-replication report")
    lines.append("")
    lines.append(
        "Primary cell = cognition `{outcome}` x pathology `{pathology}` "
        "(ROSMAP anchor = cogn_global x gpath). Primary metric = sign "
        "concordance on the frozen `sign_interpretable` subset vs a "
        "composition-matched permutation null (`p_interp`).".format(**pc)
    )
    lines.append("")

    # Headline: primary cell across regions.
    lines.append("## Headline: primary cell across regions")
    lines.append("")
    lines.append(
        "| Region | n donors | obs concordance | null median frac | gap | p_interp |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for region in report["regions"]:
        h = report["headline"][region]
        lines.append(
            f"| {region} | {_i(h['n_donors_included'])} | "
            f"{_f(h['obs_concordance_interp'])} | {_f(h['null_q50_frac'])} | "
            f"{_f(h['gap'])} | {_f(h['p_interp'])} |"
        )
    lines.append("")
    lines.append(
        "The gap is the null-calibrated signal (observed minus the "
        "composition-matched null median). A high observed concordance with a "
        "small gap reflects the marginal bias (the frozen substrate is "
        "predominantly protective), not an above-chance replication."
    )
    lines.append("")

    # Full 6-cell concordance matrix per region.
    lines.append("## Concordance matrix (6 cells per region)")
    lines.append("")
    for region in report["regions"]:
        lines.append(f"### {region}")
        lines.append("")
        lines.append(
            "| outcome | pathology | primary | n valid | obs conc | "
            "null median frac | gap | p_interp |"
        )
        lines.append("| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |")
        for row in report["concordance_matrix"][region]:
            star = "*" if row["is_primary"] else ""
            lines.append(
                f"| {row['outcome']} | {row['pathology']} | {star} | "
                f"{_i(row['n_valid_interp'])} | {_f(row['obs_concordance_interp'])} | "
                f"{_f(row['null_q50_frac'])} | {_f(row['gap'])} | "
                f"{_f(row['p_interp'])} |"
            )
        lines.append("")

    # Per-CT x region matrix.
    lines.append("## Per-cell-type x region concordance (primary cell)")
    lines.append("")
    lines.append(
        "Observed concordance (n_concordant / n_evaluable) on the interpretable "
        "subset, per cell type, for each region. Shows which cell types carry or "
        "lose the replication and whether the same cell types replicate across "
        "regions."
    )
    lines.append("")
    lines.append(
        "| cell_type | DFC conc (n) | MTG conc (n) | MEC conc (n) | mean |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for row in report["ct_region_matrix"]:
        cells = []
        for region in REGIONS:
            conc = row.get(f"{region}_concordance")
            n = row.get(f"{region}_n_evaluable")
            cells.append(f"{_f(conc)} ({_i(n)})")
        lines.append(
            f"| {row['cell_type']} | {cells[0]} | {cells[1]} | {cells[2]} | "
            f"{_f(row['mean_concordance'])} |"
        )
    lines.append("")

    # Cross-region agreement.
    cra = report["cross_region_agreement"]
    lines.append("## Cross-region SEA-AD sign agreement (primary cell)")
    lines.append("")
    lines.append(
        f"On the {cra['n_evaluable_triple']} interpretable pairs evaluable in all "
        "three regions:"
    )
    lines.append("")
    lines.append("| statistic | value |")
    lines.append("| --- | ---: |")
    lines.append(f"| DFC-MTG agreement | {_f(cra['agree_dfc_mtg'])} |")
    lines.append(f"| DFC-MEC agreement | {_f(cra['agree_dfc_mec'])} |")
    lines.append(f"| MTG-MEC agreement | {_f(cra['agree_mtg_mec'])} |")
    lines.append(f"| 3-way agreement | {_f(cra['three_way_agreement'])} |")
    lines.append(
        f"| ROSMAP concordance among the {cra['n_all_agree']} all-agree pairs | "
        f"{_f(cra['rosmap_concordance_among_agreeing'])} |"
    )
    lines.append("")
    lines.append(
        "High cross-region agreement with lower ROSMAP concordance among the "
        "agreeing pairs would indicate a cohort-level shift (SEA-AD regions agree "
        "with each other but differ from ROSMAP) rather than cross-region "
        "small-N noise."
    )
    lines.append("")

    # Outcome comparison.
    lines.append("## Outcome comparison (per region, reported straight)")
    lines.append("")
    for region in report["regions"]:
        lines.append(f"### {region}")
        lines.append("")
        lines.append(
            "| pathology | outcome | obs conc | p_interp | n valid | n donors |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        oc = report["outcome_comparison"][region]
        for pathology in PATHOLOGIES:
            for outcome in report.get("outcomes", OUTCOMES):
                d = oc.get(pathology, {}).get(outcome)
                if d is None:
                    continue
                lines.append(
                    f"| {pathology} | {outcome} | "
                    f"{_f(d['obs_concordance_interp'])} | {_f(d['p_interp'])} | "
                    f"{_i(d['n_valid_interp'])} | {_i(d['n_donors_included'])} |"
                )
        lines.append("")
    lines.append(
        "The cognition outcomes differ in donor count (CASI is available in fewer "
        "donors than the harmonized composite or MMSE), so the outcomes are not "
        "directly comparable in power. No outcome is asserted to be better."
    )
    lines.append("")

    # Pooling.
    lines.append("## Random-effects pooling (per region)")
    lines.append("")
    lines.append(
        "| Region | n pooled | I2 median | I2 q75 | frac het | directional agr | "
        "n CI excl 0 | frac CI excl 0 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for region in report["regions"]:
        pr = report["pooling"][region]
        lines.append(
            f"| {region} | {_i(pr['n_pairs_pooled'])} | {_f(pr['i2_median'])} | "
            f"{_f(pr['i2_q75'])} | {_f(pr['frac_heterogeneous'])} | "
            f"{_f(pr['directional_agreement'])} | {_i(pr['n_ci_excludes_zero'])} | "
            f"{_f(pr['frac_ci_excludes_zero'])} |"
        )
    lines.append("")
    lines.append(
        "Low I2 at the small SEA-AD sample size reflects low power to DETECT "
        "between-cohort heterogeneity, not proven homogeneity. The pooled 95% CI "
        "excluding 0 indicates a consistent-direction nonzero pooled effect for "
        "those pairs."
    )
    lines.append("")

    # Specificity.
    lines.append("## Specificity (substrate vs control cell types)")
    lines.append("")
    lines.append(
        "| Region | substrate conc (null, gap, p) | control-CT conc (null, gap, p) | "
        "raw delta | GAP delta |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for region in report["regions"]:
        sp = report["specificity"][region]
        lines.append(
            f"| {region} | {_f(sp['substrate_concordance'])} "
            f"({_f(sp['substrate_null_q50_frac'])}, {_f(sp['substrate_gap'])}, "
            f"{_f(sp['substrate_p'])}) | {_f(sp['control_concordance'])} "
            f"({_f(sp['control_null_q50_frac'])}, {_f(sp['control_gap'])}, "
            f"{_f(sp['control_p'])}) | {_f(sp['delta'])} | {_f(sp['delta_gap'])} |"
        )
    lines.append("")
    lines.append(
        "**Read the GAP delta, not the raw delta.** The control substrate has a "
        "different composition from the frozen substrate and therefore a different "
        "composition-matched null baseline, so the raw difference compares two "
        "concordances standing on different floors. The same calibration this report "
        "applies to every other result applies here. Where the two disagree in sign, "
        "the substrate's apparent margin over the control is a baseline difference "
        "rather than a difference in signal. Neither margin is a TEST of the "
        "difference: they are point estimates over different pair sets with different "
        "denominators (the control-CT set is roughly half the substrate's, and the "
        "housekeeping set is an order of magnitude smaller still), and no uncertainty "
        "is attached to either."
    )
    lines.append("")

    # Honest framing.
    lines.append("## Framing")
    lines.append("")
    lines.append(
        "This is a PARTIAL, region-heterogeneous replication. The pre-registered "
        "primary cell (harmonized_composite x neuropath_gpath_mirror in DFC) is "
        "the weakest; MTG is the strongest and MEC is intermediate. Raw sign "
        "concordance is high across the board, but a large share of it is a "
        "marginal (composition) effect because the frozen substrate is "
        "predominantly protective, so the composition-matched null baseline is "
        "already high. The null-calibrated gap and `p_interp` are the honest "
        "readouts. At N of roughly 77 to 81 donors per region, power is limited. "
        "No pass/fail verdict is asserted."
    )
    lines.append("")
    return "\n".join(lines)


def render_master_info(report: dict) -> str:
    lines: list[str] = []
    pc = report["primary_cell"]
    lines.append("## EXP-0XX: SEA-AD moderation replication (Analysis 1)")
    lines.append("")
    lines.append("**Setup.** ")
    lines.append(
        "Re-fit the DEPLOYED ROSMAP interaction estimand on the frozen "
        "moderation substrate (910 `(cell_type, gene)` pairs; 595 "
        "`sign_interpretable`) in three SEA-AD regions (DFC, MTG, MEC), across a "
        "3x2 cognition x pathology matrix. Primary metric = sign concordance on "
        f"the interpretable subset vs a composition-matched permutation null "
        f"(1000 perm, 4 strata). Primary cell = `{pc['outcome']}` x "
        f"`{pc['pathology']}` (ROSMAP anchor cogn_global x gpath)."
    )
    lines.append("")
    lines.append("**Primary-cell result (per region).**")
    lines.append("")
    lines.append("| Region | n | obs conc | null median | gap | p_interp |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for region in report["regions"]:
        h = report["headline"][region]
        lines.append(
            f"| {region} | {_i(h['n_donors_included'])} | "
            f"{_f(h['obs_concordance_interp'])} | {_f(h['null_q50_frac'])} | "
            f"{_f(h['gap'])} | {_f(h['p_interp'])} |"
        )
    lines.append("")
    lines.append("**Pooling (per region).**")
    lines.append("")
    lines.append("| Region | I2 median | frac het | directional agr | frac CI excl 0 |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for region in report["regions"]:
        pr = report["pooling"][region]
        lines.append(
            f"| {region} | {_f(pr['i2_median'])} | {_f(pr['frac_heterogeneous'])} | "
            f"{_f(pr['directional_agreement'])} | {_f(pr['frac_ci_excludes_zero'])} |"
        )
    lines.append("")
    lines.append("**Specificity (substrate vs control cell types).**")
    lines.append("")
    lines.append(
        "| Region | substrate conc (p) | control conc (p) | raw delta | GAP delta |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for region in report["regions"]:
        sp = report["specificity"][region]
        lines.append(
            f"| {region} | {_f(sp['substrate_concordance'])} "
            f"({_f(sp['substrate_p'])}) | {_f(sp['control_concordance'])} "
            f"({_f(sp['control_p'])}) | {_f(sp['delta'])} | {_f(sp['delta_gap'])} |"
        )
    lines.append("")
    lines.append(
        "The GAP delta is the null-calibrated specificity margin (each substrate minus "
        "its OWN composition-matched null median) and is the readout consistent with "
        "the rest of this entry. Neither margin tests the difference."
    )
    lines.append("")
    cra = report["cross_region_agreement"]
    lines.append(
        f"**Cross-region agreement (primary cell, {cra['n_evaluable_triple']} "
        f"triple-evaluable pairs).** 3-way agreement "
        f"{_f(cra['three_way_agreement'])}; ROSMAP concordance among the "
        f"{cra['n_all_agree']} all-agree pairs "
        f"{_f(cra['rosmap_concordance_among_agreeing'])}."
    )
    lines.append("")
    lines.append(
        "**Framing.** PARTIAL, region-heterogeneous replication. Pre-registered "
        "DFC primary cell NS; MTG strongest; MEC intermediate. Raw concordance "
        "is largely a marginal (composition) effect (substrate predominantly "
        "protective, so the composition-matched null baseline is high); the "
        "null-calibrated gap and `p_interp` are the honest readouts. N ~ 77 to "
        "81 per region limits power. No pass/fail verdict."
    )
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI.
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seaad-dir", type=Path, default=DEFAULT_SEAAD_DIR)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Report output dir (defaults to --seaad-dir).",
    )
    # Mirrors the --outcomes seam on the two replication drivers; first entry is the
    # PRIMARY outcome. Defaulted, never required, so the shipped arm is unchanged.
    parser.add_argument(
        "--outcomes", nargs="+", default=None,
        help=f"Cognition constructs, first is primary (default: {OUTCOMES}).",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir) if args.out_dir is not None else Path(args.seaad_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen_df = pd.read_csv(args.frozen)
    logger.info("Loaded frozen substrate: %d pairs <- %s", len(frozen_df), args.frozen)

    report, forest = build_report(args.seaad_dir, frozen_df, args.outcomes)

    report_path = out_dir / "replication_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (out_dir / "forest_data.json").write_text(
        json.dumps(forest, indent=2, allow_nan=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    (out_dir / "replication_report.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    (out_dir / "MASTER_INFO_ENTRY.md").write_text(
        render_master_info(report), encoding="utf-8"
    )
    logger.info("Wrote replication report -> %s", report_path)
    return report


if __name__ == "__main__":
    main()
