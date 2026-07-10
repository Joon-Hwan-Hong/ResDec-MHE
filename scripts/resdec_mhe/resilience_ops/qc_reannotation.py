"""Task 2.2: re-annotation QC gate for the SEA-AD moderation replication.

Phase 2 of the SEA-AD moderation replication. After Task 2.1
(``reannotate_seaad.py``) re-annotates a SEA-AD region to the Siletti-31
supercluster taxonomy with ``cell_type_mapper`` 1.6.1, this script audits the
MAPPING BEHAVIOR before the labels are trusted for pseudobulk. It runs three
descriptive checks and an advisory gate:

  (a) CONFIDENCE. The distribution of the per-nucleus
      ``supercluster_bootstrapping_probability`` in the SEA-AD region, compared
      to the deployed ROSMAP labels. The ROSMAP reference is read from the
      Green-DLPFC h5ad obs (the dominant component of the deployed ROSMAP
      labels); a large SEA-AD-minus-ROSMAP shift is a sign of a gene-space or
      normalization mismatch rather than a biological difference.

  (b) CROSS-TAB CONCORDANCE. The full native SEA-AD subclass x assigned Siletti
      supercluster contingency. For each substrate supercluster we report
      RECALL and PURITY against the reviewed native-subclass -> supercluster
      substrate map, plus, for every native subclass, its top-3 assigned
      superclusters. The top-3 is reported straight (ordered by the data) so a
      surprising re-mapping is visible rather than hidden by the expected map.

  (c) YIELD. Per substrate supercluster, the per-donor nucleus-count
      distribution and, at each ``--min-cells-thresholds`` value, the number of
      donor x cell-type cells below it. This surfaces where a pseudobulk
      profile would rest on too few nuclei, with attention to the rare
      superclusters (Splatter, whose native source is the Sst Chodl subclass).

The GATE is DESCRIPTIVE and ADVISORY: the human operator decides. The script
always exits 0 and records a ``recommended`` value of ``"REVIEW"`` or ``"PASS"``
with the reasons. A failure on a PRIMARY substrate supercluster (the three
best-powered, non-rare types) drives a ``REVIEW`` recommendation; incoherence or
sparsity on a rare or non-primary supercluster is an expected, reported
limitation, not a failure.

No statistical method is substituted here: recall and purity are the plain
fractions defined below, and the gate only reads them.
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]

# The deployed ROSMAP confidence reference: the Green-DLPFC component of the
# deployed ROSMAP labels (the dominant component of the merge). Scope is recorded
# in the JSON so the comparison is not over-read as the whole deployed cohort.
DEFAULT_ROSMAP_LABELS_H5AD = Path(
    "/host/milan/tank/Joon/__datasets/ROSMAP/DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad"
)
ROSMAP_REFERENCE_SCOPE = (
    "Green-DLPFC component of the deployed ROSMAP labels (dominant component of "
    "the Green-DLPFC + Xiong-2025-111 merge); confidence distribution only"
)

# Reviewed native-subclass -> Siletti-supercluster substrate map (design element,
# hardcoded exactly). Only the substrate (cortical excitatory + inhibitory)
# subclasses appear here; L5 ET, glia, and vascular subclasses are non-substrate
# and are NOT asserted, only reported (see native_subclass_top3).
EXPECTED_SUBSTRATE: dict[str, str] = {
    "L2/3 IT": "Upper-layer intratelencephalic",
    "L4 IT": "Upper-layer intratelencephalic",
    "L5 IT": "Deep-layer intratelencephalic",
    "L6 IT": "Deep-layer intratelencephalic",
    "L6 IT Car3": "Deep-layer intratelencephalic",
    "L5/6 NP": "Deep-layer near-projecting",
    "L6 CT": "Deep-layer corticothalamic and 6b",
    "L6b": "Deep-layer corticothalamic and 6b",
    "Pvalb": "MGE interneuron",
    "Sst": "MGE interneuron",
    "Vip": "CGE interneuron",
    "Lamp5": "CGE interneuron",
    "Sncg": "CGE interneuron",
    "Pax6": "CGE interneuron",
    "Lamp5 Lhx6": "LAMP5-LHX6 and Chandelier",
    "Chandelier": "LAMP5-LHX6 and Chandelier",
    "Sst Chodl": "Splatter",
}

# Native subclasses that legitimately span MULTIPLE substrate superclusters and
# so cannot be scored against a single expected target. SEA-AD "EC IT" is the
# entorhinal IT population: verified in MEC to distribute across both Upper-layer
# and Deep-layer IT (entorhinal layer II/III/V IT neurons), which is correct
# biology. Scoring it against one target depresses purity when omitted or recall
# when forced to Upper-IT, so it is excluded from the recall/purity denominators
# and reported via the full native x supercluster contingency instead.
EXCLUDE_NATIVES_FROM_CONCORDANCE: frozenset[str] = frozenset({"EC IT"})

# The eight substrate superclusters, in report order.
SUBSTRATE_SUPERCLUSTERS: list[str] = [
    "Upper-layer intratelencephalic",
    "Deep-layer intratelencephalic",
    "Deep-layer corticothalamic and 6b",
    "Deep-layer near-projecting",
    "MGE interneuron",
    "CGE interneuron",
    "LAMP5-LHX6 and Chandelier",
    "Splatter",
]

# The three primary substrate superclusters: best-powered and non-rare. A
# concordance or presence failure on ANY of these drives a REVIEW; a failure on
# the rare or non-primary others is recorded as a limitation, not a REVIEW.
PRIMARY_SUBSTRATE: list[str] = [
    "Upper-layer intratelencephalic",
    "Deep-layer intratelencephalic",
    "MGE interneuron",
]

# The 24 SEA-AD (Allen) native subclasses. The 17 in EXPECTED_SUBSTRATE are the
# substrate source; L5 ET and the glia/vascular subclasses are non-substrate and
# are reported (where they land) but never asserted.
NATIVE_SUBCLASSES: list[str] = [
    "Astrocyte",
    "Chandelier",
    "Endothelial",
    "Immune",
    "L2/3 IT",
    "L4 IT",
    "L5 ET",
    "L5 IT",
    "L5/6 NP",
    "L6 CT",
    "L6 IT",
    "L6 IT Car3",
    "L6b",
    "Lamp5",
    "Lamp5 Lhx6",
    "OPC",
    "Oligodendrocyte",
    "Pax6",
    "Pvalb",
    "Sncg",
    "Sst",
    "Sst Chodl",
    "VLMC & Perivascular",
    "Vip",
]

# Quantiles reported for the confidence distributions.
QUANTILES: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)

_CONFIDENCE_COL = "supercluster_bootstrapping_probability"
_SUPERCLUSTER_COL = "supercluster_name"
_NATIVE_COL = "native_subclass"
_DONOR_COL = "donor_id"


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested with synthetic data; no real-data dependency).
# ---------------------------------------------------------------------------
def invert_substrate_map(
    expected_substrate: dict[str, str],
) -> dict[str, set[str]]:
    """Invert the native->supercluster map to supercluster->set(native).

    The concordance recall/purity for a substrate supercluster is defined
    against the SET of native subclasses that map to it, so the inverse map is
    the primitive both quantities read.
    """
    inverse: dict[str, set[str]] = {}
    for native_sub, supercluster in expected_substrate.items():
        inverse.setdefault(supercluster, set()).add(native_sub)
    return inverse


def compute_recall_purity(
    table: pd.DataFrame,
    expected_substrate: dict[str, str],
    substrate_superclusters: list[str],
    exclude_natives: frozenset[str] = EXCLUDE_NATIVES_FROM_CONCORDANCE,
) -> dict[str, dict]:
    """Recall and purity per substrate supercluster from the per-nucleus table.

    For a substrate supercluster S with expected native set N(S):

      RECALL(S)  = (# nuclei with native_subclass in N(S) AND assigned S)
                   / (# nuclei with native_subclass in N(S))
      PURITY(S)  = (# nuclei with native_subclass in N(S) AND assigned S)
                   / (# nuclei assigned S)

    Recall answers "of the nuclei that should map to S, how many did"; purity
    answers "of the nuclei mapped to S, how many should have been". A
    denominator of zero yields ``None`` (undefined), which the gate treats as a
    presence failure rather than silently as 1.0.
    """
    inverse = invert_substrate_map(expected_substrate)
    # Drop split-native rows (e.g. entorhinal "EC IT") from the concordance so
    # recall/purity are scored on natives that map to a single substrate target.
    if exclude_natives:
        table = table.loc[
            ~table[_NATIVE_COL].astype(object).isin(set(exclude_natives))
        ]
    native = table[_NATIVE_COL].astype(object)
    assigned = table[_SUPERCLUSTER_COL].astype(object)

    out: dict[str, dict] = {}
    for supercluster in substrate_superclusters:
        expected_natives = sorted(inverse.get(supercluster, set()))
        in_expected = native.isin(expected_natives)
        is_assigned = assigned == supercluster
        n_expected_native = int(in_expected.sum())
        n_assigned = int(is_assigned.sum())
        n_correct = int((in_expected & is_assigned).sum())
        recall = (n_correct / n_expected_native) if n_expected_native else None
        purity = (n_correct / n_assigned) if n_assigned else None
        out[supercluster] = {
            "recall": recall,
            "purity": purity,
            "n_expected_native": n_expected_native,
            "n_assigned": n_assigned,
            "n_correct": n_correct,
            "expected_native_subclasses": expected_natives,
        }
    return out


def compute_contingency(table: pd.DataFrame) -> pd.DataFrame:
    """Full native_subclass x supercluster_name contingency of counts.

    Rows are native subclasses, columns are assigned superclusters. NaN in
    either factor is dropped. Cast to object so unused categorical levels do not
    materialize as all-zero rows or columns.
    """
    sub = table.dropna(subset=[_NATIVE_COL, _SUPERCLUSTER_COL])
    if sub.empty:
        return pd.DataFrame()
    return pd.crosstab(
        sub[_NATIVE_COL].astype(object), sub[_SUPERCLUSTER_COL].astype(object)
    )


def native_top3_from_contingency(
    contingency: pd.DataFrame, top_n: int = 3
) -> dict[str, dict]:
    """Top-``top_n`` assigned superclusters per native subclass, ordered by data.

    For each native subclass (row), rank its assigned superclusters by count
    descending, breaking ties by supercluster name ascending (deterministic),
    and report the leading ``top_n`` with their within-subclass fractions. This
    exposes surprising re-mappings that the expected map would otherwise hide.
    """
    out: dict[str, dict] = {}
    if contingency.empty:
        return out
    for native_sub in contingency.index:
        row = contingency.loc[native_sub]
        total = int(row.sum())
        if total == 0:
            out[str(native_sub)] = {"n_total": 0, "top": []}
            continue
        items = sorted(
            ((str(sc), int(cnt)) for sc, cnt in row.items() if int(cnt) > 0),
            key=lambda kv: (-kv[1], kv[0]),
        )
        out[str(native_sub)] = {
            "n_total": total,
            "top": [
                {"supercluster_name": sc, "n": cnt, "fraction": cnt / total}
                for sc, cnt in items[:top_n]
            ],
        }
    return out


def compute_yield(
    table: pd.DataFrame,
    substrate_superclusters: list[str],
    thresholds: list[int],
) -> dict[str, dict]:
    """Per-donor nucleus-count distribution per substrate supercluster.

    For each substrate supercluster, count the nuclei assigned to it per donor,
    across ALL donors in the region (a donor with none of that supercluster
    contributes a 0). Report min/median/max of that per-donor vector and, at
    each threshold, the number of donors whose count falls below it (the number
    of donor x cell-type cells too sparse to pseudobulk reliably).
    """
    donors = sorted(str(d) for d in table[_DONOR_COL].dropna().unique())
    assigned = table[_SUPERCLUSTER_COL].astype(object)
    donor_col = table[_DONOR_COL].astype(object)

    out: dict[str, dict] = {}
    for supercluster in substrate_superclusters:
        is_ct = assigned == supercluster
        counts_by_donor = donor_col[is_ct].value_counts()
        per_donor_counts = {d: int(counts_by_donor.get(d, 0)) for d in donors}
        vec = np.array(list(per_donor_counts.values()), dtype=int)
        below = {str(t): int((vec < t).sum()) for t in thresholds}
        out[supercluster] = {
            "n_donors": len(donors),
            "per_donor_counts": per_donor_counts,
            "min": int(vec.min()) if vec.size else 0,
            "median": float(np.median(vec)) if vec.size else 0.0,
            "max": int(vec.max()) if vec.size else 0,
            "below_threshold_counts": below,
        }
    return out


def compute_confidence_stats(values) -> dict:
    """Mean, median, and QUANTILES of a confidence vector (NaN-dropped)."""
    arr = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
    if arr.size == 0:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "quantiles": {str(q): None for q in QUANTILES},
        }
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "quantiles": {str(q): float(np.quantile(arr, q)) for q in QUANTILES},
    }


def compute_confidence_by_ct(
    table: pd.DataFrame, substrate_superclusters: list[str]
) -> dict[str, dict]:
    """Per-substrate-supercluster confidence mean/median from the table."""
    conf = pd.to_numeric(table[_CONFIDENCE_COL], errors="coerce")
    assigned = table[_SUPERCLUSTER_COL].astype(object)
    out: dict[str, dict] = {}
    for supercluster in substrate_superclusters:
        vals = conf[assigned == supercluster]
        stats = compute_confidence_stats(vals)
        out[supercluster] = {
            "n": stats["n"],
            "mean": stats["mean"],
            "median": stats["median"],
        }
    return out


def _delta(a, b):
    """SEA-AD minus ROSMAP, or None when either side is undefined."""
    if a is None or b is None:
        return None
    return float(a) - float(b)


def confidence_deltas(
    seaad: dict, rosmap: dict, substrate_superclusters: list[str]
) -> dict:
    """SEA-AD-minus-ROSMAP deltas for the overall + per-CT confidence stats."""
    overall = {
        "mean": _delta(seaad["overall"]["mean"], rosmap["overall"]["mean"]),
        "median": _delta(
            seaad["overall"]["median"], rosmap["overall"]["median"]
        ),
        "quantiles": {
            str(q): _delta(
                seaad["overall"]["quantiles"][str(q)],
                rosmap["overall"]["quantiles"][str(q)],
            )
            for q in QUANTILES
        },
    }
    per_ct = {}
    for supercluster in substrate_superclusters:
        s = seaad["per_substrate_ct"][supercluster]
        r = rosmap["per_substrate_ct"][supercluster]
        per_ct[supercluster] = {
            "mean": _delta(s["mean"], r["mean"]),
            "median": _delta(s["median"], r["median"]),
        }
    return {"overall": overall, "per_substrate_ct": per_ct}


def compute_gate(
    per_substrate_ct: dict[str, dict],
    primary_substrate: list[str],
    substrate_superclusters: list[str],
    coherence_threshold: float,
) -> dict:
    """Advisory gate over the per-substrate concordance (descriptive only).

    A PRIMARY substrate supercluster contributes a REVIEW reason when it has no
    assigned nuclei, no nuclei with an expected native subclass, or a recall or
    purity below ``coherence_threshold``. The SAME condition on a rare or
    non-primary substrate supercluster is recorded as a limitation instead, so a
    rare-type sparsity (for example Splatter) never forces a REVIEW. The
    recommendation is REVIEW when any primary reason exists, else PASS.
    """
    notes: list[str] = []
    limitations: list[str] = []
    for supercluster in substrate_superclusters:
        stats = per_substrate_ct[supercluster]
        recall = stats["recall"]
        purity = stats["purity"]
        n_assigned = stats["n_assigned"]
        n_expected_native = stats["n_expected_native"]

        reasons: list[str] = []
        if n_assigned == 0:
            reasons.append(f"{supercluster}: zero nuclei assigned to this supercluster")
        if n_expected_native == 0:
            reasons.append(
                f"{supercluster}: zero nuclei with an expected native subclass"
            )
        if recall is not None and recall < coherence_threshold:
            reasons.append(
                f"{supercluster}: recall {recall:.3f} < {coherence_threshold}"
            )
        if purity is not None and purity < coherence_threshold:
            reasons.append(
                f"{supercluster}: purity {purity:.3f} < {coherence_threshold}"
            )
        if not reasons:
            continue
        if supercluster in primary_substrate:
            notes.extend(reasons)
        else:
            limitations.extend(reasons)

    recommended = "REVIEW" if notes else "PASS"
    return {"recommended": recommended, "notes": notes, "limitations": limitations}


# ---------------------------------------------------------------------------
# IO (real-data readers; not exercised by the unit tests).
# ---------------------------------------------------------------------------
def _decode_str_array(values) -> list[str]:
    """Decode an h5py string-array (bytes or str objects) to Python ``str``."""
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def read_rosmap_reference(
    h5ad_path: Path, sample: int = 0, rng_seed: int = 0
) -> pd.DataFrame:
    """Read the ROSMAP confidence reference from the deployed h5ad obs.

    Reads only the two obs columns needed for the confidence comparison:
    ``supercluster_bootstrapping_probability`` (a float dataset) and
    ``supercluster_name`` (an anndata categorical group of categories + codes,
    code -1 marking a missing value). With ``sample > 0`` a random subset of
    that many nuclei is drawn (fixed seed) for speed; ``sample == 0`` uses all.
    """
    h5ad_path = Path(h5ad_path)
    with h5py.File(h5ad_path, "r") as fin:
        obs = fin["obs"]
        prob = np.asarray(obs[_CONFIDENCE_COL][:], dtype=float)
        sc = obs[_SUPERCLUSTER_COL]
        if isinstance(sc, h5py.Group):
            categories = _decode_str_array(sc["categories"][:])
            codes = sc["codes"][:]
            name = pd.Categorical.from_codes(codes, categories=categories)
            name = pd.Series(name).astype(object)
        else:
            name = pd.Series(_decode_str_array(sc[:]), dtype=object)

    df = pd.DataFrame(
        {_CONFIDENCE_COL: prob, _SUPERCLUSTER_COL: name.to_numpy()}
    )
    if sample and sample > 0 and sample < len(df):
        df = df.sample(n=sample, random_state=rng_seed).reset_index(drop=True)
    return df


def load_region_table(annotation_root: Path, region: str) -> pd.DataFrame:
    """Load a region's Task 2.1 per-nucleus annotation parquet."""
    parquet = Path(annotation_root) / region / "per_nucleus_annotation.parquet"
    if not parquet.is_file():
        raise FileNotFoundError(
            f"missing per_nucleus_annotation.parquet for region {region}: "
            f"{parquet} (has Task 2.1 finished for this region?)"
        )
    return pd.read_parquet(parquet)


def build_confidence_block(
    table: pd.DataFrame, rosmap_stats: dict
) -> dict:
    """Assemble the confidence block (SEA-AD, ROSMAP reference, deltas)."""
    seaad = {
        "overall": compute_confidence_stats(table[_CONFIDENCE_COL]),
        "per_substrate_ct": compute_confidence_by_ct(
            table, SUBSTRATE_SUPERCLUSTERS
        ),
    }
    deltas = confidence_deltas(seaad, rosmap_stats, SUBSTRATE_SUPERCLUSTERS)
    return {"seaad": seaad, "rosmap": rosmap_stats, "deltas": deltas}


def build_region_report(
    table: pd.DataFrame,
    region: str,
    rosmap_stats: dict,
    thresholds: list[int],
    coherence_threshold: float,
) -> dict:
    """Compute the full per-region QC record (all three checks + the gate)."""
    confidence = build_confidence_block(table, rosmap_stats)

    per_substrate_ct = compute_recall_purity(
        table, EXPECTED_SUBSTRATE, SUBSTRATE_SUPERCLUSTERS
    )
    contingency = compute_contingency(table)
    native_top3 = native_top3_from_contingency(contingency)
    native_counts = {
        str(r): {str(c): int(v) for c, v in row.items()}
        for r, row in contingency.iterrows()
    }
    concordance = {
        "per_substrate_ct": per_substrate_ct,
        "native_subclass_top3": native_top3,
        "native_by_supercluster_counts": native_counts,
    }

    yield_block = compute_yield(table, SUBSTRATE_SUPERCLUSTERS, thresholds)

    gate = compute_gate(
        per_substrate_ct,
        PRIMARY_SUBSTRATE,
        SUBSTRATE_SUPERCLUSTERS,
        coherence_threshold,
    )

    return {
        "n_nuclei": int(len(table)),
        "n_donors": int(table[_DONOR_COL].nunique()),
        "confidence": confidence,
        "concordance": concordance,
        "yield": yield_block,
        "gate": {"recommended": gate["recommended"], "notes": gate["notes"]},
        "limitations": gate["limitations"],
    }


# ---------------------------------------------------------------------------
# Figure (best-effort; wrapped so a plotting error never loses the JSON).
# ---------------------------------------------------------------------------
def make_region_figure(
    table: pd.DataFrame,
    region: str,
    rosmap_df: pd.DataFrame,
    figure_prefix: Path,
) -> Path:
    """Three-panel QC figure for a region: confidence, heatmap, yield.

    matplotlib is imported here (not at module load) so that a plotting-stack
    error is caught by the caller's try/except AFTER the JSON is already on disk.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    ax_conf, ax_heat, ax_yield = axes

    # (A) Confidence: SEA-AD vs ROSMAP overlaid density histograms.
    seaad_conf = pd.to_numeric(table[_CONFIDENCE_COL], errors="coerce").dropna()
    rosmap_conf = pd.to_numeric(
        rosmap_df[_CONFIDENCE_COL], errors="coerce"
    ).dropna()
    bins = np.linspace(0.0, 1.0, 41)
    ax_conf.hist(
        rosmap_conf, bins=bins, density=True, alpha=0.5,
        label=f"ROSMAP ref (n={len(rosmap_conf)})", color="#4C72B0",
    )
    ax_conf.hist(
        seaad_conf, bins=bins, density=True, alpha=0.5,
        label=f"SEA-AD {region} (n={len(seaad_conf)})", color="#DD8452",
    )
    ax_conf.set_xlabel("supercluster bootstrapping probability")
    ax_conf.set_ylabel("density")
    ax_conf.set_title(f"(A) Confidence: SEA-AD {region} vs ROSMAP")
    ax_conf.legend(fontsize=8)

    # (B) Row-normalized native_subclass x substrate-supercluster heatmap.
    contingency = compute_contingency(table)
    present_natives = [n for n in NATIVE_SUBCLASSES if n in contingency.index]
    extra = [str(n) for n in contingency.index if str(n) not in NATIVE_SUBCLASSES]
    rows = present_natives + sorted(extra)
    cols = [c for c in SUBSTRATE_SUPERCLUSTERS if c in contingency.columns]
    if rows and cols:
        row_totals = contingency.reindex(index=rows).sum(axis=1).replace(0, np.nan)
        mat = (
            contingency.reindex(index=rows, columns=cols)
            .fillna(0.0)
            .div(row_totals, axis=0)
            .fillna(0.0)
            .to_numpy()
        )
        im = ax_heat.imshow(mat, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
        ax_heat.set_xticks(range(len(cols)))
        ax_heat.set_xticklabels(cols, rotation=90, fontsize=7)
        ax_heat.set_yticks(range(len(rows)))
        ax_heat.set_yticklabels(rows, fontsize=7)
        fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04, label="row fraction")
    else:
        ax_heat.text(0.5, 0.5, "no contingency", ha="center", va="center")
    ax_heat.set_title("(B) native subclass -> substrate supercluster")

    # (C) Per-substrate-CT per-donor yield (boxplot, symlog y to admit zeros).
    yield_block = compute_yield(table, SUBSTRATE_SUPERCLUSTERS, [5])
    vectors = [
        list(yield_block[ct]["per_donor_counts"].values())
        for ct in SUBSTRATE_SUPERCLUSTERS
    ]
    vectors = [v if v else [0] for v in vectors]
    ax_yield.boxplot(vectors, showfliers=True)
    ax_yield.set_yscale("symlog", linthresh=1)
    ax_yield.set_xticks(range(1, len(SUBSTRATE_SUPERCLUSTERS) + 1))
    ax_yield.set_xticklabels(SUBSTRATE_SUPERCLUSTERS, rotation=90, fontsize=7)
    ax_yield.set_ylabel("nuclei per donor (symlog)")
    ax_yield.set_title("(C) Per-donor yield by substrate supercluster")

    fig.suptitle(f"SEA-AD {region} re-annotation QC", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    figure_prefix = Path(figure_prefix)
    figure_prefix.parent.mkdir(parents=True, exist_ok=True)
    png = figure_prefix.with_name(f"{figure_prefix.name}_{region}.png")
    pdf = figure_prefix.with_name(f"{figure_prefix.name}_{region}.pdf")
    fig.savefig(png, dpi=150)
    fig.savefig(pdf)
    plt.close(fig)
    return png


def _json_default(obj):
    """Coerce any residual numpy scalar to a JSON-native type."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return str(obj)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", nargs="+", default=["DFC"])
    parser.add_argument(
        "--annotation-root",
        type=Path,
        default=_ROOT / "outputs/replication/seaad/annotation",
    )
    parser.add_argument(
        "--rosmap-labels-h5ad", type=Path, default=DEFAULT_ROSMAP_LABELS_H5AD
    )
    parser.add_argument(
        "--rosmap-sample",
        type=int,
        default=0,
        help="0 = use all ROSMAP nuclei for the reference; >0 = random subset.",
    )
    parser.add_argument(
        "--min-cells-thresholds", type=int, nargs="+", default=[5, 10, 20, 50]
    )
    parser.add_argument(
        "--coherence-threshold",
        type=float,
        default=0.70,
        help="Advisory: a PRIMARY substrate CT with recall OR purity below this "
        "is flagged for REVIEW.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_ROOT / "outputs/replication/seaad/annotation/qc_report.json",
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=_ROOT / "outputs/replication/seaad/annotation/qc_report",
        help="Prefix; writes <prefix>_<REGION>.png and .pdf per region.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    if not Path(args.rosmap_labels_h5ad).is_file():
        raise FileNotFoundError(
            f"ROSMAP reference h5ad not found: {args.rosmap_labels_h5ad}"
        )

    # Read the ROSMAP reference once and reuse its stats across all regions.
    rosmap_df = read_rosmap_reference(
        args.rosmap_labels_h5ad, sample=args.rosmap_sample
    )
    rosmap_stats = {
        "overall": compute_confidence_stats(rosmap_df[_CONFIDENCE_COL]),
        "per_substrate_ct": compute_confidence_by_ct(
            rosmap_df, SUBSTRATE_SUPERCLUSTERS
        ),
    }

    regions_out: dict[str, dict] = {}
    for region in args.regions:
        table = load_region_table(args.annotation_root, region)
        regions_out[region] = build_region_report(
            table,
            region,
            rosmap_stats,
            args.min_cells_thresholds,
            args.coherence_threshold,
        )

    report = {
        "task": "Task2.2_qc_reannotation",
        "phase": "SEA-AD moderation replication, Phase 2",
        "date": datetime.date.today().isoformat(),
        "regions": regions_out,
        "rosmap_reference": {
            "scope": ROSMAP_REFERENCE_SCOPE,
            "path": str(args.rosmap_labels_h5ad),
            "n": int(len(rosmap_df)),
            "sample": int(args.rosmap_sample),
        },
        "params": {
            "regions": list(args.regions),
            "annotation_root": str(args.annotation_root),
            "min_cells_thresholds": list(args.min_cells_thresholds),
            "coherence_threshold": float(args.coherence_threshold),
            "primary_substrate": PRIMARY_SUBSTRATE,
            "substrate_superclusters": SUBSTRATE_SUPERCLUSTERS,
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, default=_json_default) + "\n"
    )

    # Figures are best-effort: a plotting error must not lose the JSON above.
    for region in args.regions:
        try:
            table = load_region_table(args.annotation_root, region)
            png = make_region_figure(table, region, rosmap_df, args.figure)
            print(f"[figure] {region}: {png}")
        except Exception as exc:  # noqa: BLE001 - figure is advisory only
            print(f"[figure] WARNING: {region} figure failed ({exc}); JSON kept")

    # Prominent per-region PASS/REVIEW summary.
    print("=" * 72)
    print("Task 2.2 re-annotation QC")
    print(f"  report: {output_path}")
    print(
        f"  ROSMAP reference: n={len(rosmap_df)} "
        f"(sample={args.rosmap_sample}); {ROSMAP_REFERENCE_SCOPE}"
    )
    for region, rep in regions_out.items():
        gate = rep["gate"]
        print("-" * 72)
        print(
            f"  [{region}]  RECOMMENDED: {gate['recommended']}   "
            f"n_nuclei={rep['n_nuclei']}  n_donors={rep['n_donors']}"
        )
        if gate["notes"]:
            print("    REVIEW reasons (primary substrate):")
            for note in gate["notes"]:
                print(f"      - {note}")
        if rep["limitations"]:
            print("    limitations (rare / non-primary, not a REVIEW trigger):")
            for lim in rep["limitations"]:
                print(f"      - {lim}")
        print("    recall / purity per substrate supercluster:")
        for ct in SUBSTRATE_SUPERCLUSTERS:
            s = rep["concordance"]["per_substrate_ct"][ct]
            rec = "None" if s["recall"] is None else f"{s['recall']:.3f}"
            pur = "None" if s["purity"] is None else f"{s['purity']:.3f}"
            print(
                f"      {ct:<38s} recall={rec:>6s} purity={pur:>6s} "
                f"n_assigned={s['n_assigned']}"
            )
    print("=" * 72)
    print("Gate is ADVISORY; the operator decides. Exiting 0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
