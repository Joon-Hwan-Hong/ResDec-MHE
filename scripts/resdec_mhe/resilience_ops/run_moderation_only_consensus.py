"""Moderation-only cross-method consensus + calibrated null for the
resilience-substrate manuscript claim.

The original cross-method consensus audit
(``cross_method_consensus_audit.py``) pools MODERATION methods (cohort-
inference statistics that test whether a gene's pathology->cognition relation
is moderated across the resilient/vulnerable contrast) together with
predictive-ATTRIBUTION methods (Captum IG / GradientSHAP / SmoothGrad /
gene-attention gates) and two uninformative cohort-inference methods
(``causal_forest`` flags ~100 % of cells and anti-localizes;
``bayesian_hierarchical`` has zero significant cells). The attribution methods
are correlated-by-construction (one pair is rho=1.00 identical). This script
recomputes the consensus over EXACTLY the four moderation methods that carry
genuine per-gene resolution -- ``gcm_independence``, ``formal_mediation``,
``interaction_term_de``, ``quantile_regression`` -- producing the clean
moderation-only consensus the manuscript reports.

FIDELITY: this script does NOT reimplement RRA / CCT / Storey-q / the scoped-
shuffle null. It IMPORTS the validated implementations from
``src.analysis.cohort_inference`` and the per-method shuffle + empirical-p
helpers from ``cross_method_perm_null``, and reuses the audit's exact
p-column / effect-sign resolution and outer-merge + NaN-fill alignment. The
only logic NOT reused from ``load_method_p_z_matrix`` is its manifest-query
record discovery: the canonical resilience_operationalization manifest's
absolute paths point at the merged-and-removed ``cogn-resilience-rework``
worktree (non-existent on disk), so the four ``per_ct_gene.csv`` inputs are
addressed directly under the live ``outputs/canonical/.../cohort_inference``
tree instead. The downstream column extraction + alignment reuses the audit's
helpers, so the resulting (CT, gene) p-matrix matches what the audit's loader
would build for these four methods.

Outputs (under ``moderation_only_consensus/``):

  - ``summary.json`` -- method set, exclusions + one-line reasons, RRA + CCT
    per-CT localization, the focal cortical CTs' ranks, the calibrated N=50
    RRA empirical-p, the mmd_permutation per-CT corroboration, and the
    per-method significance breakdown for the focal CTs / top consensus genes.
  - ``per_gene_consensus.csv`` -- one row per (CT, gene): the four method
    p-values, RRA + CCT consensus p + Storey q, per-(CT, gene) count of the
    four methods significant.
  - ``per_ct_localization.csv`` -- one row per cell type: count of consensus-
    significant genes (RRA + CCT) and the per-CT minimum consensus p.

This path is gitignored (outputs/), which is expected.
"""
from __future__ import annotations

import argparse

import json
import sys
from datetime import datetime, timezone
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.cohort_inference.consensus_aggregators import (  # noqa: E402
    cct_batch,
    rra,
)
from src.analysis.cohort_inference.fdr import storey_q_value  # noqa: E402

# Reuse the audit's validated p-column / effect-sign resolution so the loaded
# matrix matches what the audit's loader would build for these four methods.
from scripts.resdec_mhe.resilience_ops.cross_method_consensus_audit import (  # noqa: E402
    _resolve_effect_sign,
    _resolve_p_column,
)

# Reuse the scoped per-method shuffle + Phipson-Smyth add-one empirical p so
# the calibrated null is the SAME procedure the canonical perm-null uses.
from scripts.resdec_mhe.resilience_ops.cross_method_perm_null import (  # noqa: E402
    empirical_p_value,
    scoped_shuffle_p_matrix,
)

# The four MODERATION methods with genuine per-gene resolution. Order is the
# consensus column order (RRA / CCT are permutation-invariant, but a fixed
# order keeps the per-gene CSV columns stable).
MODERATION_METHODS: tuple[str, ...] = (
    "gcm_independence",
    "formal_mediation",
    "interaction_term_de",
    "quantile_regression",
)

# Methods deliberately EXCLUDED from the moderation-only consensus, each with a
# durable one-line reason recorded in summary.json.
EXCLUDED_METHODS: dict[str, str] = {
    "causal_forest": (
        "uninformative: per-CT ATE flags ~all cells (q<1e-5 everywhere) and "
        "anti-localizes; also a per-CT-broadcast method (one value per CT) "
        "that inflates apparent per-gene agreement"
    ),
    "bayesian_hierarchical": (
        "uninformative: zero significant cells at the consensus thresholds"
    ),
    "captum_ig": (
        "predictive-attribution, not moderation; attribution methods are "
        "correlated-by-construction with each other"
    ),
    "gradient_shap": (
        "predictive-attribution, not moderation; correlated-by-construction"
    ),
    "smoothgrad": (
        "predictive-attribution, not moderation; correlated-by-construction"
    ),
    "gene_attention_gate_ct": (
        "predictive-attribution, not moderation; rho=1.00 identical to "
        "gene_attention_gate_hgt"
    ),
    "gene_attention_gate_hgt": (
        "predictive-attribution, not moderation; rho=1.00 identical to "
        "gene_attention_gate_ct"
    ),
    "mmd_permutation": (
        "per-CT distributional contrast (one value per CT, no gene "
        "resolution); reported SEPARATELY as independent per-CT corroboration"
    ),
}

# Focal cortical cell types the manuscript localization is reported against.
FOCAL_CELL_TYPES: tuple[str, ...] = (
    "Deep-layer intratelencephalic",
    "Deep-layer corticothalamic and 6b",
    "Upper-layer intratelencephalic",
)

# Storey-q significance threshold; matches the audit's moderate threshold
# (``_THRESHOLD_MODERATE_Q`` in cross_method_consensus_audit.py).
_MODERATE_Q = 0.10

_COHORT_DIR = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "cohort_inference"
)
_DEFAULT_OUT_DIR = (
    _ROOT / "outputs/canonical/cogn_residual/resilience_operationalization"
    / "moderation_only_consensus"
)

# N=50 matches the canonical perm-null budget; the add-one floor is 1/51.
_N_PERM = 50
_PERM_SEED = 0


# ---------------------------------------------------------------------------
# Loader (reuses the audit's column / sign resolution + merge + NaN fill)
# ---------------------------------------------------------------------------


def load_moderation_p_matrix(
    *,
    methods: tuple[str, ...] = MODERATION_METHODS,
    cohort_dir: Path = _COHORT_DIR,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    """Build the aligned per-(CT, gene) p / sign matrix over ``methods``.

    Replicates ``load_method_p_z_matrix``'s data handling EXACTLY -- per method
    it reads ``{method}/per_ct_gene.csv``, resolves the p-column via
    :func:`_resolve_p_column` and the effect sign via
    :func:`_resolve_effect_sign`, then outer-merges every method on
    ``(cell_type, gene)`` and fills missing-method cells with ``p=0.5`` /
    ``sign=+1`` (the audit's uninformative defaults, so a cell a method could
    not fit counts as non-significant for that method). The ONLY difference from
    the audit loader is record discovery: it addresses the live on-disk
    ``cohort_dir/{method}/per_ct_gene.csv`` paths directly rather than querying
    the manifest, whose absolute paths point at a removed worktree.

    Returns ``(key_df, p_matrix, sign_matrix, method_names)`` matching the audit
    loader's contract (``key_df`` carries ``cell_type``, ``gene``,
    ``n_methods_used``).
    """
    dfs: list[pd.DataFrame] = []
    method_names: list[str] = []
    for method in methods:
        path = cohort_dir / method / "per_ct_gene.csv"
        if not path.is_file():
            raise FileNotFoundError(
                f"missing moderation input for {method}: {path}"
            )
        df = pd.read_csv(path)
        if "cell_type" not in df.columns or "gene" not in df.columns:
            raise ValueError(
                f"{path} missing required columns: cell_type, gene, p; "
                f"got {list(df.columns)}"
            )
        p_col = _resolve_p_column(df, str(path))
        sign_col = f"{method}_sign"
        df[sign_col] = _resolve_effect_sign(df)
        df = df[["cell_type", "gene", p_col, sign_col]].rename(
            columns={p_col: method}
        )
        dfs.append(df)
        method_names.append(method)

    merged = reduce(
        lambda a, b: a.merge(b, on=["cell_type", "gene"], how="outer"), dfs,
    )
    p_matrix = merged[method_names].to_numpy(dtype=np.float64)
    sign_cols = [f"{m}_sign" for m in method_names]
    sign_matrix = merged[sign_cols].fillna(1.0).to_numpy(dtype=np.float64)
    # Coverage BEFORE the NaN -> 0.5 fill (mirrors the audit loader).
    n_methods_used = (~np.isnan(p_matrix)).sum(axis=1).astype(np.int32)
    p_matrix = np.where(np.isnan(p_matrix), 0.5, p_matrix)

    key_df = merged[["cell_type", "gene"]].reset_index(drop=True)
    key_df["n_methods_used"] = n_methods_used
    return key_df, p_matrix, sign_matrix, method_names


# ---------------------------------------------------------------------------
# Consensus (imports rra + cct_batch; called exactly as the audit dispatch)
# ---------------------------------------------------------------------------


def build_per_gene_consensus(
    key_df: pd.DataFrame,
    p_matrix: np.ndarray,
    method_names: list[str],
) -> pd.DataFrame:
    """Per-(CT, gene) consensus frame with RRA (primary) + CCT (transparency).

    ``rra`` and ``cct_batch`` are called on the ``(n_cells, n_methods)``
    p-matrix exactly as ``aggregate_consensus_batch`` calls them (no weighting,
    default rank-normalization denominator = n_cells). Storey q is appended for
    each via :func:`storey_q_value`. ``n_methods_sig`` is the per-(CT, gene)
    count of the four methods whose OWN p < ``_MODERATE_Q`` (an uncorrected-p
    co-significance count for the per-method breakdown).
    """
    rra_p = rra(p_matrix)
    cct_p = cct_batch(p_matrix)
    out = pd.DataFrame({
        "cell_type": key_df["cell_type"].to_numpy(),
        "gene": key_df["gene"].to_numpy(),
        "n_methods_used": key_df["n_methods_used"].to_numpy(),
    })
    for j, method in enumerate(method_names):
        out[f"p_{method}"] = p_matrix[:, j]
    # Per-(CT, gene) count of methods significant at their own uncorrected p.
    out["n_methods_sig"] = (p_matrix < _MODERATE_Q).sum(axis=1).astype(np.int32)
    out["rra_p"] = rra_p
    out["rra_q_storey"] = storey_q_value(rra_p)
    out["cct_p"] = cct_p
    out["cct_q_storey"] = storey_q_value(cct_p)
    return out


def build_per_ct_localization(consensus: pd.DataFrame) -> pd.DataFrame:
    """Per-cell-type localization: significant-gene counts + min consensus p.

    For each cell type, count genes with ``rra_q_storey < _MODERATE_Q`` (and
    the CCT analogue), and record the per-CT minimum RRA / CCT consensus p.
    Sorted by RRA significant-gene count descending (the primary ranking).
    """
    rows = []
    for ct, sub in consensus.groupby("cell_type"):
        rows.append({
            "cell_type": ct,
            "n_genes": int(len(sub)),
            "n_sig_rra_q": int((sub["rra_q_storey"] < _MODERATE_Q).sum()),
            "n_sig_cct_q": int((sub["cct_q_storey"] < _MODERATE_Q).sum()),
            "min_rra_p": float(sub["rra_p"].min()),
            "min_cct_p": float(sub["cct_p"].min()),
            "min_rra_q_storey": float(sub["rra_q_storey"].min()),
            "min_cct_q_storey": float(sub["cct_q_storey"].min()),
        })
    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["n_sig_rra_q", "min_rra_p"], ascending=[False, True]
    ).reset_index(drop=True)
    df["rra_rank"] = np.arange(1, len(df) + 1)
    return df


# ---------------------------------------------------------------------------
# Calibrated N=50 scoped per-method-shuffle null (RRA)
# ---------------------------------------------------------------------------


def run_scoped_rra_null(
    p_matrix: np.ndarray,
    sign_matrix: np.ndarray,
    *,
    n_perm: int = _N_PERM,
    seed: int = _PERM_SEED,
) -> dict:
    """Scoped per-method-shuffle null for the RRA consensus min-p.

    Uses the SAME procedure as ``cross_method_perm_null`` but restricted to the
    four-method moderation matrix and the RRA statistic: per iteration, shuffle
    each method's column independently via :func:`scoped_shuffle_p_matrix`,
    recompute :func:`rra`, and take its minimum p. The empirical p is the
    Phipson-Smyth add-one :func:`empirical_p_value` comparing the real RRA min-p
    to the N null min-ps (floor 1/(N+1)).

    The per-iteration seeding (``seed * 100 + iter_idx``) matches
    ``cross_method_perm_null._one_shuffle_iter``. RRA consumes only the
    p-matrix, so (unlike the canonical 6-aggregator path, which builds a z-
    matrix for EBM) no signed-z transform is needed here.
    """
    real_rra_min = float(rra(p_matrix).min())
    null_mins = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        rng = np.random.default_rng(seed * 100 + k)
        p_shuf, _sign_shuf = scoped_shuffle_p_matrix(
            p_matrix=p_matrix, sign_matrix=sign_matrix, rng=rng,
        )
        null_mins[k] = float(rra(p_shuf).min())
    emp_p = empirical_p_value(real_p_min=real_rra_min, null_p_mins=null_mins)
    return {
        "n_perm": int(n_perm),
        "seed": int(seed),
        "variant": "scoped_per_method_shuffle",
        "statistic": "rra_min_p",
        "real_rra_min_p": real_rra_min,
        "null_rra_min_p_mean": float(null_mins.mean()),
        "null_rra_min_p_std": float(null_mins.std(ddof=1))
        if null_mins.size >= 2 else 0.0,
        "null_rra_min_p_min": float(null_mins.min()),
        "null_rra_min_p_max": float(null_mins.max()),
        "null_rra_min_p_median": float(np.median(null_mins)),
        "rra_empirical_p": float(emp_p),
        "empirical_p_floor": 1.0 / (n_perm + 1.0),
        "note": (
            "Phipson & Smyth 2010 add-one empirical p "
            "(1 + #(null<=real)) / (N+1); scoped per-method column shuffle of "
            "the four-method moderation p-matrix (matches "
            "cross_method_perm_null SCOPED variant)."
        ),
    }


# ---------------------------------------------------------------------------
# mmd_permutation per-CT corroboration (separate resolution)
# ---------------------------------------------------------------------------


def load_mmd_per_ct(*, cohort_dir: Path = _COHORT_DIR, top_n: int = 10) -> dict:
    """Top-N mmd_permutation cell types as INDEPENDENT per-CT corroboration.

    Reads ``mmd_permutation/per_ct.csv`` (one row per cell type) and ranks by
    its Storey q ascending. NOT merged into the per-gene matrix -- it is a
    different resolution (per-CT distributional contrast, not per-gene). Where
    each focal cortical CT lands is recorded for cross-reference.
    """
    path = cohort_dir / "mmd_permutation" / "per_ct.csv"
    if not path.is_file():
        return {"available": False, "path": str(path)}
    df = pd.read_csv(path)
    q_col = "q_storey" if "q_storey" in df.columns else "p"
    df = df.sort_values(q_col, ascending=True).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    top = [
        {
            "rank": int(r["rank"]),
            "cell_type": r["cell_type"],
            "mmd_squared": float(r["mmd_squared"])
            if "mmd_squared" in df.columns and pd.notna(r.get("mmd_squared"))
            else None,
            "p": float(r["p"]) if "p" in df.columns and pd.notna(r.get("p"))
            else None,
            "q_storey": float(r["q_storey"])
            if "q_storey" in df.columns and pd.notna(r.get("q_storey"))
            else None,
        }
        for _, r in df.head(min(top_n, len(df))).iterrows()
    ]
    focal_ranks = {
        ct: (int(df.loc[df["cell_type"] == ct, "rank"].iloc[0])
             if (df["cell_type"] == ct).any() else None)
        for ct in FOCAL_CELL_TYPES
    }
    return {
        "available": True,
        "path": str(path),
        "n_cell_types": int(len(df)),
        "rank_by": q_col,
        "top_n": top,
        "focal_cell_type_ranks": focal_ranks,
    }


# ---------------------------------------------------------------------------
# Per-method breakdown (focal CTs + top consensus genes)
# ---------------------------------------------------------------------------


def build_per_method_breakdown(
    consensus: pd.DataFrame,
    method_names: list[str],
    *,
    top_n_genes: int = 20,
) -> dict:
    """Per-method significance breakdown for focal CTs + top consensus genes.

    Reports (a) for each focal cortical CT, how many of the four methods are
    significant (own p < ``_MODERATE_Q``) per gene -- summarized as the
    distribution of ``n_methods_sig`` and the per-method per-CT significant-gene
    count; and (b) the top consensus (CT, gene) pairs by RRA p, each annotated
    with which of the four methods are individually significant. This confirms
    or refutes -- it does NOT force -- the expected pattern (gcm load-bearing,
    mediation corroborating, interaction divergent, quantile small-n).
    """
    # Per-method per-CT significant-gene counts (own uncorrected p).
    per_method_per_ct: dict[str, dict[str, int]] = {}
    for method in method_names:
        sig = consensus[f"p_{method}"] < _MODERATE_Q
        counts = (
            consensus.assign(_sig=sig)
            .groupby("cell_type")["_sig"].sum()
        )
        per_method_per_ct[method] = {
            ct: int(counts.get(ct, 0)) for ct in FOCAL_CELL_TYPES
        }

    focal_summary: dict[str, dict] = {}
    for ct in FOCAL_CELL_TYPES:
        sub = consensus[consensus["cell_type"] == ct]
        n_methods_sig_hist = (
            sub["n_methods_sig"].value_counts().sort_index().to_dict()
        )
        focal_summary[ct] = {
            "n_genes": int(len(sub)),
            "n_methods_sig_histogram": {
                int(k): int(v) for k, v in n_methods_sig_hist.items()
            },
            "n_sig_rra_q_lt_0.10": int(
                (sub["rra_q_storey"] < _MODERATE_Q).sum()
            ),
            "per_method_sig_gene_count": {
                m: per_method_per_ct[m][ct] for m in method_names
            },
        }

    # Top consensus (CT, gene) pairs by RRA p, with per-method sig flags.
    top = consensus.sort_values("rra_p", ascending=True).head(top_n_genes)
    top_pairs = []
    for _, r in top.iterrows():
        which_sig = [
            m for m in method_names if float(r[f"p_{m}"]) < _MODERATE_Q
        ]
        top_pairs.append({
            "cell_type": r["cell_type"],
            "gene": r["gene"],
            "rra_p": float(r["rra_p"]),
            "rra_q_storey": float(r["rra_q_storey"]),
            "cct_p": float(r["cct_p"]),
            "n_methods_sig": int(r["n_methods_sig"]),
            "methods_sig": which_sig,
            "per_method_p": {
                m: float(r[f"p_{m}"]) for m in method_names
            },
        })

    return {
        "focal_cell_types": focal_summary,
        "top_consensus_pairs_by_rra_p": top_pairs,
        "expected_pattern_note": (
            "Expected (confirm-or-refute, not forced): gcm_independence "
            "load-bearing, formal_mediation corroborating, interaction_term_de "
            "divergent (localizes to different CTs), quantile_regression "
            "small-n. See per-method per-CT counts above."
        ),
    }


# ---------------------------------------------------------------------------
# Provenance + orchestration
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    """Repo-root ``git rev-parse HEAD``, or ``"unknown"`` when git is unavailable.

    Delegates to the shared helper instead of shelling out here, so this script
    inherits the per-run memo: the sha is pinned to the LAUNCH commit rather than
    re-sampled when each artifact is written. A commit landing mid-run otherwise
    restamps work it did not produce (D327/D343). Imported inside the function because
    these scripts extend ``sys.path`` at module level, so a top-level import would
    depend on that having run first. Kept as a module-level NAME because tests
    monkeypatch it.
    """
    from src.utils.provenance import git_sha

    return git_sha(_ROOT)


def _focal_localization(
    per_ct: pd.DataFrame, method_names: list[str],
) -> dict:
    """Where the focal cortical CTs land in the consensus per-CT ranking."""
    out: dict[str, dict] = {}
    for ct in FOCAL_CELL_TYPES:
        row = per_ct[per_ct["cell_type"] == ct]
        if row.empty:
            out[ct] = {"present": False}
            continue
        r = row.iloc[0]
        out[ct] = {
            "present": True,
            "rra_rank": int(r["rra_rank"]),
            "n_sig_rra_q": int(r["n_sig_rra_q"]),
            "n_sig_cct_q": int(r["n_sig_cct_q"]),
            "min_rra_p": float(r["min_rra_p"]),
            "min_cct_p": float(r["min_cct_p"]),
        }
    return out


def main() -> int:
    """Build the moderation-only consensus + null and write the outputs."""
    # Parse before doing anything. Without this the whole analysis ran on `--help` and
    # rewrote its canonical artifacts, because argv was never read.
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    out_dir = _DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    key_df, p_matrix, sign_matrix, method_names = load_moderation_p_matrix()
    n_cells, n_methods = p_matrix.shape
    n_ct = int(key_df["cell_type"].nunique())
    n_gene = int(key_df["gene"].nunique())
    print(
        f"loaded n_cells={n_cells} ({n_ct} CT x {n_gene} gene); "
        f"methods={method_names}",
        flush=True,
    )

    consensus = build_per_gene_consensus(key_df, p_matrix, method_names)
    per_ct = build_per_ct_localization(consensus)

    null_result = run_scoped_rra_null(p_matrix, sign_matrix)
    print(
        f"RRA null: real_min_p={null_result['real_rra_min_p']:.6g} "
        f"null_mean={null_result['null_rra_min_p_mean']:.6g} "
        f"emp_p={null_result['rra_empirical_p']:.6g}",
        flush=True,
    )

    mmd = load_mmd_per_ct()
    breakdown = build_per_method_breakdown(consensus, method_names)

    # Persist the per-gene + per-CT tables.
    per_gene_path = out_dir / "per_gene_consensus.csv"
    per_ct_path = out_dir / "per_ct_localization.csv"
    consensus.to_csv(per_gene_path, index=False)
    per_ct.to_csv(per_ct_path, index=False)

    # Top consensus cell types (RRA primary).
    rra_ranking = [
        {
            "rank": int(r["rra_rank"]),
            "cell_type": r["cell_type"],
            "n_sig_rra_q": int(r["n_sig_rra_q"]),
            "n_sig_cct_q": int(r["n_sig_cct_q"]),
            "min_rra_p": float(r["min_rra_p"]),
            "min_cct_p": float(r["min_cct_p"]),
        }
        for _, r in per_ct.iterrows()
    ]

    summary = {
        "analysis": "moderation_only_consensus",
        "git_sha": _git_sha(),
        "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "n_cells": int(n_cells),
        "n_cell_types": n_ct,
        "n_genes": n_gene,
        "moderation_methods": list(method_names),
        "excluded_methods": EXCLUDED_METHODS,
        "consensus_q_threshold": _MODERATE_Q,
        "input_dir": str(_COHORT_DIR),
        "loader_note": (
            "Inputs addressed directly under the live cohort_inference tree; "
            "the resilience_operationalization manifest's absolute paths point "
            "at the removed cogn-resilience-rework worktree. Column/sign "
            "resolution + outer-merge + NaN->0.5/+1 fill reuse the audit's "
            "_resolve_p_column / _resolve_effect_sign helpers. A cell a method "
            "could not fit is filled p=0.5, so it counts as non-significant for "
            "that method; this floors low-coverage cell types, so the per-CT "
            "localization ranks among adequately-covered cell types (the "
            "Splatter control, with comparable coverage and zero consensus "
            "genes, shows the ranking reflects signal, not coverage)."
        ),
        # Localization (RRA primary, CCT transparency).
        "per_ct_localization_rra_ranked": rra_ranking,
        "focal_cortical_localization": _focal_localization(
            per_ct, method_names
        ),
        # Calibrated null.
        "scoped_rra_null": null_result,
        # Independent per-CT corroboration (separate resolution).
        "mmd_permutation_per_ct": mmd,
        # Per-method breakdown.
        "per_method_breakdown": breakdown,
        "outputs": {
            "per_gene_consensus_csv": str(per_gene_path),
            "per_ct_localization_csv": str(per_ct_path),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    print(f"wrote {out_dir / 'summary.json'}", flush=True)
    print(f"wrote {per_gene_path}", flush=True)
    print(f"wrote {per_ct_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
