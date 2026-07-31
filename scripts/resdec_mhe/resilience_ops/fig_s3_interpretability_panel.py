"""Supplementary Figure S3: eleven-method predictive-interpretation panel.

This is the predictive-importance pillar of the cognitive-resilience
manuscript. It shows that the predictive model's reliance on the Splatter
population is multi-method convergent, not a one-method artifact, by stacking
eleven independent per-cell-type importance rankings into a single heatmap.

Two panels:

  S3A  GLOBAL-cognition target  (raw cogn_global; canonical model)
  S3B  RESIDUAL-cognition target (gpath_only residualized variant)

Each panel is a method (rows) x cell-type (columns) heatmap of per-cell-type
importance RANK (1 = most important of 31). Cell types are ordered by mean
rank across the eleven methods so that consistently-top types cluster on the
left. S3B reuses the S3A cell-type ordering so the two panels are directly
comparable column-by-column.

The eleven methods and the file each per-cell-type value is read from (paths
relative to the per-target interpretability root):

  1.  IG            captum_ig/composite_attribution_summary.json
                    -> top_genes_per_cell_type, scored as the mean of
                       mean_abs_attribution over each cell type's own retained
                       top-K list (higher = more important)
  2.  GradientSHAP  captum_robustness/gradientshap_attribution_summary.json
                    -> top_genes_per_cell_type
  3.  SmoothGrad    captum_robustness/smoothgrad_attribution_summary.json
                    -> top_genes_per_cell_type
  4.  attn:attnlrp  attention_attribution/attention_attribution_summary.json
  5.  attn:gmar         (five named attention readouts, each a separate
  6.  attn:gaf_af        method; per-CT scalar = mean_importance, higher =
  7.  attn:gaf_gf        more important)
  8.  attn:gaf_agf
  9.  Wasserstein   distributional_resilience/
                    wasserstein_per_celltype_pseudobulk.json
                    -> wasserstein_per_gene_mean (higher = more important).
                       Both targets carry this summary, the one computed on
                       the raw per-subject pseudobulk expression, so both
                       panels read the same model-free statistic. The
                       identical shape and field names also arise when the
                       distance is computed on an attribution tensor, which
                       summarises another method's output instead, so the
                       file is identified by its provenance block.
  10. CMI           conditional_mi_per_celltype_raw_max.json
                    -> conditional_mi_given_pathology (higher = more
                       important). The raw_max file is the canonical CMI
                       (max aggregation over the raw per-CT pseudobulk); the
                       plain conditional_mi_per_celltype.json is the older
                       attribution-based variant and is not used here.
  11. LOCO          loco_zero_out/loco_per_celltype.json
                    -> delta_r2_vs_canonical. A larger DROP in R-squared when
                       a cell type is removed means it is more important, so
                       the importance scalar is the negative of the stored
                       delta (more negative delta -> higher importance).

No model is re-run: every value is read from an existing output file (the IG
total-attribution field is itself a stored attribution array aggregated over
genes). Guards are structural only: build_rank_table verifies all eleven
methods rank the same 31 cell types, a missing per-method file raises, and a
Wasserstein summary whose provenance does not identify it as the pseudobulk
statistic is refused by path. No rank or score is pinned to a manuscript
anchor. The panel annotations are data-driven: the GLOBAL annotation reports
the number of methods in which Splatter falls in the top five, and the RESIDUAL
annotation reports Splatter's consensus rank and the actual consensus leader.

Color and highlight policy: the heatmap colorscale alone encodes the rank
data. No cell type receives a manual spotlight box or a distinct color. Cell
-type tick labels are tinted by the project-stable per-CT palette only so
visual identity is consistent with the other manuscript figures, exactly as
in figs_consensus_audit.py.

Run with no arguments (fixed output stem, 600 DPI), matching the sibling
figure scripts:

::

    python fig_s3_interpretability_panel.py

Outputs ``figS3_interpretability.png`` and ``figS3_interpretability.pdf``
under ``outputs/canonical/manuscript_figures/``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.analysis.whole_model.method_registry import (
    METHOD_PATHS,
    RANK_CONSENSUS_METHODS,
    score_attention,
    score_captum,
    score_cmi,
    score_loco,
    score_wasserstein,
)

# Relative per-method locations from the shared registry. This module joins them onto
# a per-TARGET root (composite or residual) rather than a per-cohort one, so it takes
# the RELATIVE part directly. Note the relative form must carry no leading separator:
# ``Path(root) / "/a/b"`` discards root, because pathlib reads a rooted string as
# absolute.
#
# Two methods resolve differently per target. Their registry ROSMAP path points into
# the refreshed consensus tree, which was produced for the COMPOSITE target only and
# is therefore not target-relative; joining it onto a residual root names a file that
# does not exist. For a residual target the registry's target-relative path is used
# instead, and that summary has NOT been refreshed. See ``_relpaths_for``.
_METHOD_RELPATHS = {name: entry.rosmap for name, entry in METHOD_PATHS.items()}


def _relpaths_for(root: Path) -> dict[str, str]:
    """Per-method relative paths appropriate to one target's interpretability root."""
    if root == _GLOBAL_ROOT:
        return dict(_METHOD_RELPATHS)
    return {
        name: (entry.rosmap_per_target or entry.rosmap)
        for name, entry in METHOD_PATHS.items()
    }
from src.analysis.resilience_distributional import load_wasserstein_summary
from src.visualization.config import CELL_TYPE_COLORS  # noqa: E402
from src.visualization.theme import apply_theme, save_fig  # noqa: E402

# ---------------------------------------------------------------------------
# Per-target interpretability roots
# ---------------------------------------------------------------------------

_GLOBAL_ROOT = _ROOT / "outputs/canonical/interpretability"
_RESIDUAL_ROOT = (
    _ROOT / "outputs/canonical/cogn_residual/gpath_only/interpretability"
)
_DEFAULT_OUT_DIR = _ROOT / "outputs/canonical/manuscript_figures"

_N_CELL_TYPES = 31

# Five named attention readouts inside attention_attribution_summary.json.
_ATTENTION_READOUTS = ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf")

# Row order and display labels for the eleven methods (top to bottom).
# (local key, display label, registry label). The third entry ties each row to the
# shared registry so the voting subset below is DERIVED rather than restated: this
# panel's local keys do not match the registry's labels, and a second hand-written
# list of "the methods that count" is exactly how two figures come to report the same
# quantity over different method sets.
_METHOD_ROWS: tuple[tuple[str, str, str], ...] = (
    ("IG", "Integrated gradients", "IG"),
    ("GradientSHAP", "GradientSHAP", "GradientSHAP"),
    ("SmoothGrad", "SmoothGrad", "SmoothGrad"),
    ("attn_attnlrp", "Attention: AttnLRP", "AttnLRP"),
    ("attn_gmar", "Attention: GMAR", "GMAR"),
    ("attn_gaf_af", "Attention: GAF-AF", "GAF AF"),
    ("attn_gaf_gf", "Attention: GAF-GF", "GAF GF"),
    ("attn_gaf_agf", "Attention: GAF-AGF", "GAF AGF"),
    ("Wasserstein", "Distributional Wasserstein-1", "Wasserstein"),
    ("CMI", "Conditional mutual information", "CMI"),
    ("LOCO", "Leave-one-cell-type-out", "LOCO"),
)

# Every row is DRAWN; only these aggregate. A method whose per-cell-type ordering is
# not identifiable still earns its row, so a reader can see what it produces, without
# that ordering entering a count or a mean rank.
_VOTING_KEYS: tuple[str, ...] = tuple(
    key for key, _, registry_label in _METHOD_ROWS
    if registry_label in RANK_CONSENSUS_METHODS
)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required interpretability file missing: {path}")
    return json.loads(path.read_text())


def _attribution_scores(summary_path: Path) -> dict[str, float]:
    """Per-CT importance under the shared registry's Captum estimand.

    The mean of ``mean_abs_attribution`` over each cell type's own retained
    top-K gene list. The same summary also carries ``total_abs_attribution``,
    a SUM over the whole gene panel, and the two are not related by a common
    divisor: each cell type's mean is taken over a DIFFERENT gene subset, so
    nothing cancels and the two rank cell types differently.
    """
    return score_captum(_load_json(summary_path))


def _attention_scores(summary_path: Path) -> dict[str, dict[str, float]]:
    """Per-CT mean importance for each of the five attention readouts."""
    d = _load_json(summary_path)
    return {readout: score_attention(d, readout) for readout in _ATTENTION_READOUTS}


def _wasserstein_scores(path: Path) -> dict[str, float]:
    """Per-CT mean per-gene Wasserstein-1 (higher = more important).

    Read through the provenance-checking loader BEFORE scoring: the
    per-cell-type block alone does not say whether the distance was computed on
    raw pseudobulk expression or on an attribution tensor, and only the former
    is the model-free statistic this row of the panel is defined as.
    """
    return score_wasserstein(load_wasserstein_summary(path))


def _cmi_scores(path: Path) -> dict[str, float]:
    """Per-CT conditional MI given pathology (higher = more important)."""
    return score_cmi(_load_json(path))


def _loco_scores(path: Path) -> dict[str, float]:
    """Per-CT importance from leave-one-cell-type-out.

    A larger drop in R-squared when a cell type is removed means it is more
    important, so the importance scalar is the negative of the stored
    ``delta_r2_vs_canonical`` (more negative delta -> higher importance).
    """
    return score_loco(_load_json(path))


def load_method_scores(root: Path) -> dict[str, dict[str, float]]:
    """Assemble the eleven {method -> {cell_type -> importance}} mappings.

    Nine of the eleven methods read the same relative path under either target's
    interpretability root, ``root``. Wasserstein and CMI do not: their composite
    summaries live in the refreshed consensus tree, which exists for the composite
    target alone, so each target resolves them through ``_relpaths_for``.
    """
    scores: dict[str, dict[str, float]] = {}
    relpaths = _relpaths_for(root)

    scores["IG"] = _attribution_scores(
        root / relpaths["captum_ig"]
    )
    scores["GradientSHAP"] = _attribution_scores(
        root / relpaths["gradientshap"]
    )
    scores["SmoothGrad"] = _attribution_scores(
        root / relpaths["smoothgrad"]
    )

    attn = _attention_scores(
        root / relpaths["attention"]
    )
    for readout in _ATTENTION_READOUTS:
        scores[f"attn_{readout}"] = attn[readout]

    scores["Wasserstein"] = _wasserstein_scores(
        root / relpaths["wasserstein"]
    )

    scores["CMI"] = _cmi_scores(root / relpaths["cmi"])
    scores["LOCO"] = _loco_scores(root / relpaths["loco"])

    method_keys = [key for key, _, _ in _METHOD_ROWS]
    missing = [k for k in method_keys if k not in scores]
    if missing:
        raise KeyError(f"failed to load methods: {missing}")
    return scores


# ---------------------------------------------------------------------------
# Ranking + assembly
# ---------------------------------------------------------------------------


def _rank_cell_types(method_scores: dict[str, float]) -> dict[str, int]:
    """Rank cell types by descending importance (rank 1 = most important).

    Ties are broken by cell-type name for determinism (stable across runs).
    """
    cell_types = sorted(method_scores, key=lambda c: (-method_scores[c], c))
    return {ct: i + 1 for i, ct in enumerate(cell_types)}


def build_rank_table(
    scores: dict[str, dict[str, float]],
) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Return (sorted cell-type list, {method -> {cell_type -> rank}}).

    All eleven methods must rank the same set of 31 cell types; a mismatch
    raises rather than silently intersecting.
    """
    method_keys = [key for key, _, _ in _METHOD_ROWS]
    cell_type_sets = [frozenset(scores[m]) for m in method_keys]
    reference = cell_type_sets[0]
    for method, cts in zip(method_keys, cell_type_sets):
        if cts != reference:
            raise ValueError(
                f"cell-type set mismatch for method '{method}': "
                f"extra={sorted(cts - reference)} "
                f"missing={sorted(reference - cts)}"
            )
    if len(reference) != _N_CELL_TYPES:
        raise ValueError(
            f"expected {_N_CELL_TYPES} cell types, got {len(reference)}"
        )
    ranks = {m: _rank_cell_types(scores[m]) for m in method_keys}
    return sorted(reference), ranks


def mean_rank_order(
    cell_types: list[str], ranks: dict[str, dict[str, int]]
) -> list[str]:
    """Order cell types by ascending mean rank across all methods.

    Ties are broken by cell-type name for determinism.
    """
    def mean_rank(ct: str) -> float:
        return sum(ranks[m][ct] for m in _VOTING_KEYS) / len(_VOTING_KEYS)

    return sorted(cell_types, key=lambda c: (mean_rank(c), c))


def rank_matrix(
    cell_type_order: list[str], ranks: dict[str, dict[str, int]]
) -> np.ndarray:
    """Build the eleven-by-thirty-one rank matrix in row/column order."""
    method_keys = [key for key, _, _ in _METHOD_ROWS]
    mat = np.empty((len(method_keys), len(cell_type_order)), dtype=float)
    for i, method in enumerate(method_keys):
        for j, ct in enumerate(cell_type_order):
            mat[i, j] = ranks[method][ct]
    return mat


# ---------------------------------------------------------------------------
# Anchor verification
# ---------------------------------------------------------------------------


def global_splatter_summary(
    ranks: dict[str, dict[str, int]]
) -> tuple[dict[str, int], int]:
    """Return the GLOBAL-target Splatter rank per method and its top-5 count.

    Structural only (the eleven-method / 31-CT completeness is enforced in
    build_rank_table). No anchor is asserted: the figure states whatever the
    current ranks show, so the annotation reports the data-driven count of
    methods in which Splatter falls in the top five.
    """
    splatter_ranks = {m: ranks[m]["Splatter"] for m in [k for k, _, _ in _METHOD_ROWS]}
    # Counted over the VOTING methods only; the returned per-method ranks still cover
    # every drawn row, because the panel shows them all.
    n_top5 = sum(1 for m in _VOTING_KEYS if splatter_ranks[m] <= 5)
    return splatter_ranks, n_top5


def residual_consensus_summary(
    cell_types: list[str], ranks: dict[str, dict[str, int]]
) -> tuple[dict[str, int], str, float, float, int]:
    """Return the RESIDUAL-target Splatter ranks plus the consensus leader.

    Computes the consensus mean-rank ordering across methods and returns the
    leader (rank-1 cell type), Splatter's mean rank, the leader's mean rank,
    and Splatter's ordinal position. No anchor is asserted; the annotation
    states whatever the current ranks show.
    """
    splatter_ranks = {m: ranks[m]["Splatter"] for m in ranks}

    def mean_rank(ct: str) -> float:
        return sum(ranks[m][ct] for m in _VOTING_KEYS) / len(_VOTING_KEYS)

    consensus_order = sorted(cell_types, key=lambda c: (mean_rank(c), c))
    leader = consensus_order[0]
    splatter_ordinal = consensus_order.index("Splatter") + 1
    return (
        splatter_ranks,
        leader,
        mean_rank("Splatter"),
        mean_rank(leader),
        splatter_ordinal,
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _ct_color(cell_type: str) -> str:
    return CELL_TYPE_COLORS.get(cell_type, "#808080")


def _draw_panel(
    ax,
    mat: np.ndarray,
    cell_type_order: list[str],
    *,
    panel_tag: str,
    title: str,
    annotation: str,
    show_method_labels: bool,
    show_ct_labels: bool,
) -> "matplotlib.image.AxesImage":
    """Draw one method-by-cell-type rank heatmap into ``ax``.

    The colorscale uses ``viridis_r`` over the fixed rank range 1..31 so that
    rank 1 (most important) maps to the bright, salient end and rank 31 maps
    to the dark end. The mapping is identical across both panels, so the
    shared colorbar reads the same in S3A and S3B.
    """
    n_methods, n_cts = mat.shape
    im = ax.imshow(
        mat,
        aspect="auto",
        cmap="viridis_r",
        vmin=1.0,
        vmax=float(_N_CELL_TYPES),
    )

    ax.set_xticks(np.arange(n_cts))
    if show_ct_labels:
        ax.set_xticklabels(
            cell_type_order, rotation=55, ha="right", fontsize=6
        )
        for tick, ct in zip(ax.get_xticklabels(), cell_type_order):
            tick.set_color(_ct_color(ct))
    else:
        ax.set_xticklabels([])

    ax.set_yticks(np.arange(n_methods))
    if show_method_labels:
        labels = [label for _, label, _ in _METHOD_ROWS]
        ax.set_yticklabels(labels, fontsize=7)
    else:
        ax.set_yticklabels([])

    # Light gridlines between cells so the discrete rank cells read cleanly.
    ax.set_xticks(np.arange(-0.5, n_cts, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_methods, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", length=0)

    # Header is drawn as two stacked lines above the axes (title then a
    # smaller data-backed annotation) using explicit transAxes offsets so the
    # two never collide, regardless of how matplotlib would auto-place a
    # left-aligned title over the wide data area.
    ax.text(
        0.0,
        1.085,
        f"{panel_tag}  {title}",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )
    ax.text(
        0.0,
        1.018,
        annotation,
        transform=ax.transAxes,
        fontsize=7,
        va="bottom",
        ha="left",
        color="#333333",
    )
    return im


def render_figure(
    *,
    global_mat: np.ndarray,
    residual_mat: np.ndarray,
    cell_type_order: list[str],
    global_annotation: str,
    residual_annotation: str,
    out_dir: Path,
    dpi: int,
) -> list[Path]:
    """Render the two-panel S3 figure and write PNG + PDF.

    ``save_fig(..., include_pdf=True)`` (600 DPI) writes both the PNG and the
    PDF so the figure inherits the project paper-axes pass.
    """
    n_cts = len(cell_type_order)
    fig = plt.figure(figsize=(max(9.5, 0.34 * n_cts + 3.0), 9.5), dpi=dpi)
    # Two stacked heatmaps plus a slim shared colorbar column on the right.
    gs = GridSpec(
        2,
        2,
        width_ratios=[1.0, 0.03],
        height_ratios=[1.0, 1.0],
        hspace=0.5,
        wspace=0.04,
        figure=fig,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    cax = fig.add_subplot(gs[:, 1])

    _draw_panel(
        ax_a,
        global_mat,
        cell_type_order,
        panel_tag="A",
        title="Global-cognition target",
        annotation=global_annotation,
        show_method_labels=True,
        show_ct_labels=False,
    )
    im_b = _draw_panel(
        ax_b,
        residual_mat,
        cell_type_order,
        panel_tag="B",
        title="Residual-cognition target",
        annotation=residual_annotation,
        show_method_labels=True,
        show_ct_labels=True,
    )

    cbar = fig.colorbar(im_b, cax=cax)
    cbar.set_label("importance rank (1 = top of 31)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    # Tick at the salient end + a few reference ranks.
    cbar.set_ticks([1, 5, 10, 15, 20, 25, 31])

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "figS3_interpretability"
    written = list(save_fig(fig, stem, dpi=dpi, formats=("png",), include_pdf=True))
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    apply_theme("paper")

    # --- GLOBAL target -----------------------------------------------------
    global_scores = load_method_scores(_GLOBAL_ROOT)
    global_cts, global_ranks = build_rank_table(global_scores)
    global_splatter, splatter_top5_count = global_splatter_summary(global_ranks)
    n_methods_total = len(_VOTING_KEYS)
    cell_type_order = mean_rank_order(global_cts, global_ranks)

    print(
        f"GLOBAL: Splatter top-5 in {splatter_top5_count}/{n_methods_total} "
        "methods (rendered from current sources)."
    )
    print(
        "  Splatter ranks: "
        + ", ".join(
            f"{key}={global_splatter[key]}" for key, _, _ in _METHOD_ROWS
        )
    )

    # --- RESIDUAL target ---------------------------------------------------
    residual_scores = load_method_scores(_RESIDUAL_ROOT)
    residual_cts, residual_ranks = build_rank_table(residual_scores)
    if frozenset(residual_cts) != frozenset(cell_type_order):
        raise ValueError(
            "residual cell-type set differs from global; cannot share order."
        )
    (
        residual_splatter,
        residual_leader,
        splatter_mean_rank,
        leader_mean_rank,
        splatter_residual_rank,
    ) = residual_consensus_summary(residual_cts, residual_ranks)

    print(
        f"RESIDUAL: consensus leader is '{residual_leader}' "
        f"(mean rank {leader_mean_rank:.2f}); Splatter is rank "
        f"{splatter_residual_rank} of {_N_CELL_TYPES} "
        f"(mean rank {splatter_mean_rank:.2f})."
    )
    print(
        "  Splatter ranks: "
        + ", ".join(
            f"{key}={residual_splatter[key]}" for key, _, _ in _METHOD_ROWS
        )
    )

    # Annotations state the current data-driven counts, not a fixed claim: the
    # global annotation reports the number of methods in which Splatter is
    # top-5; the residual annotation reports Splatter's consensus rank and the
    # actual consensus leader.
    global_annotation = (
        f"Splatter top-5 in {splatter_top5_count} of {n_methods_total} methods"
    )
    residual_annotation = (
        f"Splatter rank {splatter_residual_rank} of {_N_CELL_TYPES}, "
        f"{residual_leader} leads"
    )

    # --- Matrices (shared cell-type column order) --------------------------
    global_mat = rank_matrix(cell_type_order, global_ranks)
    residual_mat = rank_matrix(cell_type_order, residual_ranks)

    written = render_figure(
        global_mat=global_mat,
        residual_mat=residual_mat,
        cell_type_order=cell_type_order,
        global_annotation=global_annotation,
        residual_annotation=residual_annotation,
        out_dir=_DEFAULT_OUT_DIR,
        dpi=600,
    )
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
