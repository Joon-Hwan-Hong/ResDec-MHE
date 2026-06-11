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
                    -> cell_types_ranked_by_total_attribution (total |attr|,
                       which equals per-CT mean |attr| up to the constant
                       gene-count divisor; higher = more important)
  2.  GradientSHAP  captum_robustness/gradientshap_attribution_summary.json
                    -> cell_types_ranked_by_total_attribution
  3.  SmoothGrad    captum_robustness/smoothgrad_attribution_summary.json
                    -> cell_types_ranked_by_total_attribution
  4.  attn:attnlrp  attention_attribution/attention_attribution_summary.json
  5.  attn:gmar         (five named attention readouts, each a separate
  6.  attn:gaf_af        method; per-CT scalar = mean_importance, higher =
  7.  attn:gaf_gf        more important)
  8.  attn:gaf_agf
  9.  Wasserstein   GLOBAL:   wasserstein_per_celltype.json
                    RESIDUAL: distributional_resilience/
                              wasserstein_per_celltype_pseudobulk.json
                    -> wasserstein_per_gene_mean (higher = more important)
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
genes). Anchors are asserted before any figure is written: on the GLOBAL
target Splatter must rank in the top five for all eleven methods (and IG
must rank Splatter first with per-CT mean |attr| near 2.96e-4); on the
RESIDUAL target Splatter must not be the single dominant cell type. If any
anchor fails or any per-method file is missing, the script raises and writes
nothing.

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
_METHOD_ROWS: tuple[tuple[str, str], ...] = (
    ("IG", "Integrated gradients"),
    ("GradientSHAP", "GradientSHAP"),
    ("SmoothGrad", "SmoothGrad"),
    ("attn_attnlrp", "Attention: AttnLRP"),
    ("attn_gmar", "Attention: GMAR"),
    ("attn_gaf_af", "Attention: GAF-AF"),
    ("attn_gaf_gf", "Attention: GAF-GF"),
    ("attn_gaf_agf", "Attention: GAF-AGF"),
    ("Wasserstein", "Distributional Wasserstein-1"),
    ("CMI", "Conditional mutual information"),
    ("LOCO", "Leave-one-cell-type-out"),
)

# IG anchor: Splatter per-CT mean |attribution| on the GLOBAL target.
_IG_SPLATTER_MEAN_ABS_TARGET = 2.96e-4
_IG_SPLATTER_MEAN_ABS_RTOL = 0.02


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required interpretability file missing: {path}")
    return json.loads(path.read_text())


def _attribution_scores(summary_path: Path) -> dict[str, float]:
    """Per-CT importance from a Captum summary's ranked-by-total list.

    ``cell_types_ranked_by_total_attribution`` stores the sum of |attribution|
    over all genes per cell type. Dividing by the constant gene count gives
    the per-CT mean |attribution|; since the divisor is identical across cell
    types the ranking is the same either way, so the stored total is used
    directly as the importance scalar (higher = more important).
    """
    d = _load_json(summary_path)
    key = "cell_types_ranked_by_total_attribution"
    if key not in d:
        raise KeyError(f"{summary_path} missing '{key}'")
    return {e["cell_type"]: float(e["total_abs_attribution"]) for e in d[key]}


def _attention_scores(summary_path: Path) -> dict[str, dict[str, float]]:
    """Per-CT mean importance for each of the five attention readouts."""
    d = _load_json(summary_path)
    out: dict[str, dict[str, float]] = {}
    for readout in _ATTENTION_READOUTS:
        if readout not in d:
            raise KeyError(
                f"{summary_path} missing attention readout '{readout}'"
            )
        rows = d[readout]["rank_by_mean_importance"]
        out[readout] = {e["cell_type"]: float(e["mean_importance"]) for e in rows}
    return out


def _wasserstein_scores(path: Path) -> dict[str, float]:
    """Per-CT mean per-gene Wasserstein-1 (higher = more important)."""
    d = _load_json(path)
    return {
        e["cell_type"]: float(e["wasserstein_per_gene_mean"])
        for e in d["per_cell_type"]
    }


def _cmi_scores(path: Path) -> dict[str, float]:
    """Per-CT conditional MI given pathology (higher = more important)."""
    d = _load_json(path)
    return {
        e["cell_type"]: float(e["conditional_mi_given_pathology"])
        for e in d["per_cell_type"]
    }


def _loco_scores(path: Path) -> dict[str, float]:
    """Per-CT importance from leave-one-cell-type-out.

    A larger drop in R-squared when a cell type is removed means it is more
    important, so the importance scalar is the negative of the stored
    ``delta_r2_vs_canonical`` (more negative delta -> higher importance).
    """
    d = _load_json(path)
    return {
        e["cell_type"]: -float(e["delta_r2_vs_canonical"])
        for e in d["per_cell_type"]
    }


def load_method_scores(root: Path, *, is_global: bool) -> dict[str, dict[str, float]]:
    """Assemble the eleven {method -> {cell_type -> importance}} mappings.

    Parameters
    ----------
    root
        Per-target interpretability root directory.
    is_global
        Selects the Wasserstein source file (the global target keeps a
        root-level ``wasserstein_per_celltype.json``; the residual target
        only carries the pseudobulk variant under
        ``distributional_resilience/``).
    """
    scores: dict[str, dict[str, float]] = {}

    scores["IG"] = _attribution_scores(
        root / "captum_ig/composite_attribution_summary.json"
    )
    scores["GradientSHAP"] = _attribution_scores(
        root / "captum_robustness/gradientshap_attribution_summary.json"
    )
    scores["SmoothGrad"] = _attribution_scores(
        root / "captum_robustness/smoothgrad_attribution_summary.json"
    )

    attn = _attention_scores(
        root / "attention_attribution/attention_attribution_summary.json"
    )
    for readout in _ATTENTION_READOUTS:
        scores[f"attn_{readout}"] = attn[readout]

    if is_global:
        wasser_path = root / "wasserstein_per_celltype.json"
    else:
        wasser_path = (
            root
            / "distributional_resilience/wasserstein_per_celltype_pseudobulk.json"
        )
    scores["Wasserstein"] = _wasserstein_scores(wasser_path)

    scores["CMI"] = _cmi_scores(root / "conditional_mi_per_celltype_raw_max.json")
    scores["LOCO"] = _loco_scores(root / "loco_zero_out/loco_per_celltype.json")

    method_keys = [key for key, _ in _METHOD_ROWS]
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
    method_keys = [key for key, _ in _METHOD_ROWS]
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
    method_keys = list(ranks)

    def mean_rank(ct: str) -> float:
        return sum(ranks[m][ct] for m in method_keys) / len(method_keys)

    return sorted(cell_types, key=lambda c: (mean_rank(c), c))


def rank_matrix(
    cell_type_order: list[str], ranks: dict[str, dict[str, int]]
) -> np.ndarray:
    """Build the eleven-by-thirty-one rank matrix in row/column order."""
    method_keys = [key for key, _ in _METHOD_ROWS]
    mat = np.empty((len(method_keys), len(cell_type_order)), dtype=float)
    for i, method in enumerate(method_keys):
        for j, ct in enumerate(cell_type_order):
            mat[i, j] = ranks[method][ct]
    return mat


# ---------------------------------------------------------------------------
# Anchor verification
# ---------------------------------------------------------------------------


def verify_global_anchor(
    scores: dict[str, dict[str, float]], ranks: dict[str, dict[str, int]]
) -> dict[str, int]:
    """Assert the GLOBAL-target anchors; return Splatter rank per method.

    Anchors:
      * Splatter ranks in the top five (rank <= 5) for all eleven methods.
      * IG ranks Splatter first, with per-CT mean |attribution| near
        2.96e-4. The mean is recovered from the stored total by dividing by
        the gene count read from the IG summary.
    """
    method_keys = [key for key, _ in _METHOD_ROWS]
    splatter_ranks = {m: ranks[m]["Splatter"] for m in method_keys}
    not_top5 = {m: r for m, r in splatter_ranks.items() if r > 5}
    if not_top5:
        raise AssertionError(
            "GLOBAL anchor violated: Splatter is not top-5 for "
            f"{not_top5} (method -> rank). Expected rank <= 5 for all eleven."
        )

    if splatter_ranks["IG"] != 1:
        raise AssertionError(
            f"GLOBAL anchor violated: IG ranks Splatter {splatter_ranks['IG']}, "
            "expected 1."
        )

    ig_summary = _load_json(
        _GLOBAL_ROOT / "captum_ig/composite_attribution_summary.json"
    )
    n_genes = int(ig_summary["n_genes"])
    splatter_total = scores["IG"]["Splatter"]
    splatter_mean_abs = splatter_total / n_genes
    if not np.isclose(
        splatter_mean_abs,
        _IG_SPLATTER_MEAN_ABS_TARGET,
        rtol=_IG_SPLATTER_MEAN_ABS_RTOL,
    ):
        raise AssertionError(
            "GLOBAL anchor violated: IG Splatter per-CT mean |attr| = "
            f"{splatter_mean_abs:.6e}, expected ~{_IG_SPLATTER_MEAN_ABS_TARGET:.2e} "
            f"(rtol {_IG_SPLATTER_MEAN_ABS_RTOL})."
        )
    return splatter_ranks


def verify_residual_anchor(
    cell_types: list[str], ranks: dict[str, dict[str, int]]
) -> tuple[dict[str, int], str, float, float, int]:
    """Assert the RESIDUAL anchor; return Splatter ranks + leader info.

    Anchor: Splatter is not the single dominant cell type. Operationally,
    the cell type with the lowest mean rank across methods (the consensus
    leader) is not Splatter.

    Also returns Splatter's ordinal position in the consensus mean-rank
    ordering (1 = top of 31), so callers can state the precise rank rather
    than only that it is not first.
    """
    method_keys = list(ranks)
    splatter_ranks = {m: ranks[m]["Splatter"] for m in method_keys}

    def mean_rank(ct: str) -> float:
        return sum(ranks[m][ct] for m in method_keys) / len(method_keys)

    consensus_order = sorted(cell_types, key=lambda c: (mean_rank(c), c))
    leader = consensus_order[0]
    if leader == "Splatter":
        raise AssertionError(
            "RESIDUAL anchor violated: Splatter is the single consensus "
            "leader (lowest mean rank), but it should not be the dominant "
            "cell type on the residual target."
        )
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
        labels = [label for _, label in _METHOD_ROWS]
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

    ``save_fig`` (PNG only, 600 DPI) is used for the PNG so the figure
    inherits the project paper-axes pass; the PDF is written directly via
    ``fig.savefig`` because ``save_fig`` strips the ``pdf`` format.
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
    written = list(save_fig(fig, stem, dpi=dpi, formats=("png",)))
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight")
    written.append(pdf_path)
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    apply_theme("paper")

    # --- GLOBAL target -----------------------------------------------------
    global_scores = load_method_scores(_GLOBAL_ROOT, is_global=True)
    global_cts, global_ranks = build_rank_table(global_scores)
    global_splatter = verify_global_anchor(global_scores, global_ranks)
    cell_type_order = mean_rank_order(global_cts, global_ranks)

    print("GLOBAL anchor OK: Splatter top-5 across all eleven methods.")
    print(
        "  Splatter ranks: "
        + ", ".join(
            f"{key}={global_splatter[key]}" for key, _ in _METHOD_ROWS
        )
    )

    # --- RESIDUAL target ---------------------------------------------------
    residual_scores = load_method_scores(_RESIDUAL_ROOT, is_global=False)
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
    ) = verify_residual_anchor(residual_cts, residual_ranks)

    print(
        f"RESIDUAL anchor OK: consensus leader is '{residual_leader}' "
        f"(mean rank {leader_mean_rank:.2f}); Splatter is rank "
        f"{splatter_residual_rank} of {_N_CELL_TYPES} "
        f"(mean rank {splatter_mean_rank:.2f})."
    )
    print(
        "  Splatter ranks: "
        + ", ".join(
            f"{key}={residual_splatter[key]}" for key, _ in _METHOD_ROWS
        )
    )

    # Annotations are written only after both anchors pass, so the printed
    # claims are backed by the asserted data. The residual annotation states
    # Splatter's precise consensus rank rather than only that it is not first.
    global_annotation = "Splatter top-5 across all eleven methods"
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
