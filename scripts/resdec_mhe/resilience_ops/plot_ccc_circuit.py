"""Directed CCC moderation figures: circuit diagram and forest plot.

Renders the directed cell-cell-communication (CCC) moderation result from a
``per_channel.csv`` (design Section 7 schema) into two artifacts:

  1. ``ccc_moderation_circuit.png``
       A directed circuit over the six substrate cell types. Nodes are the
       cell types (excitatory vs inhibitory class is shape and color coded).
       Edges are the directed ligand-receptor channels whose moderation
       association clears the FDR cutoff (``q_storey < q_cutoff``), aggregated
       to one edge per directed ``(source, target)`` pair. Edge color encodes
       the sign of the strongest channel's interaction coefficient (one hue for
       protective ``beta_int > 0``, another for sensitizing ``beta_int < 0``),
       width scales with that coefficient's magnitude, and the lowest-q
       ligand-receptor channel on the pair is labeled. When no channel clears
       the cutoff, the circuit falls back to the top-k channels by ``q_storey``
       and the title states explicitly that nothing survived FDR, so the figure
       is a descriptive ranking only.

  2. ``ccc_moderation_forest.png``
       The top-k channels by ``q_storey`` ascending, one row each, with the
       interaction coefficient as a point and its 95% confidence interval as a
       horizontal bar against a reference line at zero, colored by sign. This
       figure is always populated, so it is the informative artifact when no
       channel clears FDR.

Framing: every title, label, and annotation describes a MODERATION
ASSOCIATION, a contribution-ranking of directed ligand-receptor channels that
moderate the pathology-to-cognition slope. An edge represents a channel whose
LIANA score (a pseudobulk expression product) associates with effect
modification, not a measured physiological signal and not a causal claim. The
sign convention follows the design: ``beta_int > 0`` buffers the slope
(protective), ``beta_int < 0`` steepens it (sensitizing).

Color policy (per ``feedback_no_default_protagonist.md``): channels are ordered
strictly by the data (``q_storey`` ascending, magnitude for edge width), no
single cell type or gene is privileged in ordering or color, and the palette is
a neutral protective/sensitizing diverging pair plus a neutral node scheme.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

logger = logging.getLogger(__name__)

# The six substrate (S6) cell types: three excitatory, three inhibitory.
_EXCITATORY = (
    "Deep-layer intratelencephalic",
    "Upper-layer intratelencephalic",
    "Deep-layer corticothalamic and 6b",
)
_INHIBITORY = (
    "MGE interneuron",
    "CGE interneuron",
    "LAMP5-LHX6 and Chandelier",
)
_S6_ORDER = _EXCITATORY + _INHIBITORY

# Neutral diverging hues for the moderation sign (not a cell-type spotlight).
_PROTECTIVE_COLOR = "#2c7fb8"   # beta_int > 0 buffers the slope
_SENSITIZING_COLOR = "#d95f4c"  # beta_int < 0 steepens the slope

# Neutral two-color node scheme by E/I class, paired with a shape code.
_EXC_NODE_COLOR = "#dfe6ec"
_INH_NODE_COLOR = "#efe3d2"
_NODE_EDGE_COLOR = "#33414d"

# Edge width scaling: a floor so weak edges stay visible, scaled by |beta_int|.
_EDGE_WIDTH_MIN = 1.4
_EDGE_WIDTH_SPAN = 5.0

_DPI = 200


def _short_label(name: str, width: int = 22) -> str:
    """Truncate a long cell-type or gene name for a compact axis label."""
    name = str(name)
    if len(name) <= width:
        return name
    return name[: width - 1] + "…"


def _sign_color(beta: float) -> str:
    """Diverging color for the sign of an interaction coefficient."""
    return _PROTECTIVE_COLOR if float(beta) >= 0.0 else _SENSITIZING_COLOR


def _circular_positions(nodes: list[str]) -> dict[str, np.ndarray]:
    """Evenly spaced positions on the unit circle, in the given node order.

    Excitatory nodes occupy the upper arc and inhibitory the lower arc because
    the node list is class-grouped, which keeps E and I visually separable
    without privileging any single cell type.
    """
    n = len(nodes)
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 + 2.0 * np.pi, n, endpoint=False)
    return {
        node: np.array([np.cos(a), np.sin(a)], dtype=np.float64)
        for node, a in zip(nodes, angles)
    }


def _strongest_per_pair(channels: pd.DataFrame) -> pd.DataFrame:
    """Reduce channels to one row per directed (source, target) pair.

    For each directed pair the retained row carries the strongest channel by
    ``|beta_int|`` (its sign and magnitude drive the edge color and width) plus
    the lowest-q channel's ligand-receptor names for the edge label.
    """
    records = []
    for (src, tgt), grp in channels.groupby(["source", "target"], sort=True):
        grp_valid = grp[np.isfinite(grp["beta_int"])]
        if grp_valid.empty:
            continue
        strongest = grp_valid.loc[grp_valid["beta_int"].abs().idxmax()]
        # Lowest-q channel on this pair supplies the displayed L-R label.
        labelled = grp_valid.loc[grp_valid["q_storey"].idxmin()]
        records.append({
            "source": src,
            "target": tgt,
            "beta_int": float(strongest["beta_int"]),
            "q_storey": float(strongest["q_storey"]),
            "label": (
                f"{labelled['ligand_complex']}>"
                f"{labelled['receptor_complex']}"
            ),
            "n_channels": int(len(grp_valid)),
        })
    return pd.DataFrame.from_records(
        records,
        columns=["source", "target", "beta_int", "q_storey", "label",
                 "n_channels"],
    )


def _draw_node(ax, pos: np.ndarray, is_exc: bool) -> None:
    """Draw a single cell-type node, shape and color coded by E/I class."""
    if is_exc:
        ax.scatter(
            pos[0], pos[1], marker="s", s=620, c=_EXC_NODE_COLOR,
            edgecolors=_NODE_EDGE_COLOR, linewidths=1.1, zorder=4,
        )
    else:
        ax.scatter(
            pos[0], pos[1], marker="o", s=720, c=_INH_NODE_COLOR,
            edgecolors=_NODE_EDGE_COLOR, linewidths=1.1, zorder=4,
        )


def _edge_width(beta: float, max_abs: float) -> float:
    """Linewidth scaled by |beta_int| relative to the strongest edge shown."""
    if max_abs <= 0.0:
        return _EDGE_WIDTH_MIN
    frac = min(1.0, abs(float(beta)) / max_abs)
    return _EDGE_WIDTH_MIN + _EDGE_WIDTH_SPAN * frac


def _draw_edge(ax, p0: np.ndarray, p1: np.ndarray, color: str,
               width: float, label: str) -> None:
    """Draw a directed edge between two distinct nodes with an arrow + label."""
    arrow = FancyArrowPatch(
        posA=tuple(p0), posB=tuple(p1),
        arrowstyle="-|>", mutation_scale=14,
        connectionstyle="arc3,rad=0.18",
        color=color, linewidth=width, alpha=0.85, zorder=3,
        shrinkA=16.0, shrinkB=18.0,
    )
    ax.add_patch(arrow)
    mid = 0.5 * (p0 + p1)
    # Offset the label perpendicular to the edge so it clears the arc.
    direction = p1 - p0
    norm = np.array([-direction[1], direction[0]], dtype=np.float64)
    nlen = np.linalg.norm(norm)
    if nlen > 0:
        norm = norm / nlen
    anchor = mid + norm * 0.12
    ax.text(
        anchor[0], anchor[1], label, fontsize=5.4, ha="center", va="center",
        color="#222222", zorder=6,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                  edgecolor="none", alpha=0.7),
    )


def _draw_self_loop(ax, pos: np.ndarray, color: str, width: float,
                    label: str) -> None:
    """Draw a self-pair (source == target) as a small loop on the node."""
    radial = pos / (np.linalg.norm(pos) or 1.0)
    off = radial * 0.16
    a = pos + off + np.array([-0.10, 0.0])
    b = pos + off + np.array([0.10, 0.0])
    loop = FancyArrowPatch(
        posA=tuple(a), posB=tuple(b),
        arrowstyle="-|>", mutation_scale=12,
        connectionstyle="arc3,rad=2.4",
        color=color, linewidth=width, alpha=0.85, zorder=3,
    )
    ax.add_patch(loop)
    anchor = pos + radial * 0.30
    ax.text(
        anchor[0], anchor[1], label, fontsize=5.4, ha="center", va="center",
        color="#222222", zorder=6,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                  edgecolor="none", alpha=0.7),
    )


def _node_legend_handles() -> list[Line2D]:
    """Legend handles for the node E/I shape-and-color scheme."""
    return [
        Line2D([0], [0], marker="s", linestyle="none", markersize=9,
               markerfacecolor=_EXC_NODE_COLOR,
               markeredgecolor=_NODE_EDGE_COLOR, label="excitatory cell type"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=9,
               markerfacecolor=_INH_NODE_COLOR,
               markeredgecolor=_NODE_EDGE_COLOR, label="inhibitory cell type"),
        Line2D([0], [0], color=_PROTECTIVE_COLOR, linewidth=3.0,
               label="protective channel (beta > 0)"),
        Line2D([0], [0], color=_SENSITIZING_COLOR, linewidth=3.0,
               label="sensitizing channel (beta < 0)"),
    ]


def render_circuit(channels: pd.DataFrame, n_sig: int, q_cutoff: float,
                   top_k: int) -> plt.Figure:
    """Build the directed moderation-circuit figure.

    ``channels`` is the set of rows to draw: the FDR-significant channels when
    ``n_sig > 0``, otherwise the top-k by ``q_storey`` (the fallback). The
    title states the significance status explicitly so the fallback can never
    imply FDR support.
    """
    fig, ax = plt.subplots(figsize=(8.6, 8.0))
    pos = _circular_positions(list(_S6_ORDER))

    # Nodes first so edges and labels sit on top.
    for node in _S6_ORDER:
        _draw_node(ax, pos[node], is_exc=node in _EXCITATORY)
        radial = pos[node] / (np.linalg.norm(pos[node]) or 1.0)
        lab_pos = pos[node] + radial * 0.20
        ax.text(
            lab_pos[0], lab_pos[1], _short_label(node, width=26),
            fontsize=6.2, ha="center", va="center", color="#1f1f1f",
            zorder=7,
        )

    pairs = _strongest_per_pair(channels)
    max_abs = float(pairs["beta_int"].abs().max()) if not pairs.empty else 0.0
    for _, row in pairs.iterrows():
        src, tgt = row["source"], row["target"]
        if src not in pos or tgt not in pos:
            continue
        color = _sign_color(row["beta_int"])
        width = _edge_width(row["beta_int"], max_abs)
        if src == tgt:
            _draw_self_loop(ax, pos[src], color, width, row["label"])
        else:
            _draw_edge(ax, pos[src], pos[tgt], color, width, row["label"])

    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")

    if n_sig > 0:
        title = (
            f"Directed CCC moderation circuit "
            f"({n_sig} channels at q < {q_cutoff:g})"
        )
    else:
        title = (
            f"Directed CCC moderation channels "
            f"(top {top_k} by q; NONE survived q < {q_cutoff:g} FDR, "
            f"descriptive ranking only)"
        )
    ax.set_title(title, fontsize=10.5, pad=12)
    ax.legend(handles=_node_legend_handles(), loc="lower center",
              ncol=2, fontsize=6.4, frameon=True, framealpha=0.95,
              bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        "Edge = directed ligand>receptor channel whose LIANA expression-product"
        " score associates with moderation of the pathology-to-cognition slope",
        fontsize=7.4, y=0.965,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return fig


def render_forest(top: pd.DataFrame, n_sig_shown: int,
                  q_cutoff: float) -> plt.Figure:
    """Build the forest plot of the top-k channels by ``q_storey`` ascending.

    Each row shows ``beta_int`` as a point with its 95% confidence interval as
    a horizontal bar, colored by sign, against a reference line at zero. The
    right margin annotates ``q_storey`` per row and the title states how many of
    the shown rows clear the FDR cutoff (possibly zero).
    """
    k = len(top)
    fig_h = max(3.2, 0.42 * k + 1.6)
    fig, ax = plt.subplots(figsize=(8.8, fig_h))

    # Lowest q at the top of the axis.
    y = np.arange(k)[::-1]
    betas = top["beta_int"].to_numpy(dtype=np.float64)
    lo = top["ci_lo_95"].to_numpy(dtype=np.float64)
    hi = top["ci_hi_95"].to_numpy(dtype=np.float64)
    colors = [_sign_color(b) for b in betas]

    ax.axvline(0.0, color="#555555", linewidth=0.9, linestyle=(0, (4, 2)),
               zorder=1)
    for yi, b, l, h, c in zip(y, betas, lo, hi, colors):
        ax.plot([l, h], [yi, yi], color=c, linewidth=2.0, alpha=0.85,
                zorder=2, solid_capstyle="round")
        ax.scatter(b, yi, s=34, color=c, zorder=3, edgecolors="white",
                   linewidths=0.5)

    labels = [
        f"{_short_label(r['source'], 18)}>{_short_label(r['target'], 18)} | "
        f"{_short_label(r['ligand_complex'], 12)}>"
        f"{_short_label(r['receptor_complex'], 12)}"
        for _, r in top.iterrows()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.0)
    ax.set_ylim(-0.6, k - 0.4)
    ax.set_xlabel("interaction coefficient beta_int (95% CI)\n"
                  "protective > 0, sensitizing < 0", fontsize=8.0)

    # Right-hand q_storey annotation per row.
    finite = np.concatenate([lo[np.isfinite(lo)], hi[np.isfinite(hi)],
                             betas[np.isfinite(betas)]])
    if finite.size:
        xmin, xmax = float(finite.min()), float(finite.max())
        span = (xmax - xmin) or 1.0
        ax.set_xlim(xmin - 0.10 * span, xmax + 0.30 * span)
        xq = xmax + 0.12 * span
        for yi, (_, r) in zip(y, top.iterrows()):
            ax.text(xq, yi, f"q = {float(r['q_storey']):.3g}", fontsize=5.6,
                    ha="left", va="center", color="#333333")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(True, axis="x", which="major", linewidth=0.5, color="#ededed",
            zorder=0)
    ax.set_axisbelow(True)

    ax.set_title(
        f"Directed CCC moderation channels: top {k} by q "
        f"({n_sig_shown} of {k} at q < {q_cutoff:g})",
        fontsize=10.0, pad=10,
    )
    fig.suptitle(
        "Ranking of directed ligand-receptor channels associated with"
        " moderation of the pathology-to-cognition slope (not signaling, not"
        " causal)",
        fontsize=7.2, y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return fig


def main(argv=None) -> int:
    """Render the circuit and forest figures from a per_channel.csv."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Plot the directed CCC moderation circuit + forest.",
    )
    parser.add_argument("--per-channel", type=Path, required=True,
                        help="per_channel.csv to plot (design Section 7).")
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="directory for the two output PNGs.")
    parser.add_argument("--q-cutoff", type=float, default=0.10,
                        help="significance cutoff on q_storey (default 0.10).")
    parser.add_argument("--top-k", type=int, default=20,
                        help="channels shown in the forest and circuit "
                             "fallback (default 20).")
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.per_channel)

    # Tested channels carry a finite beta_int and q_storey. The forest and
    # circuit both rank by q_storey, so drop rows without a usable q.
    tested = df[np.isfinite(df["beta_int"]) & np.isfinite(df["q_storey"])].copy()

    sig = tested[tested["q_storey"] < args.q_cutoff]
    n_sig = int(len(sig))

    # Circuit: significant edges when any clear the cutoff, otherwise the top-k
    # by q_storey as an explicitly descriptive fallback.
    if n_sig > 0:
        circuit_channels = sig
    else:
        circuit_channels = tested.nsmallest(args.top_k, "q_storey")
    fig_circuit = render_circuit(
        circuit_channels, n_sig=n_sig, q_cutoff=args.q_cutoff,
        top_k=args.top_k,
    )
    circuit_path = out_dir / "ccc_moderation_circuit.png"
    fig_circuit.savefig(circuit_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig_circuit)

    # Forest: always the top-k by q_storey ascending.
    top = tested.nsmallest(args.top_k, "q_storey").reset_index(drop=True)
    n_sig_shown = int((top["q_storey"] < args.q_cutoff).sum())
    fig_forest = render_forest(
        top, n_sig_shown=n_sig_shown, q_cutoff=args.q_cutoff,
    )
    forest_path = out_dir / "ccc_moderation_forest.png"
    fig_forest.savefig(forest_path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig_forest)

    logger.info("significant channels at q < %g: %d", args.q_cutoff, n_sig)
    logger.info("wrote %s", circuit_path)
    logger.info("wrote %s", forest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
