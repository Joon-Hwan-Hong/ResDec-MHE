"""Framework-led figures4–6 from existing observations and recorded estimates.

No predictor, target, test, null, interval or embedding is fitted. The original
194-donor serum producer exports summaries only, so those estimates are shown
without substituting another prediction roster. RNA uses the approved cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

from scripts.manuscript.figures import style as S

DEFAULT_OUT = ROOT / ".scratchpad/framework_reframing_20261006/implementation/f456"
RNA_CACHE = ROOT / "outputs/canonical/manuscript_figures/six_figure_display/rna_timing"
PINS: dict[str, str] = {}
RECORDS: list[dict] = []


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def track(path):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    PINS[str(p)] = sha(p)
    return p


def read(path):
    return json.loads(track(path).read_text())


def npz(path):
    return np.load(track(path), allow_pickle=True)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def start():
    S.start()
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.7,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.3,
            "legend.fontsize": 8.2,
        }
    )


def title(fig, letter, x, y, text):
    fw, fh = fig.get_size_inches()
    fig.text(x / fw, 1 - y / fh, letter, fontsize=11.5, weight="bold", va="top")


def ftext(fig, x, y, text, **kwargs):
    fw, fh = fig.get_size_inches()
    return fig.text(
        x / fw,
        1 - y / fh,
        text,
        va="top",
        fontsize=kwargs.pop("fontsize", 8.3),
        **kwargs,
    )


def legend(fig, x, y, w, handles, ncol=1):
    ax = S.place(fig, x, y, w, 0.42)
    S.bare(ax)
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        borderaxespad=0,
        ncol=ncol,
        handlelength=1.7,
        columnspacing=0.9,
        handletextpad=0.45,
    )


def save(fig, number, out, caption, panels, data, supplementary=False):
    # Normalize prose spacing only; gene symbols, values, signs and units remain literal.
    for compact, spaced in {
        "Figure4": "Figure 4",
        "Figure5": "Figure 5",
        "Figure6": "Figure 6",
        "in516": "in 516",
        "the272": "the 272",
        "coverage;346": "coverage; 346",
        "raw-cognition meanρ is0.3382": "raw-cognition mean ρ is 0.3382",
        "Raw-cognition meanρ is0.3382": "Raw-cognition mean ρ is 0.3382",
        "is0.3612": "is 0.3612",
        "are253/194": "are 253/194",
        "original76-base": "original 76-base",
        "is0.3897": "is 0.3897",
        "all31": "all 31",
        "in136": "in 136",
        "other135": "other 135",
        "use1,633": "use 1,633",
        "all1,714": "all 1,714",
        "All67": "All 67",
        "counts240": "counts 240",
        "counts467": "counts 467",
        "Actual487": "Actual 487",
        "actual487": "actual 487",
        "is0.2695": "is 0.2695",
        "seed42": "seed 42",
        "for468": "for 468",
        "fold-specific15": "fold-specific 15",
        "meanR²0.0698": "mean R² 0.0698",
        "Spearmanρ0.2459": "Spearman ρ 0.2459",
        "scored-foldR²": "scored-fold R²",
        "are365": "are 365",
        "scores42": "scores 42",
        "thirds:441": "thirds: 441",
        "circles,147": "circles, 147",
        "or426": "or 426",
        "squares,142": "squares, 142",
        "is−0.1198": "is −0.1198",
        "to−0.0283": "to −0.0283",
        "evaluations:86": "evaluations: 86",
        "and175": "and 175",
        "All136": "All 136",
        "across1,633": "across 1,633",
        "The16": "The 16",
        "All1,633": "All 1,633",
        "the141": "the 141",
        "own1,616": "own 1,616",
        "uses1,000": "uses 1,000",
        "to0.001": "to 0.001",
        "95%interval": "95% interval",
        "mean±oneSD": "mean ± one SD",
        "bootstrap95%": "bootstrap 95%",
        "Fisher95%": "Fisher 95%",
        "original95%": "original 95%",
        "meanρ": "mean ρ",
    }.items():
        caption = caption.replace(compact, spaced)
    assert len(caption.split()) <= 260, (number, len(caption.split()))
    fig.canvas.draw()
    fonts = [t.get_fontsize() for ax in fig.axes for t in S.drawn_texts(ax)]
    fonts += [t.get_fontsize() for t in fig.texts if t.get_visible() and t.get_text()]
    assert min(fonts) * 6.5 / fig.get_figwidth() >= 7
    geometry = {
        "width_inches": float(fig.get_figwidth()),
        "height_inches": float(fig.get_figheight()),
        "embedding_width_inches": 6.5,
        "minimum_word_font_points": min(fonts) * 6.5 / fig.get_figwidth(),
    }
    stem = f"figure_S{number}" if supplementary else f"figure{number}"
    destination = out / "supplementary" if supplementary else out
    destination.mkdir(parents=True, exist_ok=True)
    before = {p: sha(p) for p in PINS}
    assert before == PINS, "An input changed while rendering"
    old = S.OUT
    try:
        S.OUT = destination
        png, svg = S.write(fig, stem)
    finally:
        S.OUT = old
    plt.close(fig)
    (destination / f"{stem}.caption.txt").write_text(caption + "\n")
    dump(
        destination / f"{stem}.data.json",
        {"caption": caption, "panels": panels, "display": data},
    )
    record = {
        "number": number,
        "display_number": number,
        "scientific_family_id": "myeloid_sensitivity"
        if supplementary
        else {
            4: "antemortem_modelling",
            5: "molecular_correspondence",
            6: "cognitive_target_timing",
        }[number],
        "stable_supplementary_family": 10 if supplementary else None,
        "key": f"supplementary{number}" if supplementary else f"main{number}",
        "caption": caption,
        "caption_words": len(caption.split()),
        "panels": panels,
        "path": str(png),
        "svg_path": str(svg),
        "sha256": sha(png),
        "svg_sha256": sha(svg),
        **geometry,
        "geometry": geometry,
        "source_inputs": dict(PINS),
        "data_path": str(destination / f"{stem}.data.json"),
        "data_sha256": sha(destination / f"{stem}.data.json"),
        "scientific_compute": "Existing observations/estimates plus descriptive display arithmetic only; no fit/test/null/interval/UMAP",
        "implementation_inputs": {
            str(Path(__file__)): sha(Path(__file__)),
            str(Path(S.__file__)): sha(Path(S.__file__)),
        },
    }
    dump(destination / f"{stem}_contract.json", record)
    RECORDS.append(record)
    return record


def figure4(out):
    z = npz("outputs/canonical/antemortem_panels_per_fold.npz")
    has = z["has_platform"][0]
    assert has.shape == (516, 5) and (z["has_platform"] == has).all()
    platforms = [str(s) for s in z["platforms"]]
    assert platforms == ["metabolon", "baker", "leiden", "somascan", "monocyte"]
    names = [
        "Serum metabolites",
        "Serum lipids",
        "Serum oxylipins",
        "Plasma proteins",
        "Monocyte RNA",
    ]
    codes = (has * np.array([1, 2, 4, 8, 16])).sum(1)
    counts = Counter(codes.tolist())
    order = sorted(counts, key=lambda p: (p == 0, -counts[p], p))
    eligible = np.array([p.bit_count() >= 2 for p in order])
    available = has.sum(0).tolist()
    assert (
        available == [253, 214, 252, 173, 136] and int((has.sum(1) >= 2).sum()) == 272
    )
    raw = read("outputs/canonical/blood_encoder_residual/arm_vs_null_cogn.json")
    adjusted = read("outputs/canonical/blood_encoder_residual/arm_vs_null.json")
    track("configs/resdec_mhe/blood_encoder.yaml")
    assays = read("outputs/canonical/modalities_snapshot/serum_heldout_corrected.json")
    mono = read("outputs/monocyte_quant/resilience_arm.json")
    track("scripts/connection/modalities/serum_heldout_corrected.py")
    rows = [
        dict(platform=p, label=n, **assays[p + "|corrected"])
        for p, n in zip(platforms[:4], names[:4])
    ]
    rows.append(
        {
            "platform": "monocyte",
            "label": names[4],
            "n_train": mono["n_train"],
            "n_heldout": mono["n_test"],
            "r": mono["expression_vs_residual"]["r"],
            "r2": mono["expression_vs_residual"]["r2"],
            "batch": mono["batch"],
            "target_design_columns": mono["target_design_columns"],
        }
    )
    # The bounded search/producer inspection is recorded, not repaired by a new fit.
    missing = {
        "requested": "Exact original194 heldoutserum prediction/target vectors",
        "producer": "scripts/connection/modalities/serum_heldout_corrected.py",
        "producer_exports": "Only rounded aggregate JSON; no prediction/donor vector export",
        "searched": [
            "outputs/canonical/modalities_snapshot",
            ".scratchpad: serum/heldout/metabolon NPZ/NPY/CSV/parquet filenames",
            "original producer and direct callers",
        ],
        "status": "Not located; original estimates and distinct rosters retained",
        "substitute_roster": False,
        "refit": False,
    }
    dump(out / "serum194_cache_search.json", missing)
    fig = plt.figure(figsize=(7.25, 7.7))
    title(fig, "A", 0.16, 0.16, "")
    bar = S.place(fig, 1.74, 0.61, 5.15, 0.92)
    colours = [S.C["model"] if e else S.C["field"] for e in eligible]
    bar.bar(range(len(order)), [counts[p] for p in order], color=colours, width=0.64)
    for i, p in enumerate(order):
        bar.text(i, counts[p] + 4, str(counts[p]), ha="center", fontsize=8.2)
    bar.set_ylim(0, 192)
    bar.set_ylabel("Donors")
    bar.set_xticks([])
    S.grid(bar)
    mat = S.place(fig, 1.74, 1.68, 5.15, 1.04)
    for j, p in enumerate(order):
        ys = [i for i in range(5) if p & (1 << i)]
        mat.scatter([j] * 5, range(5), color="#E4E4E4", s=18, linewidths=0)
        if ys:
            mat.plot([j, j], [min(ys), max(ys)], color=S.C["ink"], lw=0.9)
            mat.scatter(
                [j] * len(ys), ys, color=colours[j], s=20, linewidths=0, zorder=3
            )
    mat.set_yticks(range(5), [f"{name}; n={n}" for name, n in zip(names, available)])
    mat.set_ylim(4.55, -0.55)
    mat.set_xlim(-0.65, len(order) - 0.35)
    mat.set_xticks([len(order) - 1], ["None"])
    S.heatmap_frame(mat)
    legend(
        fig,
        1.72,
        3.02,
        5.20,
        [
            Line2D(
                [],
                [],
                marker="s",
                color=S.C["model"],
                lw=0,
                label="At least two assays; n=272",
            ),
            Line2D(
                [],
                [],
                marker="s",
                color=S.C["field"],
                lw=0,
                label="Other availability patterns",
            ),
        ],
        2,
    )
    title(fig, "B", 0.16, 3.71, "")
    b = S.place(fig, 1.78, 4.30, 1.77, 2.16)
    for yy, rec in [(1, raw), (0, adjusted)]:
        b.plot(rec["interval"], [yy, yy], color=S.C["model"], lw=1.5)
        b.scatter(
            list(rec["per_fold_difference"].values()),
            [yy] * 5,
            facecolor="white",
            edgecolor=S.C["model"],
            s=23,
            zorder=3,
        )
        b.scatter(
            rec["paired_difference"], yy, marker="D", s=37, color=S.C["model"], zorder=4
        )
    b.set_yticks([1, 0], ["Cognition", "Pathology-adjusted\ncognition"])
    b.set_ylim(-0.6, 1.6)
    b.set_xlim(-0.05, 0.62)
    b.axvline(0, color=S.C["field"], lw=0.7)
    b.set_xlabel("Model−control correlation (ρ)")
    S.grid(b, "x")
    legend(
        fig,
        0.87,
        6.98,
        2.80,
        [
            Line2D(
                [],
                [],
                marker="D",
                color=S.C["model"],
                lw=1.3,
                label="Mean and 95% interval",
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                color=S.C["model"],
                lw=0,
                label="Matched fold means",
            ),
        ],
    )
    title(fig, "C", 3.85, 3.71, "")
    c = S.place(fig, 5.12, 4.30, 1.83, 2.16)
    c.barh(
        range(5),
        [r["r"] for r in rows],
        color=[S.C["assay"]] + [S.C["field"]] * 4,
        height=0.50,
    )
    c.set_yticks(
        range(5),
        [
            "Serum metabolites",
            "Serum lipids",
            "Serum oxylipins",
            "Plasma proteins",
            "Monocyte RNA",
        ],
    )
    c.set_ylim(4.65, -0.65)
    c.set_xlim(-0.24, 0.63)
    c.set_xticks([-0.2, 0, 0.2, 0.4])
    c.axvline(0, color=S.C["ink"], lw=0.7)
    c.set_xlabel("Held-out correlation (r)")
    S.grid(c, "x")
    for i, r in enumerate(rows):
        c.text(0.62, i, f"n={r['n_heldout']}", ha="right", va="center", fontsize=8.1)
    ftext(fig, 4.38, 6.97, "Monocyte model: RNA, age at death, sex", fontsize=8.2)
    caption = (
        "Figure 4 | Ante-mortem molecular inputs and cognitive modelling. A) Availability of five analyzable assay platforms in 516 ROSMAP donors. "
        "Each column is one observed availability combination; coloured dots identify present assays and pale dots absent assays. "
        "Bars count donors in that exact combination. Blue identifies combinations with at least two platforms, used by the272-donor neural application. "
        "Row n gives platform coverage; 346 donors have at least one usable platform. B) The five-assay neural model retains autopsy pathology and donor covariates. "
        "Diamonds give mean Spearman correlation differences against outcome-shuffled controls; open circles give five matched fold means over four technical runs. "
        "Lines are the original five-fold bootstrap 95% intervals. Raw-cognition mean ρ is 0.3382; its excess over control is 0.3612. "
        "The control evaluates joint-input prediction. The pathology-adjusted target uses a separately trained neural-only model. "
        "C) Original assay-only Pearson correlations with pathology-adjusted cognition in scoring donors outside the tissue-modelling cohort. "
        "The assay-specific fitting/scoring counts are 253/194, 214/155, 252/192, 173/710 and 136/107, in row order. "
        "Serum and plasma values retain their corrected full-panel preprocessing; monocyte RNA uses the original 76-base sequencing batch. "
        "Bars show point estimates; the serum metabolome estimate is 0.3897. "
        "The two applications have distinct donor sets, inputs and validation procedures."
    )
    return save(
        fig,
        4,
        out,
        caption,
        {
            "A": "Exact five-assay availability combinations",
            "B": "Joint-input neural raw/adjusted targets against original outcome controls",
            "C": "Original five assay-only heldout estimates",
        },
        {
            "availability": {
                "platforms": platforms,
                "names": names,
                "n_by_platform": available,
                "n_any": 346,
                "n_two_or_more": 272,
                "patterns": [
                    {
                        "code": p,
                        "count": counts[p],
                        "bits": [bool(p & (1 << i)) for i in range(5)],
                    }
                    for p in order
                ],
            },
            "neural_raw": raw,
            "neural_adjusted": adjusted,
            "heldout_assays": rows,
            "serum194_vectors": missing,
        },
    )


def get_rna():
    meta = read(RNA_CACHE / "rna_reconstruction.json")
    assert meta["status"] == "PASS" and meta["matrix_sha256"] == sha(
        RNA_CACHE / "rna_adjusted_observations.npz"
    )
    a = npz(RNA_CACHE / "rna_adjusted_observations.npz")
    roster = read(RNA_CACHE / "private_rna_roster.json")
    original = read(
        "outputs/canonical/modalities_snapshot/peripheral_vs_central_myeloid.json"
    )
    assert len(roster["donor_ids"]) == len(set(roster["donor_ids"])) == 136
    assert a["monocyte_microglia"].shape == (136, 136)
    assert (
        round(float(a["monocyte_gap"].mean()), 4)
        == original["arm_a_donor_identity"]["stages"][
            "demographics_and_technical_removed"
        ]["observed"]["gap"]
    )
    return a, original, roster


def get_proteins(out):
    from scripts.manuscript.figures import biological_revision_20261006 as old

    # Original read-only donor/target join. It evaluates no model or fitted effect.
    observed = old.vgf_observations(out)
    for p, h in old.SOURCES.items():
        pp = Path(p) if Path(p).is_absolute() else ROOT / p
        assert sha(pp) == h
        PINS[str(pp)] = h
    track(Path(old.__file__))
    joined = read("outputs/canonical/modalities_snapshot/readable_vs_relevant.json")
    scan = read(
        "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json"
    )
    rows = joined["per_protein"]
    primary = {r["protein"]: r for r in scan["rows"]}
    assert len(rows) == len(primary) == 67 and joined["axis_overlap_donors"] == 0
    for r in rows:
        p = primary[r["protein"]]
        assert [r["readability_r"], r["readability_q_BH"], r["readability_n"]] == [
            p["r"],
            p["q_BH"],
            p["n_heldout"],
        ]
    assert sum(r["is_exp171_hit"] for r in rows) == 10
    return observed, rows, primary


def ecdf(ax, values, **kwargs):
    x = np.sort(np.asarray(values))
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", **kwargs)


def figure5(out):
    a, original, _roster = get_rna()
    observed, proteins, primary = get_proteins(out)
    gaps = original["arm_a_donor_identity"]["specificity_gap_per_cell_type"]
    names = list(gaps["microglia_expressed_genes"]["gap"])
    assert len(names) == 31
    x1 = [gaps["microglia_expressed_genes"]["gap"][n] for n in names]
    x2 = [gaps["every_shared_gene"]["gap"][n] for n in names]
    labels = [S.short(n) for n in names]
    fig = plt.figure(figsize=(7.25, 8.95))
    title(fig, "A", 0.16, 0.18, "")
    pa = S.place(fig, 2.05, 0.85, 1.12, 7.32)
    for i, (x, y) in enumerate(zip(x1, x2)):
        pa.plot([x * 1000, y * 1000], [i, i], color=S.C["field"], lw=0.7)
        colour = S.C["glia"] if names[i] == "Microglia" else S.C["assay"]
        pa.scatter(x * 1000, i, s=22, color=colour, zorder=3)
        pa.scatter(
            y * 1000, i, s=22, marker="s", facecolor="white", edgecolor=colour, zorder=4
        )
    pa.set_yticks(range(31), labels)
    pa.set_ylim(30.65, -0.65)
    pa.set_xlim(-6, 24)
    pa.set_xticks([0, 10, 20])
    pa.axvline(0, color=S.C["field"], lw=0.7)
    pa.set_xlabel("Paired advantage (×10⁻³)")
    S.grid(pa, "x")
    legend(
        fig,
        0.69,
        8.52,
        2.90,
        [
            Line2D(
                [], [], marker="o", color=S.C["assay"], lw=0, label="1,633 shared genes"
            ),
            Line2D(
                [],
                [],
                marker="s",
                mfc="white",
                color=S.C["assay"],
                lw=0,
                label="1,714 shared genes",
            ),
        ],
    )
    title(fig, "B", 3.58, 0.18, "")
    pb = S.place(fig, 4.05, 0.78, 2.86, 1.17)
    ecdf(pb, a["monocyte_gap"], color=S.C["assay"], lw=1.35)
    ecdf(pb, a["brain_gap"], color=S.C["glia"], lw=1.35, ls="--")
    pb.axvline(0, color=S.C["field"], lw=0.7)
    pb.set_ylim(0, 1.03)
    pb.set_xlabel("Same−unmatched similarity")
    pb.set_ylabel("Donor fraction")
    S.grid(pb)
    legend(
        fig,
        3.92,
        2.42,
        3.0,
        [
            Line2D(
                [], [], color=S.C["assay"], lw=1.3, label="Monocyte–microglia; n=136"
            ),
            Line2D(
                [],
                [],
                color=S.C["glia"],
                lw=1.3,
                ls="--",
                label="Paired brain-input reference",
            ),
        ],
    )
    title(fig, "C", 3.58, 3.20, "")
    pc = S.place(fig, 4.09, 3.78, 2.78, 1.83)
    for hit in (False, True):
        subset = [r for r in proteins if r["is_exp171_hit"] == hit]
        pc.scatter(
            [r["readability_r"] for r in subset],
            [r["relevance_r"] for r in subset],
            s=25,
            facecolor=S.C["model"] if hit else "white",
            edgecolor=S.C["model"] if hit else S.C["field"],
            lw=0.8,
        )
    pc.axhline(0, color=S.C["field"], lw=0.7)
    pc.axvline(0, color=S.C["field"], lw=0.7)
    pc.set_xlim(-0.14, 0.35)
    pc.set_ylim(-0.28, 0.36)
    pc.set_xlabel("Serum→brain prediction (r)")
    pc.set_ylabel("Adjusted cognition (r)")
    S.grid(pc)
    offsets = {
        "VGF": (0.022, 0.042),
        "SYT12": (0.018, -0.005),
        "SYN1": (0.018, -0.02),
        "STX1A": (-0.105, 0.016),
        "IGFBP5": (0.015, -0.005),
    }
    for r in proteins:
        if r["protein"] in offsets:
            dx, dy = offsets[r["protein"]]
            pc.annotate(
                r["protein"],
                xy=(r["readability_r"], r["relevance_r"]),
                xytext=(r["readability_r"] + dx, r["relevance_r"] + dy),
                fontsize=8.2,
                arrowprops={"arrowstyle": "-", "color": S.C["field"], "lw": 0.5},
            )
    legend(
        fig,
        3.92,
        6.08,
        3.0,
        [
            Line2D(
                [],
                [],
                marker="o",
                color=S.C["model"],
                lw=0,
                label="Serum-prediction q<0.05",
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                color=S.C["field"],
                lw=0,
                label="Other measured proteins",
            ),
        ],
    )
    title(fig, "D", 3.58, 6.82, "")
    pd = S.place(fig, 4.08, 7.36, 2.59, 1.12)
    cmap = ListedColormap(
        np.loadtxt(
            track(
                ROOT
                / "outputs/canonical/manuscript_figures/framework_display/figure1_assets/palettes/bilbao.txt"
            )
        ),
        name="bilbao",
    )
    points = pd.scatter(
        [r["vgf"] for r in observed],
        [r["pathology_adjusted_cognition"] for r in observed],
        c=[r["pathology"] for r in observed],
        cmap=cmap,
        s=10,
        edgecolors=S.C["field"],
        lw=0.15,
        alpha=0.78,
    )
    pd.set_xlabel("VGF (log₂ relative abundance)")
    pd.set_ylabel("Adjusted cognition")
    S.grid(pd)
    cb = fig.colorbar(points, cax=S.place(fig, 6.79, 7.39, 0.10, 1.06))
    cb.set_label("Global pathology", fontsize=8.2, labelpad=2)
    ftext(fig, 5.48, 7.39, "n=487", ha="right")
    caption = (
        "Figure5 | Molecular correspondence between blood and brain. A) Mean paired advantage across all31 brain populations in136 matched donors: "
        "same-donor profile correlation minus its mean over the other135 donors. Circles use1,633 shared microglia-expressed genes; open squares use all1,714 shared genes. "
        "Purple identifies microglia. Connecting segments pair the gene sets. B) Empirical distributions of donor-specific advantages for monocyte–microglia "
        "(black solid) and oligodendrocyte–microglia from the same cached pooled brain inputs (purple dashed). RNA genes are adjusted for sex, age, microglial nucleus count "
        "and monocyte sequencing depth, then standardized across donors before cross-gene Pearson correlations. C) All67 proteins measured by selected reaction monitoring. "
        "Horizontal positions are sex-adjusted serum-metabolome prediction correlations scored outside the tissue cohort; vertical positions are associations with cross-fitted "
        "co-pathology-adjusted cognition within it. These axes use disjoint donor sets, with protein-specific fitting/scoring counts240–250/162–195 and cognitive counts467–487. "
        "Blue filled points identify ten proteins with serum-prediction Benjamini–Hochberg q<0.05; other proteins are open grey. D) Actual487-donor brain VGF observations "
        "and original fold-specific cognitive targets, coloured by global pathology. VGF is log₂ relative abundance; its stored cognitive correlation is0.2695. "
        "IT, intratelencephalic; CT, corticothalamic; NP, near-projecting; OPC, oligodendrocyte precursor; CGE/MGE, caudal/medial ganglionic eminence. "
        "The sparse population is labelled by SST/NPY/NOS1."
    )
    return save(
        fig,
        5,
        out,
        caption,
        {
            "A": "All31 original population/gene-set contrasts",
            "B": "All136 donor gaps and same-brain-input reference",
            "C": "67protein accessibility/cognitive dimensions on disjoint rosters",
            "D": "487actualVGFdonors and original cognitive target",
        },
        {
            "population_order": names,
            "gene_sets": [1633, 1714],
            "gene_set_gaps": [x1, x2],
            "monocyte_gap": a["monocyte_gap"].tolist(),
            "brain_gap": a["brain_gap"].tolist(),
            "n_rna_donors": 136,
            "proteins": [
                {**r, "n_train": primary[r["protein"]]["n_train"]} for r in proteins
            ],
            "protein_axis_roster_overlap": 0,
            "VGF_observations": observed,
            "VGF_source_unit": "log2relativeabundance",
            "VGF_new_fit": False,
        },
    )


def figure6(out):
    decline = read("outputs/canonical/decline_arm_two_seed_score.json")
    track("scripts/resdec_mhe/resilience_ops/score_decline_arm_two_seeds.py")
    track("configs/resdec_mhe/cogn_residual/panel_slope_cogn_global.yaml")
    track("outputs/canonical/cogn_residual/panel_slope_cogn_global/cache/summary.json")
    split = read("outputs/splits_slope468.json")
    obs = []
    cache_scores = []
    for f in range(5):
        path = f"outputs/canonical/cogn_residual/panel_slope_cogn_global/p5_seed42/fold{f}/val_predictions_best.npz"
        z = npz(path)
        ids = [str(s) for s in z["subject_ids"]]
        assert set(ids) == set(split["folds"][f]["val"])
        assert len(ids) == len(set(ids))
        obs.extend(
            [
                {"donor": s, "fold": f, "prediction": float(p), "target": float(t)}
                for s, p, t in zip(ids, z["predictions"], z["targets"])
            ]
        )
        cache_scores.append(
            {
                "fold": f,
                **{k: float(z[k]) for k in ("r2", "pearson_r", "spearman_rho")},
                "n": len(ids),
            }
        )
    assert len(obs) == len({r["donor"] for r in obs}) == 468
    assert all(np.isfinite([r["prediction"], r["target"]]).all() for r in obs)
    brain = read("outputs/canonical/brain_signal_in_time.json")
    draw = read(
        "outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json"
    )
    prospective = read(
        "outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json"
    )
    adjusted = read("outputs/canonical/cogn_residual/prognostic_cognitive_slope.json")
    track("scripts/connection/modalities/resilience_pred_vs_decline.py")
    track("scripts/connection/benchmark/prognostic_cognitive_slope.py")
    track("scripts/connection/modalities/serum_signal_vs_draw_interval.py")
    fig = plt.figure(figsize=(7.25, 8.95))
    title(fig, "A", 0.16, 0.16, "")
    pa = S.place(fig, 0.90, 0.74, 3.06, 2.13)
    pa.scatter(
        [r["target"] for r in obs],
        [r["prediction"] for r in obs],
        s=14,
        color=S.C["model"],
        alpha=0.56,
        lw=0,
    )
    lo = min(min(r["target"], r["prediction"]) for r in obs) - 0.06
    hi = max(max(r["target"], r["prediction"]) for r in obs) + 0.06
    pa.plot([lo, hi], [lo, hi], ls="--", color=S.C["field"], lw=0.8)
    pa.set_xlim(lo, hi)
    pa.set_ylim(lo, hi)
    pa.set_xlabel("Observed adjusted change (/year)")
    pa.set_ylabel("Predicted adjusted change (/year)")
    S.grid(pa)
    # Same observations/full range, fixed equal-width bins; no smoothing or fit.
    marginal_edges = np.linspace(lo, hi, 26)
    hm = S.place(fig, 0.90, 0.42, 3.06, 0.23)
    observed_counts, _, _ = hm.hist(
        [r["target"] for r in obs], bins=marginal_edges, color=S.C["model"], alpha=0.65
    )
    hm.set_xlim(lo, hi)
    S.bare(hm)
    hp = S.place(fig, 4.03, 0.74, 0.18, 2.13)
    predicted_counts, _, _ = hp.hist(
        [r["prediction"] for r in obs],
        bins=marginal_edges,
        orientation="horizontal",
        color=S.C["model"],
        alpha=0.65,
    )
    hp.set_ylim(lo, hi)
    S.bare(hp)
    ftext(fig, 1.02, 0.84, "n=468")
    title(fig, "B", 4.25, 0.16, "")
    ps = []
    for y, field, label, summary in [
        (0, "per_fold_r2", "Explained variation (R²)", decline["two_seed"]["mean_r2"]),
        (
            1,
            "per_fold_spearman",
            "Rank agreement (ρ)",
            decline["two_seed"]["fisher_z_spearman"],
        ),
    ]:
        ax = S.place(fig, 4.70, 0.85 + y * 1.28, 2.18, 0.49)
        values = [v for seed in decline["per_seed"].values() for v in seed[field]]
        ax.scatter(
            values,
            np.linspace(-0.055, 0.055, len(values)),
            s=22,
            facecolor="white",
            edgecolor=S.C["model"],
            zorder=3,
        )
        ax.scatter(summary, 0, marker="D", s=36, color=S.C["model"], zorder=4)
        ax.set_yticks([])
        ax.set_ylim(-0.13, 0.13)
        ax.set_xlim(0, 0.42)
        ax.set_xlabel(label)
        S.grid(ax, "x")
        ps.append(values)
    legend(
        fig,
        4.45,
        3.14,
        2.7,
        [
            Line2D(
                [], [], marker="D", color=S.C["model"], lw=0, label="Two-run summary"
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                color=S.C["model"],
                lw=0,
                label="Fold/run readings",
            ),
        ],
    )
    title(fig, "C", 0.16, 3.84, "")
    pc = S.place(fig, 0.92, 4.43, 2.88, 1.48)
    bins = brain["bins"]
    xx = [r["median_lag"] for r in bins]
    pc.plot(
        xx,
        [r["r_prediction_vs_composite_at_this_lag"] for r in bins],
        marker="o",
        color=S.C["model"],
        lw=1.1,
        ms=4,
    )
    yy = np.array([r["partial_r_holding_the_death_composite_fixed"] for r in bins])
    ci = np.array([r["partial_r_interval"]["ci95"] for r in bins])
    pc.errorbar(
        xx,
        yy,
        yerr=np.array([yy - ci[:, 0], ci[:, 1] - yy]),
        marker="s",
        mfc="white",
        color=S.C["model"],
        ls="--",
        lw=1.0,
        ms=4,
        capsize=2,
    )
    pc.axhline(0, color=S.C["field"], lw=0.7)
    pc.set_xlim(0, 18)
    pc.invert_xaxis()
    pc.set_ylim(-0.2, 0.82)
    pc.set_xticks([0, 5, 10, 15])
    pc.set_xlabel("Years before death")
    pc.set_ylabel("Correlation")
    S.grid(pc)
    legend(
        fig,
        0.88,
        6.36,
        3.0,
        [
            Line2D(
                [],
                [],
                marker="o",
                color=S.C["model"],
                lw=1.1,
                label="Earlier cognition",
            ),
            Line2D(
                [],
                [],
                marker="s",
                mfc="white",
                color=S.C["model"],
                ls="--",
                lw=1.1,
                label="Endpoint-adjusted",
            ),
        ],
    )
    title(fig, "D", 4.04, 3.84, "")
    pd = S.place(fig, 4.70, 4.43, 2.18, 1.48)
    for block, marker, ls in [
        (list(draw["by_tercile_for_reading_only"].values()), "o", "-"),
        (
            list(
                draw["terciles_within_a_capped_window"]["under_10y"][
                    "terciles"
                ].values()
            ),
            "s",
            "--",
        ),
    ]:
        pd.plot(
            [r["median_interval_y"] for r in block],
            [r["r"] for r in block],
            color=S.C["assay"],
            marker=marker,
            mfc=S.C["assay"] if marker == "o" else "white",
            ls=ls,
            lw=1.1,
            ms=4,
        )
    pd.set_xlim(1, 7)
    pd.set_ylim(0.15, 0.5)
    pd.set_xlabel("Draw-to-death interval (years)")
    pd.set_ylabel("Serum–cognition correlation")
    S.grid(pd)
    legend(
        fig,
        4.38,
        6.36,
        2.65,
        [
            Line2D(
                [],
                [],
                marker="o",
                color=S.C["assay"],
                lw=1.1,
                label="All intervals; n=441",
            ),
            Line2D(
                [],
                [],
                marker="s",
                mfc="white",
                color=S.C["assay"],
                ls="--",
                lw=1.1,
                label="Below 10 years; n=426",
            ),
        ],
    )
    title(fig, "E", 0.16, 7.14, "")
    pe = S.place(fig, 2.47, 7.73, 4.40, 0.70)
    ee = [prospective["pred_vs_slope_r"], adjusted["sig"]["partial_r"]]
    nn = [prospective["n"], adjusted["n"]]
    for i, (v, n) in enumerate(zip(ee, nn)):
        pe.plot([0, v], [1 - i, 1 - i], color=S.C["field"], lw=0.8)
        pe.scatter(v, 1 - i, marker="o" if i == 0 else "s", s=30, color=S.C["assay"])
        pe.text(0.32, 1 - i, f"n={n}", va="center", ha="right", fontsize=8.2)
    pe.set_yticks(
        [1, 0], ["Draw onward; final visit excluded", "Later visits; baseline adjusted"]
    )
    pe.set_ylim(-0.55, 1.55)
    pe.set_xlim(-0.025, 0.34)
    pe.axvline(0, color=S.C["field"], lw=0.7)
    pe.set_xlabel("Correlation with subsequent change")
    S.grid(pe, "x")
    caption = (
        "Figure6 | Cognitive level, historical decline and molecular sampling time. A) Actual seed42 fold-selected predictions for468 donors with at least three dated visits. "
        "Both axes measure annual cognitive change after the original fold-specific15-column pathology adjustment; the dashed line identifies equal observed/predicted values. "
        "Marginal histograms count the same donors over the full displayed range. "
        "B) Ten original fold/run readings from the matched two-run re-inference, with diamond summaries: meanR²0.0698 and Fisher-z Spearmanρ0.2459. "
        "A's one-run donor evaluation and B's matched two-run evaluation use separate inference outputs. Checkpoints were selected on scored-fold R². "
        "C) Separate nested cognitive-level predictions, averaged over two technical runs, versus earlier cognition (filled circles) and correlations adjusted for endpoint cognition (open squares). "
        "These cognitive-level predictions differ from A–B's historical-rate predictions. Bars retain stored within-fold Fisher95%intervals; "
        "available-fold correlations are Fisher-z averaged. Lag-bin rosters are365/408/400/439/358/278/161/46; the deepest partial scores42 donors in four folds. "
        "D) Separately constructed serum scores versus pathology-adjusted cognitive level across draw-interval thirds:441 donors (filled circles,147/third) or426 below ten years "
        "(open squares,142/third). Points are pooled descriptive Pearson correlations at recorded median intervals. The standardized prediction-by-interval coefficient is−0.1198 "
        "(original 95% interval −0.2114 to −0.0283). Lines guide the eye. E) Original serum/subsequent-slope correlations from two distinct evaluations:86 donors with the terminal "
        "assessment excluded (circle), and175 using strictly post-draw visits and adjustment for cognition at draw, age, sex, education and visit count (square). "
        "Their rosters/windows differ; stems join zero to point estimates."
    )
    return save(
        fig,
        6,
        out,
        caption,
        {
            "A": "Actual468donor seed42prediction cache",
            "B": "Matchedtwo-run10fold summaries",
            "C": "Alleight originaltissue/history bins",
            "D": "441/426originalserumdrawthirds",
            "E": "Separate86/175prospectiveprotocols",
        },
        {
            "historical_decline": decline,
            "seed42_cache_fold_scores": cache_scores,
            "seed42_observations": obs,
            "seed42_cache_aggregation_distinct_from_matched_reinference": True,
            "seed42_marginal_histograms": {
                "bin_edges": marginal_edges.tolist(),
                "observed_counts": observed_counts.astype(int).tolist(),
                "predicted_counts": predicted_counts.astype(int).tolist(),
                "n_observed": 468,
                "n_predicted": 468,
                "outliers_dropped": False,
                "new_distribution_fit": False,
            },
            "tissue_bins": [
                {
                    k: r[k]
                    for k in (
                        "median_lag",
                        "n_donors",
                        "r_prediction_vs_composite_at_this_lag",
                        "partial_r_holding_the_death_composite_fixed",
                        "partial_r_interval",
                    )
                }
                for r in bins
            ],
            "serum_draw_interval": draw,
            "prospective_evaluations": [prospective, adjusted],
            "omitted_selective_21donor_history": True,
        },
    )


def supplementary4(out):
    a, original, _roster = get_rna()
    terms = read(RNA_CACHE / "rna_all_transcript_contributions.json")
    assert (
        abs(
            sum(r["contribution"] for r in terms["rows"])
            - float(a["monocyte_gap"].mean())
        )
        < 2e-14
    )
    selected = sorted(terms["rows"], key=lambda r: -abs(r["contribution"]))[:16]
    stages = list(original["arm_a_donor_identity"]["stages"].values()) + [
        original["arm_a_donor_identity"]["all_141_donors_with_batch_conditioned_on"]
    ]
    fig = plt.figure(figsize=(7.25, 8.20))
    title(fig, "A", 0.16, 0.16, "")
    pa = S.place(fig, 0.78, 0.75, 2.55, 2.55)
    bound = float(np.max(np.abs(a["monocyte_microglia"])))
    im = pa.imshow(
        a["monocyte_microglia"],
        cmap="PuOr_r",
        norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound),
        interpolation="none",
    )
    pa.plot([-0.5, 135.5], [-0.5, 135.5], ls="--", color=S.C["ink"], lw=0.5)
    pa.set_xticks([0, 67, 135], [1, 68, 136])
    pa.set_yticks([0, 67, 135], [1, 68, 136])
    pa.set_xlabel("Brain donor order")
    pa.set_ylabel("Monocyte donor order")
    fig.colorbar(
        im, cax=S.place(fig, 0.80, 3.70, 2.5, 0.09), orientation="horizontal"
    ).set_label("Adjusted profile correlation")
    title(fig, "B", 3.71, 0.16, "")
    pb = S.place(fig, 4.72, 0.75, 2.18, 3.01)
    shares = [r["contribution"] / terms["sum"] * 100 for r in selected]
    pb.barh(range(16), shares, color=S.C["assay"], height=0.6)
    pb.set_yticks(range(16), [r["gene"] for r in selected], fontstyle="italic")
    pb.set_ylim(15.6, -0.6)
    pb.axvline(0, color=S.C["field"], lw=0.7)
    pb.set_xlabel("Share of total gap (%)")
    S.grid(pb, "x")
    title(fig, "C", 0.16, 4.55, "")
    title(fig, "D", 4.05, 4.55, "")
    pc = S.place(fig, 2.04, 5.14, 1.62, 1.91)
    pd = S.place(fig, 5.18, 5.14, 1.72, 1.91)
    labels = ["Raw; n=136", "Sex/age; n=136", "Plus counts; n=136", "Plus batch; n=141"]
    for i, r in enumerate(stages):
        mu = r["null"]["gap_null_mean"]
        sd = r["null"]["gap_null_sd"]
        yy = 3 - i
        pc.plot([mu - sd, mu + sd], [yy, yy], color=S.C["null"], lw=5)
        pc.plot(mu, yy, "|", color=S.C["field"], ms=8)
        pc.plot(r["observed"]["gap"], yy, "D", color=S.C["assay"], ms=4)
        ref = (
            r["brain_to_brain_reference"]["observed"]["gap"]
            if i < 3
            else r["brain_to_brain_reference_gap"]
        )
        pd.plot(ref, yy, "s", color=S.C["glia"], ms=4)
    pc.set_yticks(range(4), labels[::-1])
    pd.set_yticks(range(4), [])
    for ax in (pc, pd):
        ax.set_ylim(-0.6, 3.6)
        ax.axvline(0, color=S.C["field"], lw=0.7)
        S.grid(ax, "x")
    pc.set_xlabel("Monocyte–microglia gap")
    pd.set_xlabel("Oligodendrocyte–microglia gap")
    legend(
        fig,
        0.92,
        7.58,
        5.8,
        [
            Line2D([], [], marker="D", color=S.C["assay"], lw=0, label="Observed gap"),
            Line2D([], [], marker="|", color=S.C["field"], lw=4, label="Null mean±SD"),
            Line2D(
                [], [], marker="s", color=S.C["glia"], lw=0, label="Brain reference"
            ),
        ],
        3,
    )
    caption = (
        "Supplementary Figure4 | Source details and controls for paired RNA correspondence. A) All136×136 monocyte–microglia candidate donor pairings across1,633 shared "
        "microglia-expressed genes. Both axes retain original donor order; the diagonal identifies same-donor pairs. Colours give cross-gene Pearson correlation after adjustment for sex, "
        "age at death, microglial nucleus count and monocyte read depth, followed by gene standardization across donors. B) The16 largest-absolute transcript contributions to the "
        "same-minus-other correlation gap, retaining signed percentages. All1,633 terms sum to the original gap. Each term averages the product of row-centred, row-normalized "
        "monocyte expression and its paired-minus-other microglial entry. These are descriptive contributions, with no gene-wise test. C) Original RNA gaps after raw, demographic "
        "and additional nucleus/read-count adjustment in136 donors, followed by the141-donor batch-adjusted sensitivity using its own1,616-gene filter. Diamonds give observations; "
        "ticks and bands give the saved donor-permutation mean±oneSD. Each uses1,000 permutations and add-one gap p rounded to0.001. Bands are null spread rather than confidence "
        "intervals. D) Corresponding oligodendrocyte–microglia gaps from the same cached pooled brain expression inputs, preserving the separate scale. Genes and matrix entries "
        "are features/dependent comparisons; donors are the independent units."
    )
    return save(
        fig,
        4,
        out,
        caption,
        {
            "A": "136originaladjustedpairmatrix",
            "B": "16exacttranscriptterms",
            "C": "Allretainedadjustment/permutationcontrols",
            "D": "Pairedbrain-inputreference",
        },
        {
            "n_donors": 136,
            "matrix": a["monocyte_microglia"].tolist(),
            "selected_terms": selected,
            "selected_percentages": shares,
            "all_transcript_terms": terms,
            "original_control_stages": stages,
        },
        True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--figures", nargs="*", type=int, choices=[4, 5, 6], default=[4, 5, 6]
    )
    ap.add_argument("--supplementary4", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    assert out.is_relative_to(ROOT / ".scratchpad")
    out.mkdir(parents=True, exist_ok=True)
    start()
    for f in args.figures:
        PINS.clear()
        {4: figure4, 5: figure5, 6: figure6}[f](out)
    if args.supplementary4:
        PINS.clear()
        supplementary4(out)
    all_pins = {p: h for r in RECORDS for p, h in r["source_inputs"].items()}
    assert all(sha(p) == h for p, h in all_pins.items())
    dump(
        out / "panel_contract.json",
        {
            "main": [r for r in RECORDS if r["key"].startswith("main")],
            "supplementary": [
                r for r in RECORDS if r["key"].startswith("supplementary")
            ],
            "scientific_fits": 0,
            "source_inputs": all_pins,
        },
    )
    numbers = {}
    for record in RECORDS:
        if not record["key"].startswith("main"):
            continue
        data = json.loads(Path(record["data_path"]).read_text())["display"]
        if record["number"] == 4:
            numbers["figure4"] = {
                "availability": data["availability"],
                "neural_n": 272,
                "raw_rho": data["neural_raw"]["arm_mean"],
                "raw_control_difference": data["neural_raw"]["paired_difference"],
                "raw_difference_ci95": data["neural_raw"]["interval"],
                "adjusted_rho": data["neural_adjusted"]["arm_mean"],
                "adjusted_control_difference": data["neural_adjusted"][
                    "paired_difference"
                ],
                "adjusted_difference_ci95": data["neural_adjusted"]["interval"],
                "assay_only": data["heldout_assays"],
                "aggregation": "Arithmetic mean of20 fold/run Spearman readings; original control intervals bootstrap5 matched folds",
            }
        elif record["number"] == 5:
            numbers["figure5"] = {
                "n_rna_donors": 136,
                "n_populations": 31,
                "gene_sets": data["gene_sets"],
                "monocyte_mean_gap_from_cached_donors": float(
                    np.mean(data["monocyte_gap"])
                ),
                "brain_reference_mean_gap_from_cached_donors": float(
                    np.mean(data["brain_gap"])
                ),
                "n_proteins": 67,
                "n_serum_q_below_005": 10,
                "n_VGF": 487,
                "VGF_stored_cognitive_r": 0.2695,
                "axis_donor_overlap": 0,
            }
        elif record["number"] == 6:
            numbers["figure6"] = {
                "n_decline_donors": 468,
                "matched_two_run": data["historical_decline"]["two_seed"],
                "separate_seed42_cached_fold_scores": data["seed42_cache_fold_scores"],
                "tissue_lag_bins": data["tissue_bins"],
                "draw_n": data["serum_draw_interval"]["n_donors"],
                "draw_interval_product_term": data["serum_draw_interval"]["the_test"][
                    "terms"
                ]["prediction_x_interval"],
                "prospective_endpoint_excluded": data["prospective_evaluations"][0],
                "prospective_adjusted": data["prospective_evaluations"][1],
                "aggregation": "B originalFisher-z Spearman/directmeanR2 of10 fold/run readings; A uses separate one-run donor predictions",
            }
    dump(
        out / "numeric_report.json",
        {
            "main": [
                {"figure": r["number"], "panels": r["panels"], "data": r["data_path"]}
                for r in RECORDS
                if r["key"].startswith("main")
            ],
            "statement": "All selected values/arrays come from namedoriginalsources; the dataJSONs retainfullprecision and aggregation/sample scopes.",
            "numbers": numbers,
        },
    )


if __name__ == "__main__":
    main()
