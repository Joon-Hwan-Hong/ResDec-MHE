"""Stage the 9 October review-cycle plates (Figures 2 to 6, Supplementary Figures 1 to 6).

This module applies the verified figure fixes of
``docs/reviews/review_20261008_round3/verified_figures_tables_refs.md`` (section 3) on top
of the 8 October (b) renderer, which stays byte-identical so the promoted 8 October plates keep
reproducing from their pinned code. Routes and display stems are the 8 October (b) ones; Figure 1
is author-owned and has no route here.

    route            display   change
    figure3          Fig. 2    E: -Braak stage reference per region and the five-model mean's CI
                               (stored rho, 2,000-draw bootstrap); A-C axis labels name the scale
    figure2          Fig. 3    C: wider-spaced third greys, smaller points; A, B, D: long
                               population names
    figure4          Fig. 4    assay names metabolome / lipidome / proteome; B: donor-level 95%
                               intervals (fold-and-donor cluster bootstrap, R6 readout) around
                               the stored excesses, in place of the five-fold bootstrap
    figure5          Fig. 5    C: all ten serum-supported proteins labelled
    figure6          Fig. 6    A: -global pathology and -age at death endpoint-adjusted
                               references; B: Fisher 95% intervals, ordinate from 0, abscissa
                               reversed so longer intervals sit left, A's time direction
    supplementary4   Fig. S1   B: robust 95% intervals (1.959964 x HC3 SE) instead of +/-1 SE
    supplementary2   Fig. S2   D: the three ROSMAP input-source donor groups above the SEA-AD rows
    supplementary3   Fig. S3   A: rank numerals in ink; B: sign cues and a labelled 0 tick
    supplementary8   Fig. S4   C: assay names metabolome / lipidome / proteome
    supplementary10  Fig. S5   unchanged content, re-rendered for one renderer record
    supplementary7   Fig. S6   B: fold-mean ticks, key reduced to the matched-fold connector and
                               the tick; C: Fisher 95% intervals

Every plotted value is a saved artifact value. Display arithmetic added here is limited to the
closed-form Fisher interval tanh(atanh(r) +/- 1.959964 / sqrt(n - 3)) from a stored r and its
stored n (Figure 6B, S6C), scaling a stored HC3 standard error by 1.959964 (S1B), and the
arithmetic mean of five stored fold R2 values (S6B). There is no model fit, forward pass,
permutation, resampling or new estimator; Figure 4B's donor-level intervals are read from their
saved readout, which did the resampling.

Population colours follow ``colour_dictionary_20261009.json`` (categorical and neutral entries
identical to 8 October (b); only the expression-third greys changed). ``population_colour_audit``
refuses any population name drawn in a colour other than ink or its class hue, so a population
keeps one colour across Figures 2 to 6 and the supplements.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))

import reader_revision_20261008b as B  # noqa: E402  (collectors, gates, carried routes; unchanged)
import style as S  # noqa: E402

REV = B.REV
META = B.META
CANONICAL = B.CANONICAL
REVISION = "20261009"
DICTIONARY_PATH = HERE / "colour_dictionary_20261009.json"
DICTIONARY = json.loads(DICTIONARY_PATH.read_text())
INK, REP, LINE, UNHI, BAND, ABSENT = B.INK, B.REP, B.LINE, B.UNHI, B.BAND, B.ABSENT
NEURON, GLIA, SST, DFC, MTG, MEC = B.NEURON, B.GLIA, B.SST, B.DFC, B.MTG, B.MEC
LABEL, WIDTH = B.LABEL, B.WIDTH
EXPRESSION_THIRDS = tuple(DICTIONARY["ordered"]["expression_thirds"]["greys"])
Z975 = 1.959963984540054  # standard normal 0.975 quantile

REFERENCE_READOUTS = META / "reference_readouts/reference_readouts.json"
REFERENCE_READOUTS_SHA256 = "e5094e55b4a6d0622f1d541752fdcb6dacce322a8a0c1c57e8765fae69c12187"
COMPONENT_MARKERS = ROOT / "outputs/canonical/interpretability/splatter_marker_identity_deployed_by_component.json"
COMPONENT_MARKERS_SHA256 = "63c8e2c7824560a449988894d335fa5f97064c0f87e95199ae2f22d10baa37d3"
TWO_STAGE = ROOT / "outputs/canonical/modalities_snapshot/two_stage_cognition_plus_omics.json"
TWO_STAGE_SHA256 = "c1bb1ed3c371b31639f3093ee6950a48fcb4b07a3e74047693e9bba105e97cff"
# Figure 4B: fold-and-donor cluster bootstrap (folds, then donors within each drawn fold; 2,000
# draws) of the stored excess over the outcome-shuffled control, both targets, 272 donors.
DONOR_INTERVALS = ROOT / "outputs/canonical/review_cycle_20261009/readouts/r6_fig4b_donor_intervals.json"
DONOR_INTERVALS_SHA256 = "5c8dd4ce0bca3245b10c6f0e929339f232ea20ccb505e23a8dea2adef466ec8d"
DONOR_INTERVAL_TARGETS = {"raw": "raw_cognition", "adjusted": "pathology_adjusted_level"}

# Assay names as the text writes them (metabolome, lipidome, proteome), one per stored platform.
ASSAY_NAMES = ("Serum metabolome", "Serum lipidome", "Serum oxylipins", "Plasma proteome", "Monocyte RNA")
OLD_ASSAY_NAMES = ("Serum metabolites", "Serum lipids", "Serum oxylipins", "Plasma proteins", "Monocyte RNA")
PLATFORMS = ("metabolon", "baker", "leiden", "somascan", "monocyte")

# Long population names (Figure 5A's), broken once for the narrow A/B margins of Figure 3.
LONG_TWO_LINE = {
    "MGE interneuron": "MGE\ninterneuron", "CGE interneuron": "CGE\ninterneuron",
    "Deep-layer corticothalamic and 6b": "Deep-layer\nCT/6b", "Deep-layer intratelencephalic": "Deep-layer\nIT",
    "Upper-layer intratelencephalic": "Upper-layer\nIT", "LAMP5-LHX6 and Chandelier": "LAMP5-LHX6/\nChandelier",
    "Deep-layer near-projecting": "Deep-layer\nNP"}

# Figure 5C: the ten serum-supported proteins (BH q<0.05) and their label positions in data units.
# Six cluster labels form one column right of the cluster in the order of their points; SYN1 and
# GSTP1, the lowest left-hand points, label below the cluster where the panel is empty, so no
# leader crosses another leader or a filled point.
FIG5C_LABELS = {
    "VGF": (0.1885, 0.315, "center"), "SYT12": (0.262, 0.222, "left"),
    "SYT1": (0.272, 0.080, "left"), "STX4": (0.272, 0.035, "left"), "SV2B": (0.272, -0.010, "left"),
    "STX1B": (0.272, -0.055, "left"), "CD44": (0.272, -0.100, "left"), "PADI2": (0.272, -0.175, "left"),
    "SYN1": (0.165, -0.165, "center"), "GSTP1": (0.232, -0.225, "center")}

PINS = B.PINS
CAPTIONS_PATH = HERE / "reader_revision_captions_20261009.json"
CAPTIONS = json.loads(CAPTIONS_PATH.read_text()) if CAPTIONS_PATH.exists() else {}


# Route (family key) -> publication-contract record key (display key).
CONTRACT_KEY = {"figure3": "figure2", "figure2": "figure3", "figure4": "figure4", "figure5": "figure5",
                "figure6": "figure6", "supplementary4": "supplementary4", "supplementary2": "supplementary2",
                "supplementary3": "supplementary3", "supplementary8": "supplementary8",
                "supplementary10": "supplementary10", "supplementary7": "supplementary7"}


def staged_captions(contract: dict, edits: dict) -> dict:
    """Route -> caption: the contract's current caption with this revision's [old, new] spans applied.

    Each old span must occur exactly once in the current caption; every result keeps the 260-word
    ceiling. Records without spans keep their current caption."""
    current = {f["key"]: f["caption"] for f in contract["figures"]}
    unknown = set(edits) - set(CONTRACT_KEY.values())
    if unknown:
        raise ValueError(f"Caption edits name records with no route here: {sorted(unknown)}")
    captions = {}
    for route, key in CONTRACT_KEY.items():
        text = current[key]
        for old, new in edits.get(key, []):
            if text.count(old) != 1:
                raise ValueError(f"{key}: span occurs {text.count(old)} times: {old!r}")
            text = text.replace(old, new)
        if len(text.split()) > 260:
            raise ValueError(f"{key}: caption has {len(text.split())} words")
        captions[route] = text
    return captions


# --------------------------------------------------------------------------- helpers
def fisher_interval(r: float, n: int) -> list[float]:
    """Closed-form Fisher-z 95% interval for a Pearson r from n independent donors."""
    if not (-1 < r < 1) or n <= 3:
        raise ValueError(f"Fisher interval needs |r| < 1 and n > 3 (r={r}, n={n})")
    z, half = np.arctanh(r), Z975 / np.sqrt(n - 3)
    return [float(np.tanh(z - half)), float(np.tanh(z + half))]


def population_colour_audit(fig):
    """A population name may be drawn in ink or in its class hue, and nowhere in another hue.

    Covers tick labels and axes text across the plate. Returns ``[(name, colour)]`` for any
    population name drawn in a colour other than ink (or near-black) or its dictionary class hue.
    """
    names = {**{n: NEURON for n in S.NEURON_TYPES}, **{n: GLIA for n in S.GLIA_TYPES}}
    names.update({S.short(n): c for n, c in list(names.items())})
    names.update({LONG_TWO_LINE[n].replace("\n", " "): NEURON for n in LONG_TWO_LINE})
    names.update({"Astrocyte": GLIA, "Microglia": GLIA, "OPC": GLIA, "Committed OPC": GLIA,
                  "Oligodendrocyte": GLIA, LABEL: SST})
    bad = []
    for ax in fig.axes:
        for t in [*ax.texts, *ax.get_xticklabels(), *ax.get_yticklabels()]:
            text = " ".join(t.get_text().split()).split(" ·")[0].split(" (")[0]
            hue = names.get(text)
            if hue is None:
                continue
            colour = B._hex(t.get_color())
            if B.chromatic(colour) and colour != hue.lower():
                bad.append((text, colour))
    return bad


def deliver(route, fig, out, panels, display, *, allowed_text=(), hues=(), extra=None, dpi=600):
    """The 8 October (b) gates, then this revision's record (captions, dictionary, renderer)."""
    stem = B.DISPLAY[route]
    B.unify_type(fig)
    B.italic_gene_symbols(fig)
    bad = B.in_plot_text_gate(fig, allowed_text)
    if bad:
        raise AssertionError(f"{stem}: explanatory text on the plate: {bad}")
    texts = B.in_plot_texts(fig)
    violations = B.dictionary_violations(fig, hues)
    if violations:
        raise AssertionError(f"{stem}: colours outside the figure's dictionary hues {hues}: {violations}")
    misnamed = population_colour_audit(fig)
    if misnamed:
        raise AssertionError(f"{stem}: population drawn outside its class colour: {misnamed}")
    covered = B.legends_over_data(fig)
    if covered:
        raise AssertionError(f"{stem}: legend over data: {covered}")
    collisions = B.layout_collisions(fig)
    if collisions:
        raise AssertionError(f"{stem}: key or letter on a panel: {collisions}")
    png, svg, geometry = REV.check_and_save(fig, out, stem, dpi=dpi)
    caption = CAPTIONS[route]
    words = len(caption.split())
    if words > 260:
        raise AssertionError(f"{route} caption has {words} words")
    (out / f"{stem}.caption.txt").write_text(caption + "\n")
    data_path = out / f"{stem}.data.json"
    data_path.write_text(json.dumps(REV.plain(display), indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    if any(B.sha(path) != digest for path, digest in PINS.items()):
        raise ValueError("A pinned display source changed during rendering")
    record = {
        "status": "STAGED_CANDIDATE", "revision": REVISION, "route": route, "stem": stem,
        "caption": caption, "caption_words": words, "panels": panels,
        "path": str(png), "sha256": B.sha(png), "svg_path": str(svg), "svg_sha256": B.sha(svg),
        "data_path": str(data_path), "data_sha256": B.sha(data_path), "in_plot_texts": texts,
        "colour_dictionary": str(DICTIONARY_PATH), "colour_dictionary_sha256": B.sha(DICTIONARY_PATH),
        "dictionary_hues": list(hues), "population_colour_audit": "PASS",
        "source_inputs": dict(PINS), "renderer": str(Path(__file__).resolve()),
        "renderer_sha256": B.sha(__file__),
        "carried_renderers": {str(Path(B.__file__).resolve()): B.sha(B.__file__),
                              str(Path(REV.__file__).resolve()): B.sha(REV.__file__)},
        "captions_path": str(CAPTIONS_PATH), "captions_sha256": B.sha(CAPTIONS_PATH),
        "style_sha256": B.sha(S.__file__), **geometry,
        "typography": {"text_pt": B.TEXT_PT, "letter_pt": B.LETTER_PT, "plate_width_in": WIDTH},
        "proofs": REV.proofs(png, out, stem),
        "scientific_fits": 0, "model_forwards": 0, "permutations": 0, "resampling": 0,
        "new_estimators": 0, **(extra or {}),
    }
    (out / f"{stem}.contract.json").write_text(json.dumps(REV.plain(record), indent=2, allow_nan=False,
                                                          ensure_ascii=False) + "\n")
    return record


def capture_b(function, *args):
    """Run an 8 October (b) route up to its save; return its figure, panels, display and gate arguments."""
    held = {}
    original = B.deliver

    def hold(route, fig, out, panels, display, **kwargs):
        held.update(route=route, fig=fig, panels=panels, display=display, kwargs=kwargs)
        return held

    B.deliver = hold
    try:
        function(*args)
    finally:
        B.deliver = original
    return held


def axis_by(fig, predicate, what):
    hits = [ax for ax in fig.axes if predicate(ax)]
    if len(hits) != 1:
        raise AssertionError(f"Expected one {what} axis, found {len(hits)}")
    return hits[0]


def place_inches(fig, axis, x, top, w, h):
    width, height = fig.get_size_inches()
    axis.set_position([x / width, 1 - (top + h) / height, w / width, h / height])


# --------------------------------------------------------------------------- Figure 2 (transport)
def collect_braak(regions):
    """Per SEA-AD region: stored Spearman rho of -Braak stage with E's outcome and the five-model mean,
    each with its stored 2,000-draw donor-bootstrap CI (one donor index matrix shared by both)."""
    staging = B.read_json(REFERENCE_READOUTS, REFERENCE_READOUTS_SHA256)["seaad_staging"]["regions"]
    rows = []
    for region in regions:
        entry = staging[region["region"]]
        braak = entry["staging"]["braak"]
        # Same donors and the same five frozen readings as E (the readout re-scored E's predictions).
        assert entry["n_scored_donors"] == braak["n"] == region["scored_donors"], region["region"]
        assert np.allclose(entry["per_model_spearman"], region["spearman"], atol=1e-9), region["region"]
        assert braak["boot"]["n_draws_finite"] == braak["boot"]["n_draws"] == 2000
        mean_boot = entry["five_model_mean_spearman_boot"]
        assert abs(entry["five_model_mean_spearman"] - region["descriptive_five_model_mean"]) < 1e-9
        assert mean_boot["n_draws_finite"] == mean_boot["n_draws"] == 2000
        rows.append({"region": region["region"], "n": braak["n"],
                     "five_model_mean": entry["five_model_mean_spearman"], "five_model_mean_boot95": mean_boot["ci95"],
                     "spearman_negated_braak": braak["spearman_negated_vs_outcome"],
                     "boot95": braak["boot"]["ci95"],
                     "source": "reference_readouts.json seaad_staging.regions[region].staging.braak"})
    return rows


def figure_transport(out: Path):
    v = B.collect_transport()
    braak = collect_braak(v["regions"])
    B.start()
    fig = plt.figure(figsize=(WIDTH, 9.0))

    # A: ROSMAP nested out-of-fold predictions, mean of two technical runs, equal axes.
    B.letter(fig, "A", 0.10, 0.10)
    a = S.place(fig, 0.66, 0.50, 2.06, 2.06)
    observed = np.array([r["observed"] for r in v["nested"]["rows"]])
    predicted = np.array([r["mean"] for r in v["nested"]["rows"]])
    lo = float(min(observed.min(), predicted.min())) - 0.15
    hi = float(max(observed.max(), predicted.max())) + 0.15
    a.plot([lo, hi], [lo, hi], ls="--", color=LINE, lw=0.8, zorder=1)
    a.scatter(observed, predicted, s=6, color=INK, alpha=0.45, linewidths=0, zorder=2)
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_aspect("equal", adjustable="box")
    ticks = [t for t in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)]
    a.set_xticks(ticks, [str(t).replace("-", "−") for t in ticks])
    a.set_yticks(ticks, [str(t).replace("-", "−") for t in ticks])
    a.set_xlabel("Observed cognition (composite)")
    a.set_ylabel("Predicted cognition (composite)")
    a.text(0.96, 0.05, "n=516", transform=a.transAxes, ha="right")
    S.grid(a, "both")

    # B (primary): PsychAD model score by observed rating.
    B.letter(fig, "B", 3.02, 0.10)
    raw, copath = v["primary"]["raw"], v["primary"]["copath"]
    b = S.place(fig, 3.62, 0.50, 3.45, 2.62)
    obs = np.asarray(raw["observed_oriented_target"], float)
    score = np.asarray(raw["model_score"], float)
    levels = raw["ordinal_levels"]
    box_rows = []
    for i, level in enumerate(levels):
        idx = np.flatnonzero(obs == level)
        values = score[idx]
        offset = ((idx * 0.6180339887498949) % 1 - 0.5) * 0.52
        b.scatter(i + offset, values, s=5.5, color=REP, alpha=0.45, linewidths=0, zorder=2)
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
        b.add_patch(Rectangle((i - 0.29, q1), 0.58, q3 - q1, facecolor="none", edgecolor=INK, lw=0.9, zorder=3))
        b.plot([i - 0.29, i + 0.29], [median, median], color=INK, lw=1.4, zorder=4)
        box_rows.append({"level": level, "n": int(len(idx)), "q1": q1, "median": median, "q3": q3})
    assert [r["n"] for r in box_rows] == raw["ordinal_donor_counts"]
    b.set_xticks(range(len(levels)), [f"{(0 if lv == 0 else lv):g}\nn={n}".replace("-", "−")
                                      for lv, n in zip(levels, raw["ordinal_donor_counts"])])
    b.set_xlim(-0.6, len(levels) - 0.4)
    b.set_ylim(-3.85, 0.52)
    # The frozen ROSMAP models output the ROSMAP cognitive composite's scale (F2-5).
    b.set_ylabel("Score, ROSMAP scale (+ = better)")
    b.set_xlabel("Observed −CDR (higher = better)")
    S.grid(b)

    # C: adjusted rating against the adjusted models' score.
    B.letter(fig, "C", 0.10, 3.72)
    c = S.place(fig, 0.66, 4.12, 2.06, 1.66)  # shorter than A so E gets the height its three sub-rows need
    c.scatter(copath["observed_oriented_target"], copath["model_score"], s=6, color=INK, alpha=0.40, linewidths=0)
    c.set_xlabel("Adjusted −CDR (higher = better)")
    c.set_ylabel("Score, ROSMAP scale (+ = better)")
    c.text(0.96, 0.05, "n=762", transform=c.transAxes, ha="right")
    S.grid(c, "both")

    # D: every PsychAD reading with the staging references and the cross-target readings.
    B.letter(fig, "D", 3.02, 3.72)
    d = S.place(fig, 5.25, 4.12, 1.82, 3.10)
    positions, y = [], 0
    for i, row in enumerate(v["d_rows"]):
        if i and row["outcome"] != v["d_rows"][i - 1]["outcome"]:
            y += 0.6
        positions.append(y)
        y += 1
    # One horizontal scale for D and E, wide enough for every drawn interval (the SEA-AD Braak
    # intervals reach 0.757).
    xlim = (-0.06, 0.80)
    for row, yy in zip(v["d_rows"], positions):
        lo95, hi95 = row["boot95"]
        assert xlim[0] < lo95 and hi95 < xlim[1], row["label"]
        B.interval(d, lo95, hi95, yy)
        if row["frozen_model_readings"]:
            d.scatter(row["frozen_model_readings"], np.full(5, yy), s=10, color=REP, zorder=3, linewidths=0)
        if row["kind"] == "reference":
            d.plot(row["spearman"], yy, "o", ms=5.0, mfc="white", mec=INK, mew=1.0, zorder=4)
        else:
            d.plot(row["spearman"], yy, "D", ms=5.2, color=INK, zorder=4)
        row["y"] = yy
    d.set_yticks(positions, [r["label"] for r in v["d_rows"]])
    d.set_ylim(positions[-1] + 0.6, -0.6)
    d.set_xlim(*xlim)
    d.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    d.axvline(0, color=LINE, lw=0.6)
    d.set_xlabel("Spearman ρ with the rating")
    S.grid(d, "x")
    tf = blended_transform_factory(fig.transFigure, d.transData)
    groups = {}
    for row in v["d_rows"]:
        groups.setdefault(row["outcome"], []).append(row["y"])
    for name, ys in groups.items():
        d.text(3.08 / WIDTH, (min(ys) + max(ys)) / 2, name, transform=tf, rotation=90, ha="left", va="center")
        d.plot([3.33 / WIDTH] * 2, [min(ys) - 0.3, max(ys) + 0.3], transform=tf, color=LINE, lw=0.8,
               clip_on=False)

    # E: ten SEA-AD regions; per region the five frozen models with stored pathology inputs (top),
    # the -Braak stage reference with its bootstrap CI (middle) and zero pathology input (bottom).
    B.letter(fig, "E", 0.10, 6.16)
    e = S.place(fig, 1.20, 6.44, 1.82, 2.16)
    regions = v["regions"]
    zero = (v["seaad_zero_pathology"] or {}).get("readings")
    for i, (region, ref) in enumerate(zip(regions, braak)):
        assert ref["region"] == region["region"]
        mean_lo, mean_hi = ref["five_model_mean_boot95"]
        assert xlim[0] < mean_lo and mean_hi < xlim[1], ref["region"]
        B.interval(e, mean_lo, mean_hi, i - 0.32, lw=0.75)
        e.scatter(region["spearman"], np.full(5, i - 0.32), s=8, color=REP, linewidths=0, zorder=2)
        e.plot(region["descriptive_five_model_mean"], i - 0.32, "|", color=INK, ms=5.0, mew=1.2, zorder=3)
        lo95, hi95 = ref["boot95"]
        assert xlim[0] < lo95 and hi95 < xlim[1], ref["region"]
        B.interval(e, lo95, hi95, i, lw=0.75)
        e.plot(ref["spearman_negated_braak"], i, "o", mfc="white", mec=INK, mew=0.9, ms=3.9, zorder=3)
        if zero and region["region"] in zero:
            e.scatter(zero[region["region"]], np.full(5, i + 0.32), s=9, facecolor="white",
                      edgecolor=REP, linewidths=0.7, zorder=2)
            e.plot(float(np.mean(zero[region["region"]])), i + 0.32, "|", color=INK, ms=5.0, mew=1.2, zorder=3)
    e.set_yticks(range(10), [f"{r['region']} · n={r['scored_donors']}" for r in regions])
    e.tick_params(axis="y", length=0)
    e.set_ylim(9.55, -0.55)
    e.set_xlim(*xlim)
    e.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    e.axvline(0, color=LINE, lw=0.6)
    e.set_xlabel("Spearman ρ with cognition")
    S.grid(e, "x")

    handles = [Line2D([], [], marker="o", lw=0, color=REP, markersize=3.6, label="Frozen ROSMAP model"),
               Line2D([], [], marker="D", lw=1.0, color=INK, markersize=4.6, label="Ensemble and 95% CI"),
               Line2D([], [], marker="o", lw=1.0, mfc="white", mec=INK, color=INK, markersize=4.6,
                      label="Staging reference and 95% CI"),
               Line2D([], [], marker="|", lw=0, color=INK, markersize=5.0, mew=1.2, label="Mean of five models")]
    if zero:
        handles.append(Line2D([], [], marker="o", lw=0, color=REP, mfc="white", mec=REP, markersize=4,
                              label="Zero pathology input"))
    B.key(fig, 3.40, 7.86, 3.8, 0.62, handles, ncol=2, columnspacing=1.0)
    display = {
        "A_rosmap_nested": {"n_donors": 516, "x": "observed", "y": "mean of seed21 and seed42 (stored)",
                            "pooled_r2_two_runs": v["nested"]["pooled_r2_two_runs"],
                            "pearson_mean_vs_observed": v["nested"]["pearson_mean_vs_observed"],
                            "axis_limits": [lo, hi], "equal_axes": True, "identity_line": True,
                            "axis_scale": "ROSMAP global cognitive composite"},
        "B_raw_boxes": box_rows, "B_metrics": raw["metrics"], "C_metrics": copath["metrics"],
        "BC_score_scale": "frozen ROSMAP models' output, on the ROSMAP cognitive composite's scale",
        "D_rows": v["d_rows"], "D_bootstrap": v["bootstrap"],
        "E_regions": [{k: r[k] for k in ("region", "scored_donors", "spearman", "descriptive_five_model_mean")}
                      for r in regions],
        "E_zero_pathology_hook": v["seaad_zero_pathology"] or "pending",
        "E_braak_reference": braak,
        "E_row_offsets": {"stored_pathology": -0.32, "braak_reference": 0.0, "zero_pathology": 0.32},
        "DE_shared_xlim": list(xlim),
    }
    return deliver("figure3", fig, out, B.PANELS["figure3"], display,
                   allowed_text=("−CDR", "Adjusted −CDR"), hues=(), extra={"display_number": 2, "family_key": "figure3"})


# --------------------------------------------------------------------------- Figure 3 (neuronal)
def figure_neuronal(out: Path):
    import gene_interval_view_20261007 as G

    v = B.collect_neuronal()
    B.start()
    fig = plt.figure(figsize=(WIDTH, 8.75))
    two_line = LONG_TWO_LINE

    # A (primary): HES4 partial association with donor-bootstrap intervals.
    B.letter(fig, "A", 0.10, 0.10)
    a = S.place(fig, 1.06, 0.48, 2.62, 3.05)
    for i, row in enumerate(v["hes4"]):
        B.interval(a, *row["boot95"], i - 0.13)
        a.plot(row["original"], i - 0.13, "o", ms=5.2, color=INK, mfc=INK if row["q_original"] < 0.10 else "white",
               mew=0.9, zorder=3)
        a.plot(row["adjusted"], i + 0.17, "s", ms=4.6, color=INK, mfc=INK if row["q_adjusted"] < 0.10 else "white",
               mew=0.9, zorder=3)
    a.axvline(0, color=LINE, lw=0.7)
    a.set_xlim(-0.02, 0.42)
    a.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "0.1", "0.2", "0.3", "0.4"])
    a.set_ylim(6.55, -0.55)
    a.set_yticks(range(7), [two_line[p] for p in B.POPULATIONS])
    a.tick_params(axis="y", length=0)
    a.set_xlabel("$\\it{HES4}$ association (+ = better)")
    S.grid(a, "x")

    # B: interaction coefficients per expression SD, original and covariate-adjusted.
    B.letter(fig, "B", 3.98, 0.10)
    lookup = {(r["cell_type"], r["gene"]): r for r in v["interaction"]}
    xlim = (-0.25, 0.42)
    columns = []
    for j, gene in enumerate(G.GENES):
        ax = S.place(fig, 4.80 + 0.79 * j, 0.48, 0.70, 3.05)
        ax.axvline(0, color=LINE, lw=0.7)
        for i, population in enumerate(B.POPULATIONS):
            row = lookup[(population, gene)]
            for dy, est, ci, q, marker, ms in ((-0.13, row["original_scaled"], row["original_scaled_ci95"],
                                                row["q_original"], "o", 4.6),
                                               (0.17, row["adjusted_scaled"], row["adjusted_scaled_ci95"],
                                                row["q_adjusted"], "s", 4.2)):
                assert xlim[0] < ci[0] <= est <= ci[1] < xlim[1], (population, gene)
                B.interval(ax, *ci, i + dy, lw=0.9)
                ax.plot(est, i + dy, marker, ms=ms, color=INK, mfc=INK if q < 0.10 else "white", mew=0.85, zorder=3)
        ax.set_xlim(xlim)
        ax.set_ylim(6.55, -0.55)
        ax.set_xticks([-0.2, 0, 0.2], ["−0.2", "0", "0.2"])
        ax.set_yticks(range(7), [two_line[p] for p in B.POPULATIONS] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.text(0.5, 1.02, gene, transform=ax.transAxes, ha="center", va="bottom", fontstyle="italic")
        S.grid(ax, "x")
        columns.append(ax)
    columns[1].set_xlabel("Slope change per SD (+ = milder)")
    B.key(fig, 1.06, 4.00, 6.0, 0.40, [
        Line2D([], [], marker="o", lw=0, color=INK, markersize=4.6, label="Original, q<0.10"),
        Line2D([], [], marker="o", lw=0, color=INK, mfc="white", markersize=4.6, label="Original, q≥0.10"),
        Line2D([], [], marker="s", lw=0, color=INK, markersize=4.2, label="With covariates, q<0.10"),
        Line2D([], [], marker="s", lw=0, color=INK, mfc="white", markersize=4.2, label="With covariates, q≥0.10"),
    ], ncol=4, columnspacing=1.2)

    # C: SHISA6/MGE fitted cognition over points coloured by expression third (VIS-16). The thirds'
    # greys are spaced in lightness and the points drawn smaller so the dense region separates.
    B.letter(fig, "C", 0.10, 4.62)
    c = S.place(fig, 0.66, 5.00, 2.75, 2.45)
    obs = v["observations"]
    expression = np.array([r["expression"] for r in obs])
    pathology = np.array([r["pathology"] for r in obs])
    cognition = np.array([r["cognition"] for r in obs])
    cuts = np.quantile(expression, [1 / 3, 2 / 3], method="linear")
    third = np.digitize(expression, cuts, right=True)  # 0 low, 1 middle, 2 high
    tones = EXPRESSION_THIRDS
    low_line = "#9A9A9A"  # the low third's dotted line, darker than its pale points so it stays visible
    for k, tone in enumerate(tones):
        members = third == k
        c.scatter(pathology[members], cognition[members], s=5.5, color=tone, alpha=0.9, linewidths=0, zorder=2)
    curves = []
    for k, (curve, tone, ls) in enumerate(zip(v["fit"]["curves"], tones, (":", "--", "-"))):
        grid = np.asarray(curve["observed_pathology_grid"], float)
        fitted = np.asarray(curve["model_estimated_cognition"], float)
        members = third == k
        keep = (grid >= pathology[members].min()) & (grid <= pathology[members].max())
        c.plot(grid[keep], fitted[keep], color="white", ls="-", lw=2.8, zorder=3)
        c.plot(grid[keep], fitted[keep], color=tone if k else low_line, ls=ls, lw=1.7, zorder=4)
        curves.append({"quantile": curve["quantile"], "third": ["low", "middle", "high"][k],
                       "third_pathology_range": [float(pathology[members].min()), float(pathology[members].max())],
                       "n_third": int(members.sum()), "grid_points_drawn": int(keep.sum()),
                       "grid_points_stored": int(len(grid)), "point_grey": tone})
    c.set_xlabel("Global AD pathology")
    c.set_ylabel("Cognition")
    c.text(0.97, 0.04, "n=516", transform=c.transAxes, ha="right")
    S.grid(c)
    B.key(fig, 0.10, 8.05, 3.2, 0.30, [
        Line2D([], [], color=t if k else low_line, ls=ls, lw=1.6, marker="o", markerfacecolor=t,
               markeredgecolor=t, markersize=3.6, label=f"{name} $\\it{{SHISA6}}$")
        for k, (t, ls, name) in enumerate(zip(tones, (":", "--", "-"), ("Low", "Middle", "High")))],
        ncol=3, handlelength=2.0, columnspacing=0.5)

    # D: expression-zeroing cost with each population's detectable drop (VIS-15), long names.
    B.letter(fig, "D", 3.98, 4.62)
    dep = v["dep"]
    rows = []
    for cell, values, mean in zip(dep["cell_order"], dep["values"], dep["means"]):
        rows.append({"cell_type": cell, "values": values, "mean": mean, "detectable_drop": v["detectable"][cell]["plotted"],
                     "detectable": v["detectable"][cell]})
        if cell in v["countmatched"]:
            cm = v["countmatched"][cell]["thinned"]
            rows.append({"cell_type": cell + " (count-matched)", "values": cm["costs"], "mean": cm["mean"],
                         "detectable_drop": cm["detectable"]["plotted"], "detectable": cm["detectable"]})
        if cell == "Splatter":
            for population, arm in v["countmatched"].items():
                cm = arm["sparse_group"]
                rows.append({"cell_type": f"Splatter (in {B.COUNTMATCHED_SHORT[population]} models)",
                             "values": cm["costs"], "mean": cm["mean"],
                             "detectable_drop": cm["detectable"]["plotted"], "detectable": cm["detectable"]})
    dd = S.place(fig, 5.38, 5.00, 1.70, 2.85)
    for i, row in enumerate(rows):
        if row["detectable_drop"] is not None:
            dd.add_patch(Rectangle((0, i - 0.32), row["detectable_drop"], 0.64, facecolor=BAND, edgecolor="none", zorder=1))
        dd.scatter(row["values"], np.full(len(row["values"]), i), s=9, color=REP, linewidths=0, zorder=2)
        dd.plot(row["mean"], i, "|", color=INK, ms=7, mew=1.2, zorder=3)

    def name(cell):
        base, _, note = cell.partition(" (")
        if note.startswith("in "):  # the sparse group's cost inside an arm's models, listed under its row
            return note.rstrip(")")
        return B.relabel(S.short(base)) + (" (" + note if note else "")

    names = [name(r["cell_type"]) for r in rows]
    dd.set_yticks(range(len(rows)), names)
    dd.set_ylim(len(rows) - 0.45, -0.55)
    dd.axvline(0, color=LINE, lw=0.6)
    dd.set_xlim(-0.009, 0.046)
    dd.set_xticks([0, 0.02, 0.04], ["0", "0.02", "0.04"])
    dd.set_xlabel("R² loss when zeroed (+ = reliance)")
    dd.tick_params(axis="y", length=0)
    S.grid(dd, "x")
    B.claim_subject(dd, LABEL, SST)
    B.key(fig, 3.55, 8.40, 3.6, 0.30, [
        Line2D([], [], marker="o", lw=0, color=REP, markersize=3.6, label="Technical run"),
        Line2D([], [], marker="|", lw=0, color=INK, markersize=7, mew=1.2, label="Mean of five runs"),
        Patch(facecolor=BAND, edgecolor="none", label="Detectable drop"),
    ], ncol=3, columnspacing=0.7)
    display = {"A_hes4": v["hes4"], "A_bootstrap": v["hes4_bootstrap"],
               "B_interactions": v["interaction"],
               "B_adjusted_scaling": "adjusted coefficient and robust 95% interval ends from pairs21_original_vs_adjusted.csv multiplied by the stored expression_sd_ddof1 (516 donors) that scales the original coefficients",
               "C_curves": curves, "C_expression_thirds_cuts": cuts, "C_thirds_greys": list(tones),
               "C_third_rule": "numpy.quantile linear at 1/3 and 2/3 over all 516 inputs including the recorded zero; each fitted line drawn over its third's observed pathology range",
               "D_rows": rows, "D_row_labels": names,
               "D_detectable_source": "countmatched/zeroing_summary.json canonical per_population detectable_drop_mean (mean over the five runs of 1.682 x across-fold SD); Table S2 'Detectable R2 drop' is the seed-42 run alone (detectable_drop_seed42, recorded per row)",
               "D_countmatched_hook": v["countmatched"] or "pending",
               "population_labels": {"A_B": [two_line[p] for p in B.POPULATIONS], "D": "long forms as in Figure 5A"}}
    return deliver("figure2", fig, out, B.PANELS["figure2"], display, allowed_text=tuple(G.GENES), hues=("sst_enriched",),
                   extra={"display_number": 3, "family_key": "figure2"})


# --------------------------------------------------------------------------- Figure 4
def collect_donor_intervals(v):
    """Target -> the donor-level 95% interval of Figure 4B, read from the R6 readout.

    The readout must describe the stored estimate the diamond plots: its record of the stored
    paired difference and fold-bootstrap interval equals the stored artifact exactly, and its own
    recomputed per-fold excesses match the stored ones to float32-prediction rounding."""
    targets = B.read_json(DONOR_INTERVALS, DONOR_INTERVALS_SHA256)["targets"]
    intervals = {}
    for key, name in DONOR_INTERVAL_TARGETS.items():
        rec, readout = v[key], targets[name]
        stored = readout["stored"]
        assert stored["paired_difference"] == rec["paired_difference"] and stored["reproduced"] is True
        assert stored["interval_fold_bootstrap"] == rec["interval"]
        assert readout["n_donors"] == 272 and readout["n_runs"] == 4
        assert readout["per_fold_excess"].keys() == rec["per_fold_difference"].keys()
        for fold, value in readout["per_fold_excess"].items():
            assert abs(value - rec["per_fold_difference"][fold]) < 1e-7, (name, fold)
        boot = readout["fold_and_donor_cluster_bootstrap"]
        assert boot["n_draws_finite"] == boot["n_draws"] == 2000
        lo, hi = boot["ci95"]
        assert lo < rec["paired_difference"] < hi
        intervals[key] = {"ci95": [lo, hi], "n_draws": boot["n_draws"], "seed": boot["seed"]}
    return intervals


def figure_antemortem(out: Path):
    v = B.collect_antemortem()
    donor = collect_donor_intervals(v)
    for row, name, old, platform in zip(v["rows"], ASSAY_NAMES, OLD_ASSAY_NAMES, PLATFORMS):
        assert row["platform"] == platform and row["label"] == old
        row["label"] = name
    B.start()
    fig = plt.figure(figsize=(WIDTH, 6.15))
    order, counts = v["order"], v["counts"]
    eligible = [p.bit_count() >= 2 for p in order]
    tones = [INK if e else UNHI for e in eligible]

    B.letter(fig, "A", 0.10, 0.10)
    bar = S.place(fig, 1.80, 0.42, 3.60, 0.62)
    bar.bar(range(len(order)), [counts[p] for p in order], color=tones, width=0.64)
    for i, p in enumerate(order):
        bar.text(i, counts[p] + 5, str(counts[p]), ha="center", va="bottom")
    bar.set_ylim(0, 200)
    bar.set_yticks([0, 100])
    bar.set_ylabel("Donors")
    bar.set_xticks([])
    bar.set_xlim(-0.65, len(order) - 0.35)
    S.grid(bar)
    mat = S.place(fig, 1.80, 1.12, 3.60, 0.86)
    for j, p in enumerate(order):
        ys = [i for i in range(5) if p & (1 << i)]
        mat.scatter([j] * 5, range(5), color=ABSENT, s=16, linewidths=0)
        if ys:
            mat.plot([j, j], [min(ys), max(ys)], color=tones[j], lw=0.9)
            mat.scatter([j] * len(ys), ys, color=tones[j], s=18, linewidths=0, zorder=3)
    mat.set_yticks(range(5), [f"{n} · n={k}" for n, k in zip(ASSAY_NAMES, v["available"])])
    mat.set_ylim(4.55, -0.55)
    mat.set_xlim(-0.65, len(order) - 0.35)
    mat.set_xticks([len(order) - 1], ["None"])
    S.heatmap_frame(mat)
    B.claim_subject(mat, "Serum metabolome", INK)
    B.key(fig, 5.62, 0.62, 1.6, 0.6, [
        Line2D([], [], marker="s", color=INK, lw=0, label="Two or more · n=272"),
        Line2D([], [], marker="s", color=UNHI, lw=0, label="Other patterns"),
    ])

    B.letter(fig, "B", 0.10, 2.50)
    b = S.place(fig, 1.50, 2.85, 1.95, 2.45)
    b_rows = []
    for yy, key, label in [(1, "raw", "Raw cognition"), (0, "adjusted", "Pathology-adjusted")]:
        rec, interval = v[key], donor[key]["ci95"]
        folds = list(rec["per_fold_difference"].values())
        B.interval(b, *interval, yy, lw=1.2)
        b.scatter(folds, [yy] * len(folds), s=11, color=REP, linewidths=0, zorder=3)
        b.plot(rec["paired_difference"], yy, "D", ms=5.4, color=INK, zorder=4)
        b_rows.append({"target": label, "paired_difference": rec["paired_difference"], "interval": interval,
                       "interval_kind": "donor-level 95%: fold-and-donor cluster bootstrap, percentile",
                       "interval_draws": donor[key]["n_draws"], "interval_seed": donor[key]["seed"],
                       "fold_bootstrap_interval_not_drawn": rec["interval"], "fold_means": folds})
    b.set_yticks([1, 0], ["Raw cognition", "Pathology-adjusted\ncognition"])
    b.set_ylim(-0.6, 1.6)
    b.set_xlim(-0.14, 0.62)  # the adjusted target's donor-level interval starts at -0.092
    b.set_xticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    b.axvline(0, color=LINE, lw=0.7)
    b.set_xlabel("Model − control ρ (+ = better)")
    S.grid(b, "x")
    B.key(fig, 0.30, 5.72, 3.3, 0.30, [
        Line2D([], [], marker="D", color=INK, lw=1.2, markersize=4.6, label="Mean and 95% CI"),
        Line2D([], [], marker="o", color=REP, lw=0, markersize=3.6, label="Matched fold mean"),
    ], ncol=2)

    B.letter(fig, "C", 3.70, 2.50)
    c = S.place(fig, 4.90, 2.85, 1.85, 2.45)
    for i, row in enumerate(v["rows"]):
        B.interval(c, *row["fisher_95"], i, lw=1.1)
        c.plot(row["r"], i, "o", ms=5.0, color=INK, zorder=3)
        c.text(1.04, i, f"n={row['n_scoring']}", transform=blended_transform_factory(c.transAxes, c.transData),
               va="center", ha="left")
    c.set_yticks(range(5), [r["label"] for r in v["rows"]])
    c.set_ylim(4.6, -0.6)
    c.set_xlim(-0.38, 0.55)
    c.set_xticks([-0.2, 0, 0.2, 0.4], ["−0.2", "0", "0.2", "0.4"])
    c.axvline(0, color=LINE, lw=0.7)
    c.tick_params(axis="y", length=0)
    c.set_xlabel("Held-out correlation (r)")
    S.grid(c, "x")
    B.claim_subject(c, "Serum metabolome", INK)
    display = {
        "A_availability": {"names": ASSAY_NAMES, "n_by_platform": v["available"], "n_two_or_more": 272,
                           "patterns": [{"code": p, "count": counts[p], "bits": [bool(p & (1 << i)) for i in range(5)],
                                         "two_or_more": e} for p, e in zip(order, eligible)]},
        "B_neural": b_rows, "B_interval_source": str(DONOR_INTERVALS.relative_to(ROOT)), "C_assays": v["rows"],
        "assay_names": dict(zip(PLATFORMS, ASSAY_NAMES)),
    }
    panels = dict(B.PANELS["figure4"])
    panels["B"] += ", with donor-level (fold-and-donor cluster bootstrap) 95% intervals"
    return deliver("figure4", fig, out, panels, display,
                   allowed_text=tuple(str(counts[p]) for p in order), hues=(), extra={"display_number": 4})


# --------------------------------------------------------------------------- Figure 5
def label_proteins(c, proteins):
    """Name all ten serum-supported proteins. Labels are plain text (the overlap gate measures the
    glyphs) and each leader is a separate line from the point's centre, under the marker, to the
    label's near edge."""
    hits = {p["protein"]: p for p in proteins if p["is_exp171_hit"]}
    assert set(hits) == set(FIG5C_LABELS), sorted(hits)
    placed = []
    for name, (x, y, ha) in FIG5C_LABELS.items():
        q = hits[name]
        px, py = q["readability_r"], q["relevance_r"]
        c.text(x, y, name, ha=ha, va="center", zorder=5)
        end = (x - 0.004, y) if ha == "left" else (x, y - 0.017) if y > py else (x, y + 0.017)
        c.plot([px, end[0]], [py, end[1]], color=LINE, lw=0.45, zorder=2, solid_capstyle="butt")
        placed.append({"protein": name, "point": [px, py], "label_xy": [x, y], "label_ha": ha,
                       "readability_q_BH": q["readability_q_BH"]})
    return placed


def figure_correspondence(out: Path):
    import reader_refinement_20261007 as R

    data_root = R.DEFAULT_DATA.resolve()
    manifest_path = B.pin(data_root / "bundle_manifest.json", R.BUNDLE_SHA256)
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest["runtime_shared_modules"].items():
        B.pin(ROOT / relative, expected)
    R.DATA_ROOT, R.MANIFEST, R.PINS = data_root, manifest, {}
    payload = R.read_display(5)
    names = payload["population_names"]
    order = [names.index(n) for n in payload["display_column_order"]]
    gaps = np.asarray(payload["donor_gap_1633"])
    means = np.asarray(payload["means_1633_1714"])
    assert gaps.shape == (136, 31) and means.shape == (2, 31)
    limit = payload["donor_colour_range"][1]
    mlimit = payload["mean_colour_range"][1]
    B.start()
    fig = plt.figure(figsize=(WIDTH, 9.00))

    B.letter(fig, "A", 0.10, 0.10)
    a = S.place(fig, 2.02, 0.67, 3.60, 4.25)
    im = a.imshow(gaps.T, cmap="PuOr_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto",
                  interpolation="none")
    labels = [B.relabel(S.short(names[i]).replace("SST/NPY/NOS1 population", LABEL)) for i in order]
    a.set_xticks([0, 49, 99, 135], [1, 50, 100, 136])
    a.set_yticks(range(31), labels)
    a.set_xlabel("Donor order · n=136")
    a.xaxis.tick_top()
    a.xaxis.set_label_position("top")
    B.claim_subject(a, "Microglia", GLIA)
    cb = donor_cb = fig.colorbar(im, cax=S.place(fig, 2.02, 5.12, 3.60, 0.10), orientation="horizontal")
    cb.set_ticks([-limit, 0, limit])
    cb.set_ticklabels([f"−{limit:.2f}", "0", f"+{limit:.2f}"])
    cb.set_label("Same − other r (+ = same closer)", labelpad=2)
    mm = S.place(fig, 5.85, 0.67, 0.82, 4.25)
    im2 = mm.imshow(means.T, cmap="PuOr_r", norm=TwoSlopeNorm(vmin=-mlimit, vcenter=0, vmax=mlimit), aspect="auto",
                    interpolation="none")
    mm.set_yticks([])
    mm.set_xticks([0, 1], ["1,633", "1,714"])
    mm.xaxis.tick_top()
    mm.xaxis.set_label_position("top")
    mm.set_xlabel("Shared genes")
    for i in range(2):
        for j in range(31):
            mm.text(i, j, "+" if means[i, j] > 0 else "−" if means[i, j] < 0 else "0",
                    color="white" if abs(means[i, j]) > 0.62 * mlimit else INK, ha="center", va="center")
    cb = fig.colorbar(im2, cax=S.place(fig, 5.85, 5.12, 1.20, 0.10), orientation="horizontal")
    cb.set_ticks([-mlimit, 0, mlimit])
    cb.set_ticklabels([f"−{mlimit:.3f}", "0", f"+{mlimit:.3f}"])
    cb.set_label("Mean", labelpad=2)
    for bar in (donor_cb, cb):
        ends = bar.ax.get_xticklabels()
        ends[0].set_horizontalalignment("left")
        ends[-1].set_horizontalalignment("right")

    B.letter(fig, "B", 0.10, 5.96)
    b = S.place(fig, 0.72, 6.18, 1.22, 1.88)
    R.ecdf(b, np.asarray(payload["ECDF_monocyte_gap"]), color=INK, lw=1.2)
    R.ecdf(b, np.asarray(payload["ECDF_brain_gap"]), color=LINE, ls="--", lw=1.2)
    b.axvline(0, c=LINE, lw=0.6)
    b.set_ylim(0, 1.03)
    b.set_xlabel("Same − other r\n(+ = same closer)")
    b.set_ylabel("Donor fraction")
    b.set_xticks([0, 0.2, 0.4], ["0", "0.2", "0.4"])
    S.grid(b)
    B.key(fig, 0.30, 8.62, 2.5, 0.38, [
        Line2D([], [], c=INK, lw=1.2, label="Monocyte–microglia"),
        Line2D([], [], c=LINE, ls="--", lw=1.2, label="Oligodendrocyte–microglia"),
    ])

    # C: 67 proteins; serum-prediction q<0.05 filled ink and all ten named, others open.
    B.letter(fig, "C", 2.62, 5.96)
    proteins = payload["proteins"]
    c = S.place(fig, 2.92, 6.18, 1.95, 1.88)
    for hit in (False, True):
        vv = [p for p in proteins if p["is_exp171_hit"] == hit]
        c.scatter([p["readability_r"] for p in vv], [p["relevance_r"] for p in vv], s=18,
                  facecolor=INK if hit else "white", edgecolor=INK if hit else REP, lw=0.7, zorder=3)
    c.axvline(0, c=LINE, lw=0.6)
    c.axhline(0, c=LINE, lw=0.6)
    c.set_xlim(-0.14, 0.38)
    c.set_ylim(-0.27, 0.37)
    c.set_xticks([0, 0.2], ["0", "0.2"])
    c.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3], ["−0.2", "−0.1", "0", "0.1", "0.2", "0.3"])
    c.set_xlabel("Serum→brain prediction (r)")
    c.set_ylabel("Adjusted cognition (r)")
    S.grid(c)
    for p in proteins:  # every point is inside the view
        assert -0.14 < p["readability_r"] < 0.38 and -0.27 < p["relevance_r"] < 0.37, p["protein"]
    placed = label_proteins(c, proteins)
    B.key(fig, 2.80, 8.62, 2.2, 0.38, [
        Line2D([], [], marker="o", lw=0, color=INK, label="Serum q<0.05"),
        Line2D([], [], marker="o", lw=0, mfc="white", color=REP, label="Other proteins"),
    ])

    B.letter(fig, "D", 5.22, 5.96)
    vv = payload["VGF_observations"]
    dd = S.place(fig, 5.58, 6.18, 1.18, 1.88)
    pts = dd.scatter([p["vgf"] for p in vv], [p["pathology_adjusted_cognition"] for p in vv],
                     c=[p["pathology"] for p in vv], cmap=R.seq(), s=8, edgecolors="#777", linewidth=0.1, alpha=0.8)
    dd.set_xlabel("Brain VGF (log₂)")
    dd.set_ylabel("Adjusted cognition")
    dd.set_xticks([-2, 0, 1], ["−2", "0", "1"])
    dd.text(0.05, 0.95, "n=487", transform=dd.transAxes, va="top")
    S.grid(dd)
    cb = fig.colorbar(pts, cax=S.place(fig, 6.84, 6.18, 0.08, 1.88))
    cb.set_ticks([0, 3])
    cb.set_label("Pathology", labelpad=1)
    PINS.update(R.PINS)
    display = {"A_population_order": payload["display_column_order"], "A_donor_gap_1633": gaps,
               "A_means_1633_1714": means, "A_colour_ranges": [limit, mlimit],
               "A_claim_subject": "Microglia (bold, glia colour)",
               "B_ECDF_monocyte_gap": payload["ECDF_monocyte_gap"], "B_ECDF_brain_gap": payload["ECDF_brain_gap"],
               "C_proteins": proteins, "C_labelled": placed, "D_VGF_observations": vv}
    return deliver("figure5", fig, out, B.PANELS["figure5"], display,
                   allowed_text=("+", "−", "0", *FIG5C_LABELS), hues=("glia",), extra={"display_number": 5})


# --------------------------------------------------------------------------- Figure 6
def collect_reference_partials(bins):
    """Per lag bin, the -global pathology and -age at death endpoint-adjusted partial r (stored)."""
    readouts = B.read_json(REFERENCE_READOUTS, REFERENCE_READOUTS_SHA256)["earlier_cognition"]["bins"]
    assert len(readouts) == len(bins) == 8
    rows = []
    for stored, tissue in zip(readouts, bins):
        # The readout reproduced the stored tissue bin (same donors, folds and partial r).
        assert stored["median_lag"] == tissue["median_lag"] and stored["n_donors"] == tissue["n_donors"]
        assert abs(stored["stored_tissue_partial"] - tissue["partial_r_holding_the_death_composite_fixed"]) < 1e-12
        row = {"years_before_death": stored["years_before_death"], "median_lag": stored["median_lag"],
               "n_donors": stored["n_donors"]}
        for key in ("negative_gpath", "negative_age_at_death"):
            p = stored["predictors"][key]
            row[key] = {"partial_r": p["partial_r_holding_death_composite"], "ci95_fisher_z": p["ci95_fisher_z"],
                        "n_per_fold": p["n_per_fold"]}
        rows.append(row)
    return rows


def figure_time(out: Path):
    from scripts.manuscript.figures import framework_blood_bridge_time_20261006 as F

    F.PINS.clear()
    decline = F.read("outputs/canonical/decline_arm_two_seed_score.json")
    F.track("scripts/resdec_mhe/resilience_ops/score_decline_arm_two_seeds.py")
    F.track("configs/resdec_mhe/cogn_residual/panel_slope_cogn_global.yaml")
    F.track("outputs/canonical/cogn_residual/panel_slope_cogn_global/cache/summary.json")
    split = F.read("outputs/splits_slope468.json")
    obs = []
    for f in range(5):
        z = F.npz(f"outputs/canonical/cogn_residual/panel_slope_cogn_global/p5_seed42/fold{f}/val_predictions_best.npz")
        ids = [str(s) for s in z["subject_ids"]]
        assert set(ids) == set(split["folds"][f]["val"]) and len(ids) == len(set(ids))
        obs.extend({"donor": s, "fold": f, "prediction": float(p), "target": float(t)}
                   for s, p, t in zip(ids, z["predictions"], z["targets"]))
    assert len(obs) == len({r["donor"] for r in obs}) == 468
    brain = F.read("outputs/canonical/brain_signal_in_time.json")
    draw = F.read("outputs/canonical/modalities_snapshot/serum_signal_vs_draw_interval.json")
    F.track("scripts/connection/modalities/serum_signal_vs_draw_interval.py")
    bins = brain["bins"]
    references = collect_reference_partials(bins)
    B.start()
    fig = plt.figure(figsize=(WIDTH, 6.30))

    # A (primary): earlier cognition, endpoint-adjusted tissue correlations and two reference predictors.
    B.letter(fig, "A", 0.10, 0.10)
    pa = S.place(fig, 0.86, 0.45, 3.45, 1.85)
    xx = [r["median_lag"] for r in bins]
    pa.plot(xx, [r["r_prediction_vs_composite_at_this_lag"] for r in bins], marker="o", color=INK, lw=1.1, ms=4)
    yy = np.array([r["partial_r_holding_the_death_composite_fixed"] for r in bins])
    ci = np.array([r["partial_r_interval"]["ci95"] for r in bins])
    pa.errorbar(xx, yy, yerr=np.array([yy - ci[:, 0], ci[:, 1] - yy]), marker="s", mfc="white", color=INK, ls="--",
                lw=1.0, ms=4, capsize=2, zorder=3)
    for key, marker in (("negative_gpath", "D"), ("negative_age_at_death", "^")):
        # Unfilled, so a tissue interval running behind a reference mark stays visible.
        pa.plot(xx, [r[key]["partial_r"] for r in references], marker, ls="none", mfc="none", mec=REP,
                mew=0.9, ms=4.2, zorder=4)
    pa.axhline(0, color=LINE, lw=0.7)
    pa.set_xlim(0, 18)
    pa.invert_xaxis()
    pa.set_ylim(-0.2, 0.82)
    pa.set_xticks([0, 5, 10, 15])
    pa.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8], ["−0.2", "0", "0.2", "0.4", "0.6", "0.8"])
    pa.set_xlabel("Years before death")
    pa.set_ylabel("Correlation")
    S.grid(pa)
    B.key(fig, 0.80, 2.78, 3.6, 0.45, [
        Line2D([], [], marker="o", color=INK, lw=1.1, markersize=4, label="Earlier cognition"),
        Line2D([], [], marker="s", mfc="white", color=INK, ls="--", lw=1.1, markersize=4, label="Endpoint-adjusted"),
        Line2D([], [], marker="D", lw=0, color=REP, mfc="none", mec=REP, mew=0.9, markersize=4.2, label="−Global pathology"),
        Line2D([], [], marker="^", lw=0, color=REP, mfc="none", mec=REP, mew=0.9, markersize=4.2, label="−Age at death"),
    ], ncol=2)

    # B: serum-cognition correlation by draw interval, with Fisher 95% intervals from each third's n.
    B.letter(fig, "B", 4.62, 0.10)
    pb = S.place(fig, 5.22, 0.45, 1.80, 1.85)
    b_rows = []
    for name, block, marker, ls in [
        ("all_intervals", list(draw["by_tercile_for_reading_only"].values()), "o", "-"),
        ("below_10_years", list(draw["terciles_within_a_capped_window"]["under_10y"]["terciles"].values()), "s", "--"),
    ]:
        x = [r["median_interval_y"] for r in block]
        r_ = [r["r"] for r in block]
        intervals = [fisher_interval(r["r"], r["n"]) for r in block]
        for xi, (lo, hi) in zip(x, intervals):
            pb.plot([xi, xi], [lo, hi], color=INK, lw=0.9 if marker == "o" else 0.8,
                    ls="-" if marker == "o" else "--", solid_capstyle="butt", zorder=2)
        pb.plot(x, r_, color=INK, marker=marker, mfc=INK if marker == "o" else "white", ls=ls, lw=1.1, ms=4, zorder=3)
        b_rows.append({"series": name, "median_interval_y": x, "r": r_, "n": [r["n"] for r in block],
                       "fisher_95": intervals})
    assert b_rows[0]["n"] == [147] * 3 and b_rows[1]["n"] == [142] * 3
    pb.set_xlim(1, 7)
    pb.invert_xaxis()  # longer draw-to-death intervals on the left, the time direction of A
    pb.set_ylim(0, 0.65)
    pb.set_yticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    assert all(0 < lo and hi < 0.65 for row in b_rows for lo, hi in row["fisher_95"])
    pb.set_xlabel("Draw-to-death interval (years)")
    pb.set_ylabel("Serum–cognition correlation")
    S.grid(pb)
    B.key(fig, 4.60, 2.78, 2.6, 0.45, [
        Line2D([], [], marker="o", color=INK, lw=1.1, markersize=4, label="All intervals · n=441"),
        Line2D([], [], marker="s", mfc="white", color=INK, ls="--", lw=1.1, markersize=4,
               label="Below 10 years · n=426"),
    ])

    # C and D unchanged from 8 October (b).
    B.letter(fig, "C", 0.10, 3.50)
    target = np.array([r["target"] for r in obs])
    prediction = np.array([r["prediction"] for r in obs])
    xlo, xhi = float(target.min()) - 0.06, float(target.max()) + 0.06
    ylo, yhi = float(prediction.min()) - 0.025, float(prediction.max()) + 0.025
    pc = S.place(fig, 0.90, 4.12, 3.06, 1.70)
    pc.scatter(target, prediction, s=12, color=INK, alpha=0.45, lw=0)
    pc.plot([xlo, xhi], [xlo, xhi], ls="--", color=LINE, lw=0.8)
    pc.set_xlim(xlo, xhi)
    pc.set_ylim(ylo, yhi)
    pc.set_xlabel("Observed change/year (+ = better)")
    pc.set_ylabel("Predicted change/year (+ = better)")
    S.grid(pc)
    x_edges = np.linspace(xlo, xhi, 26)
    y_edges = np.linspace(ylo, yhi, 26)
    hm = S.place(fig, 0.90, 3.84, 3.06, 0.22)
    observed_counts, _, _ = hm.hist(target, bins=x_edges, color=REP)
    hm.set_xlim(xlo, xhi)
    S.bare(hm)
    hp = S.place(fig, 4.02, 4.12, 0.20, 1.70)
    predicted_counts, _, _ = hp.hist(prediction, bins=y_edges, orientation="horizontal", color=REP)
    hp.set_ylim(ylo, yhi)
    S.bare(hp)
    pc.text(0.04, 0.95, "n=468", transform=pc.transAxes, va="top")
    assert int(observed_counts.sum()) == int(predicted_counts.sum()) == 468

    B.letter(fig, "D", 4.62, 3.50)
    ps = []
    for k, (field, label, summary) in enumerate([
        ("per_fold_r2", "Explained variation (R²)", decline["two_seed"]["mean_r2"]),
        ("per_fold_spearman", "Rank agreement (ρ)", decline["two_seed"]["fisher_z_spearman"]),
    ]):
        ax = S.place(fig, 4.95, 3.95 + k * 1.05, 2.05, 0.42)
        vals = [x for seed in decline["per_seed"].values() for x in seed[field]]
        ax.scatter(vals, np.linspace(-0.055, 0.055, len(vals)), s=12, color=REP, linewidths=0, zorder=3)
        ax.scatter(summary, 0, marker="D", s=30, color=INK, zorder=4)
        ax.set_yticks([])
        ax.set_ylim(-0.13, 0.13)
        ax.set_xlim(0, 0.42)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4], ["0", "0.1", "0.2", "0.3", "0.4"])
        ax.set_xlabel(label)
        S.grid(ax, "x")
        ps.append(vals)
    B.key(fig, 4.60, 5.92, 2.6, 0.30, [
        Line2D([], [], marker="D", color=INK, lw=0, markersize=4.6, label="Two-run summary"),
        Line2D([], [], marker="o", color=REP, lw=0, markersize=3.6, label="Fold/run reading"),
    ], ncol=2)
    PINS.update(F.PINS)
    display = {
        "A_tissue_bins": [{k: r[k] for k in ("median_lag", "n_donors", "r_prediction_vs_composite_at_this_lag",
                                              "partial_r_holding_the_death_composite_fixed", "partial_r_interval")}
                          for r in bins],
        "A_reference_partials": references,
        "A_reference_source": "reference_readouts.json earlier_cognition.bins[k].predictors.{negative_gpath,negative_age_at_death}.partial_r_holding_death_composite (no bars drawn)",
        "B_serum_draw_interval": draw, "B_drawn": b_rows,
        "B_interval_rule": "Fisher z: tanh(atanh(r) +/- 1.959964/sqrt(n-3)), r and n per third as stored",
        "AB_x_inverted": [bool(pa.xaxis_inverted()), bool(pb.xaxis_inverted())],
        "C_seed42_observations": obs,
        "C_axes": {"x_limits": [xlo, xhi], "y_limits": [ylo, yhi], "equal_axes": False},
        "C_marginal_histograms": {"x_edges": x_edges, "y_edges": y_edges, "observed_counts": observed_counts.astype(int),
                                  "predicted_counts": predicted_counts.astype(int)},
        "D_historical_decline": decline, "D_fold_run_values": ps,
    }
    return deliver("figure6", fig, out, B.PANELS["figure6"], display, hues=(), extra={"display_number": 6})


# --------------------------------------------------------------------------- Supplementary Figure 1
def supplementary_gene_evidence(out: Path):
    held = capture_b(B.supplementary_gene_evidence, out)
    fig = held["fig"]
    b = axis_by(fig, lambda ax: ax.get_xlabel() == "Standardized β (+ = milder)", "S1B")
    records = held["display"]["B_unpooled_estimates"]
    assert len(records) == 12
    widened = []
    bars = [line for line in b.lines if len(line.get_xdata()) == 2 and line.get_marker() in ("None", "none", "")
            and np.ptp(np.asarray(line.get_ydata(), float)) == 0 and line.get_xdata()[0] != line.get_xdata()[1]]
    assert len(bars) == 12, len(bars)
    for line, row in zip(bars, records):
        beta, se = row["beta"], row["standard_error"]
        x = np.asarray(line.get_xdata(), float)
        assert np.allclose(x, [beta - se, beta + se], atol=1e-12), row  # drawn in record order
        lo, hi = beta - Z975 * se, beta + Z975 * se
        line.set_xdata([lo, hi])
        widened.append({"cohort": row["cohort"], "gene": row["gene"], "cell_type": row["cell_type"],
                        "beta": beta, "standard_error_hc3": se, "robust_95": [lo, hi]})
    b.set_xlim(-0.40, 0.62)
    b.set_xticks([-0.2, 0, 0.2, 0.4, 0.6], ["−0.2", "0", "0.2", "0.4", "0.6"])
    assert all(-0.40 < w["robust_95"][0] and w["robust_95"][1] < 0.62 for w in widened)
    display = dict(held["display"], B_robust_95=widened,
                   B_interval_rule="beta +/- 1.959964 x stored HC3 standard error (was +/- 1 SE)")
    return deliver("supplementary4", fig, out, held["panels"] | {"B": "Unpooled interaction estimates, robust 95% intervals, dictionary cohort colours"},
                   display, **held["kwargs"])


# --------------------------------------------------------------------------- Supplementary Figure 2
def supplementary_identity(out: Path):
    held = capture_b(B.supplementary_identity, out)
    fig = held["fig"]
    heat = axis_by(fig, lambda ax: ax.images and "PLP1" in [t.get_text() for t in ax.get_xticklabels()], "S2D")
    image = heat.images[0]
    seaad = np.asarray(image.get_array(), float)
    stored = held["display"]["D_marker_fractions"]
    assert seaad.shape == (10, 5) and np.array_equal(seaad, np.asarray(stored["values"], float))
    markers = list(stored["markers"])
    assert markers == ["SST", "NPY", "NOS1", "GAD1", "PLP1"]
    component = B.read_json(COMPONENT_MARKERS, COMPONENT_MARKERS_SHA256)["by_component"]
    rosmap_rows, rosmap = [], []
    for key, name in (("dlpfc_only", "DLPFC only"), ("multiregion_only", "Multiregion only"), ("both", "Both sources")):
        block = component[key]
        values, ns = [], set()
        for gene in markers:
            entry = block["target_markers"].get(gene) or block["context_markers"][gene]
            values.append(entry["share_rank_1"])
            ns.add(entry["n"])
        assert len(ns) == 1 and ns == {block["n_donors_scored"]}, (key, ns)
        rosmap_rows.append(values)
        rosmap.append({"component": key, "label": f"{name} · n={block['n_donors_scored']}",
                       "n_carrying_donors": block["n_donors_scored"], "share_rank_1": dict(zip(markers, values))})
    assert [r["n_carrying_donors"] for r in rosmap] == [327, 70, 40]  # panel B's carrying donors
    matrix = np.vstack([np.asarray(rosmap_rows), seaad])
    cmap, norm = image.get_cmap(), image.norm
    image.remove()
    heat.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
    heat.axhline(2.5, color="white", lw=3.0)  # ROSMAP input-source groups above, SEA-AD regions below
    labels = [r["label"] for r in rosmap] + [f"{region} · n={n}" for region, n in
                                             zip(stored["regions"], stored["n_focal_population_input"])]
    heat.set_yticks(range(13), labels)
    heat.set_ylim(12.5, -0.5)
    colourbar = axis_by(fig, lambda ax: ax.get_ylabel() == "Donor fraction" and not ax.lines and not ax.images
                        and ax.get_position().x0 * WIDTH > 6, "S2D colour bar")
    place_inches(fig, heat, 5.02, 4.42, 1.45, 3.00)
    place_inches(fig, colourbar, 6.62, 4.42, 0.10, 3.00)
    display = dict(held["display"], D_rosmap_component_rows=rosmap,
                   D_rosmap_source="splatter_marker_identity_deployed_by_component.json by_component.{dlpfc_only,multiregion_only,both} target/context markers share_rank_1 (identical estimand and code path to the SEA-AD rows)")
    return deliver("supplementary2", fig, out, held["panels"] | {"D": "Marker-rank fractions: three ROSMAP input-source donor groups and ten SEA-AD regions"},
                   display, **held["kwargs"])


# --------------------------------------------------------------------------- Supplementary Figure 3
def supplementary_attribution(out: Path):
    held = capture_b(B.supplementary_attribution, out)
    fig = held["fig"]
    planted = axis_by(fig, lambda ax: ax.get_xlabel().startswith("Mean gene–latent"), "S3A")
    numerals = [t for t in planted.texts if t.get_text().strip() in {"1", "3", "5", "10", "12"}]
    assert len(numerals) == 6, [t.get_text() for t in numerals]
    for t in numerals:
        t.set_color(INK)
    heat = axis_by(fig, lambda ax: bool(ax.images), "S3B heatmap")
    heat.images[0].colorbar.set_label("Contribution (+ raises agreement)", labelpad=3)
    mean = axis_by(fig, lambda ax: ax.get_xlabel().startswith("Mean order"), "S3B summary")
    bar = heat.images[0].colorbar.ax
    width, height = fig.get_size_inches()
    x0, y0, w0, h0 = mean.get_position().bounds
    top = (1 - y0 - h0) * height
    place_inches(fig, mean, x0 * width, top, 1.18, h0 * height)
    bx0, by0, bw0, bh0 = bar.get_position().bounds
    place_inches(fig, bar, x0 * width + 1.18 + 0.22, top, bw0 * width, bh0 * height)
    mean.set_xticks([-0.01, 0, 0.01, 0.02], ["−0.01", "0", "0.01", "0.02"])
    mean.set_xlabel("Regional mean\n(+ raises agreement)")
    kwargs = dict(held["kwargs"])
    display = dict(held["display"], label_changes_20261009={
        "A_rank_numerals": "ink (were the marks' colours)",
        "B_colour_bar": "Contribution (+ raises agreement)",
        "B_summary": "label Regional mean (+ raises agreement); ticks -0.01/0/0.01/0.02; column widened to 1.18 in"})
    return deliver("supplementary3", fig, out, held["panels"], display, **kwargs)


# --------------------------------------------------------------------------- Supplementary Figure 4
def supplementary_inputs(out: Path):
    held = capture_b(B.supplementary_inputs, out)
    fig = held["fig"]
    c = axis_by(fig, lambda ax: [t.get_text() for t in ax.get_yticklabels()] == list(OLD_ASSAY_NAMES), "S4C")
    c.set_yticks(c.get_yticks(), list(ASSAY_NAMES))
    assert held["display"]["C_platforms"] == list(PLATFORMS) or list(held["display"]["C_platforms"]) == list(PLATFORMS)
    display = dict(held["display"], C_assay_names=dict(zip(PLATFORMS, ASSAY_NAMES)))
    return deliver("supplementary8", fig, out, held["panels"], display, **held["kwargs"])


# --------------------------------------------------------------------------- Supplementary Figure 5
def supplementary_myeloid(out: Path):
    held = capture_b(B.supplementary_myeloid, out)
    return deliver("supplementary10", held["fig"], out, held["panels"], held["display"], **held["kwargs"])


# --------------------------------------------------------------------------- Supplementary Figure 6
def supplementary_clinical(out: Path):
    held = capture_b(B.supplementary_clinical, out)
    fig = held["fig"]
    width, height = fig.get_size_inches()

    # B: an ink tick at each condition's mean of the five stored fold R2 values; the key keeps the
    # matched-fold connector and decodes the tick (the squares and diamonds are named by the ticks).
    b = axis_by(fig, lambda ax: ax.get_ylabel() == "Per-fold $R^2$", "S6B")
    fold = {}
    for line in b.lines:
        if line.get_marker() in ("s", "D"):
            xs = np.asarray(line.get_xdata(), float)
            assert len(set(xs.tolist())) == 1 and len(xs) == 5
            fold[int(xs[0])] = np.asarray(line.get_ydata(), float)
    stored = held["display"]["B"]
    assert sorted(fold) == [0, 1]
    means = {k: float(np.mean(v)) for k, v in fold.items()}
    # The drawn folds are the stored per-fold R2 values, and their means the stored mean_of_folds
    # (0.1321 is the scoring-fold-selected tissue predictor's).
    assert np.allclose(fold[0], stored["per_fold"]["r2_cognitive_score"], atol=1e-12)
    assert np.allclose(fold[1], stored["per_fold"]["r2_composite_donor_matched"], atol=1e-12)
    assert abs(means[0] - stored["mean_of_folds"]["cognitive_score"]) < 1e-12
    assert abs(means[1] - stored["mean_of_folds"]["composite_donor_matched"]) < 1e-12
    for k, m in means.items():
        b.plot([k - 0.10, k + 0.10], [m, m], color=INK, lw=1.6, solid_capstyle="butt", zorder=4)
    old_key = axis_by(fig, lambda ax: "Tissue level predictor" in [t.get_text() for t in ax.texts], "S6B key")
    x0, y0, w0, h0 = old_key.get_position().bounds
    fig.delaxes(old_key)
    B.key(fig, x0 * width, (1 - y0 - h0) * height, 3.6, 0.22, [
        Line2D([], [], color="#BBBBBB", lw=0.8, label="Matched fold"),
        Line2D([], [], color=INK, lw=1.6, label="Mean of five folds"),
    ], ncol=2, handlelength=1.6)

    # C: Fisher 95% intervals from each held-out r and its scoring n.
    c = axis_by(fig, lambda ax: ax.get_ylabel() == "Held-out r, adjusted cognition", "S6C")
    two = B.read_json(TWO_STAGE, TWO_STAGE_SHA256)
    arms = ("cognition_alone", "panel_alone", "naive_concat", "two_stage")
    drawn = []
    for line in [ln for ln in c.lines if ln.get_marker() in ("o", "s")]:
        assay = "serum_metabolome" if line.get_marker() == "o" else "srm_brain_panel"
        n = two[assay]["n_heldout"]
        xs, rs = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
        assert np.allclose(rs, [two[assay]["arms"][a]["r"] for a in arms], atol=1e-12)
        for x, r, arm in zip(xs, rs, arms):
            lo, hi = fisher_interval(float(r), n)
            c.plot([x, x], [lo, hi], color=INK, lw=0.9, solid_capstyle="butt", zorder=1)
            drawn.append({"assay": assay, "arm": arm, "x": float(x), "r": float(r), "n_scoring": n,
                          "fisher_95": [lo, hi]})
    assert [two[a]["n_heldout"] for a in ("serum_metabolome", "srm_brain_panel")] == [186, 333]
    assert len(drawn) == 8
    lo = min(d["fisher_95"][0] for d in drawn)
    hi = max(d["fisher_95"][1] for d in drawn)
    c.set_ylim(lo - 0.03, hi + 0.03)
    c.set_yticks([0.2, 0.4, 0.6, 0.8], ["0.2", "0.4", "0.6", "0.8"])
    PINS.update(B.PINS)
    kwargs = dict(held["kwargs"])
    kwargs["allowed_text"] = tuple(t for t in kwargs["allowed_text"]
                                   if t not in ("Earlier cognitive composite", "Tissue level predictor"))
    display = dict(held["display"], B_fold_means=means,
                   B_fold_mean_rule="arithmetic mean of the five stored per-fold R2 values per condition",
                   B_stored=stored, C_intervals=drawn,
                   C_interval_rule="Fisher z: tanh(atanh(r) +/- 1.959964/sqrt(n-3)), n = stored n_heldout")
    return deliver("supplementary7", fig, out, held["panels"], display, **kwargs)


ROUTES = {"figure3": figure_transport, "figure2": figure_neuronal, "figure4": figure_antemortem,
          "figure5": figure_correspondence, "figure6": figure_time,
          "supplementary4": supplementary_gene_evidence, "supplementary2": supplementary_identity,
          "supplementary3": supplementary_attribution, "supplementary8": supplementary_inputs,
          "supplementary10": supplementary_myeloid, "supplementary7": supplementary_clinical}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--route", choices=sorted(ROUTES), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if out == CANONICAL or CANONICAL in out.parents or (ROOT / "docs/manuscript").resolve() in (out, *out.parents):
        raise ValueError("Stage revision plates outside canonical figures and the manuscript folder")
    if set(CAPTIONS) != set(ROUTES):
        raise ValueError("Every staged route needs a draft caption")
    for path in (CAPTIONS_PATH, DICTIONARY_PATH, B.DICTIONARY_PATH, B.__file__, __file__):
        B.pin(path)
    record = ROUTES[args.route](out)
    print(json.dumps({k: record.get(k) for k in ("route", "stem", "caption_words", "minimum_word_font_pt")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
