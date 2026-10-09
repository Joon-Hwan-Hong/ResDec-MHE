"""Display semantics and observation preservation for the reviewed plate changes."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap, to_rgba

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript/figures"))
import reader_refinement_20261007 as reader
import six_figure_support_20261006 as support
import biological_story_views as story
import build_portfolio as builder


def test_unavailable_q_and_weak_q_remain_distinct_with_contrasting_outlines(monkeypatch):
    captured = {}
    monkeypatch.setattr(support, "finish", lambda fig, *args: captured.update(fig=fig))
    support.S.start()
    support.gene_methods()
    fig = captured["fig"]
    try:
        axis = fig.axes[0]
        values = np.array(support.DISPLAY["six_support_S1"]["q_values"], dtype=float)
        original = json.loads((ROOT / "outputs/canonical/manuscript_figures/framework_display/"
                               "source_contracts/supplementary4_source_contract.json").read_text())
        np.testing.assert_array_equal(values, np.asarray(original["display_data"]["six_support_S1"]
                                                        ["q_values"], dtype=float))
        crosses = [t for t in axis.texts if t.get_text() == "×"]
        assert len(crosses) == 1 and crosses[0].get_position() == (3, 4)
        assert np.isnan(values[4, 3])
        assert values[0, 0] == 0.1891781732519173
        assert not any(t.get_position() == (0, 0) for t in crosses)
        patches = {tuple(np.rint(np.array(p.get_xy()) + .43).astype(int)): p
                   for p in axis.patches}
        assert patches[(1, 1)].get_edgecolor() == to_rgba("black")
        assert patches[(0, 11)].get_edgecolor() == to_rgba("white")
        assert support.contrasting_ink([0, 0, 0]) == "white"
        assert support.contrasting_ink([1, 1, 1]) == "black"
    finally:
        plt.close(fig)


def test_s3_focal_labels_survive_draw_and_raw_source_key_is_retained(monkeypatch):
    captured = {}
    monkeypatch.setattr(story, "B", builder)
    monkeypatch.setattr(story, "finish", lambda fig, *args, **kwargs:
                        captured.update(fig=fig))
    support.S.start()
    story.attribution_support()
    fig = captured["fig"]
    try:
        fig.canvas.draw()
        visible = [t.get_text() for axis in fig.axes for t in support.S.drawn_texts(axis)]
        visible += [t.get_text() for axis in fig.axes if axis.get_legend()
                    for t in axis.get_legend().get_texts()]
        assert "Focal mapped group" in visible
        assert not any("SST/NPY" in text or "SST/NPY/NOS1" in text for text in visible)
        assert "Splatter" in story.DISPLAY["attribution_support_display"]["values"]["regional_rows"]
    finally:
        plt.close(fig)


def test_figure5_transposes_every_observation_and_labels_actual_protein_coordinates(monkeypatch):
    bundle = ROOT / "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007"
    payload = json.loads((bundle / "figure5.data.json").read_text())
    captured = {}
    monkeypatch.setattr(reader, "read_display", lambda _: payload)
    monkeypatch.setattr(reader, "seq", lambda: ListedColormap(np.loadtxt(bundle / "lajolla.txt")))
    monkeypatch.setattr(reader, "finish", lambda fig, stem, caption, data, purpose:
                        captured.update(fig=fig, data=data))
    reader.start()
    reader.render5()
    fig = captured["fig"]
    try:
        assert captured["data"] == payload
        a, mm = [axis for axis in fig.axes if axis.images]
        np.testing.assert_array_equal(a.images[0].get_array(),
                                      np.asarray(payload["donor_gap_1633"]).T)
        np.testing.assert_array_equal(mm.images[0].get_array(),
                                      np.asarray(payload["means_1633_1714"]).T)
        assert [a.images[0].norm.vmin, a.images[0].norm.vmax] == payload["donor_colour_range"]
        assert [mm.images[0].norm.vmin, mm.images[0].norm.vmax] == payload["mean_colour_range"]
        assert len(a.get_yticklabels()) == 31
        assert all(t.get_rotation() == 0 for t in a.get_yticklabels())
        assert "Focal mapped group" in [t.get_text() for t in a.get_yticklabels()]
        protein_axis = next(axis for axis in fig.axes if axis.get_xlabel() == "Serum→brain prediction (r)")
        assert sum(len(c.get_offsets()) for c in protein_axis.collections) == 67
        annotations = {t.get_text(): t for t in protein_axis.texts}
        assert set(annotations) == {"VGF", "SYT12", "SYN1", "SYT1", "SV2B"}
        for name, annotation in annotations.items():
            row = next(r for r in payload["proteins"] if r["protein"] == name)
            assert annotation.xy == (row["readability_r"], row["relevance_r"])
        vgf_axis = next(axis for axis in fig.axes if axis.get_xlabel() == "Brain VGF (log₂)")
        np.testing.assert_array_equal(vgf_axis.collections[0].get_offsets(),
                                      [[r["vgf"], r["pathology_adjusted_cognition"]]
                                       for r in payload["VGF_observations"]])
        assert len(vgf_axis.collections[0].get_offsets()) == 487
        assert {t.get_text() for legend in fig.legends for t in legend.get_texts()} >= {
            "Monocyte–microglia", "Oligodendrocyte–microglia"}
    finally:
        plt.close(fig)
