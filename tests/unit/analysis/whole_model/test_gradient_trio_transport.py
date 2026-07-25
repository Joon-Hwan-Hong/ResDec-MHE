"""Tests for the gradient-trio transport-concordance readout (IG / GradientSHAP / SmoothGrad).

GPU-free, network-free: the driver only reads already-written attribution summary
jsons, so the fixtures are miniature versions of the deployed summary schema laid out
on ``tmp_path`` in the deployed directory structure.

They pin:
  * ``gradient_per_ct_scores`` as a faithful PORT of the P6 consensus score
    (``make_consensus_heatmap_figure._ct_score_from_captum``), including the
    empty-top-gene-list cell type that the source SKIPS rather than scoring 0,
  * that the adapter reads the top-gene means and NOT the summary's other per-CT
    statistic ``cell_types_ranked_by_total_attribution.total_abs_attribution``
    (a sum over the whole panel, a different quantity),
  * the deployed path derivation for the observed arm and for both shuffle arms,
  * ``input_driven`` wired FLOOR-vs-FLOOR (ROSMAP floor vs region floor), on a fixture
    where the floor-vs-floor and observed-vs-floor compositions give different numbers,
  * the P12 ``n_perm >= 1000`` guard,
  * one END-TO-END run through the driver's own loader on an on-disk fixture,
  * a missing or malformed input FAILING LOUDLY with the offending path named.
"""
from __future__ import annotations

import json
import zlib

import numpy as np
import pytest

from scripts.resdec_mhe.interpretability.make_consensus_heatmap_figure import (
    _ct_score_from_captum as _p6_reference,
)
from scripts.resdec_mhe.whole_model import run_gradient_trio_transport as mod
from src.analysis.whole_model import transport_concordance as tc
from src.analysis.whole_model.transport_concordance import (
    align_scores,
    concordance,
    gradient_per_ct_scores,
)

# Twelve units, not a handful: Spearman over a short vector takes so few discrete
# values that two independent arms tie by chance, which would blunt the "the three arms
# are genuinely distinct files" check below.
_CTS = [
    "Astrocyte",
    "Bergmann glia",
    "CGE interneuron",
    "Committed oligodendrocyte precursor",
    "Deep-layer corticothalamic",
    "Endothelial",
    "MGE interneuron",
    "Microglia",
    "Oligodendrocyte",
    "Oligodendrocyte precursor",
    "Upper-layer intratelencephalic",
    "Vascular leptomeningeal",
]

# The deployed layout, spelled out LITERALLY here rather than resolved through the
# driver's own helper: a fixture written via the helper under test would mirror a
# path-derivation bug instead of exposing it.
_OBSERVED_RELPATH = {
    "ig": ("captum_ig", "composite_attribution_summary.json"),
    "gradientshap": ("captum_robustness", "gradientshap_attribution_summary.json"),
    "smoothgrad": ("captum_robustness", "smoothgrad_attribution_summary.json"),
}


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _summary(scores: dict[str, float]) -> dict:
    """A gradient-attribution summary whose P6 per-CT score is exactly ``scores[ct]``.

    The two top genes average to the requested score, so the fixture exercises the
    mean rather than passing a single value straight through. The
    ``cell_types_ranked_by_total_attribution`` block is deliberately RANK-REVERSED
    against the top-gene means, so an adapter that read it would be visible.
    """
    return {
        "n_subjects": 4,
        "n_cell_types": len(scores),
        "n_genes": 2,
        "top_genes_per_cell_type": {
            ct: [
                {"gene": "G1", "mean_abs_attribution": 1.5 * float(s)},
                {"gene": "G2", "mean_abs_attribution": 0.5 * float(s)},
            ]
            for ct, s in scores.items()
        },
        "cell_types_ranked_by_total_attribution": [
            {"cell_type": ct, "total_abs_attribution": -float(s)}
            for ct, s in scores.items()
        ],
    }


def _write_summary(base, method: str, scores: dict[str, float], *, shuffle=None):
    subdir, filename = _OBSERVED_RELPATH[method]
    if shuffle is not None:
        subdir = f"{subdir}_shuffle_{shuffle}"
    path = base / subdir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_summary(scores)))
    return path


def _write_tree(tmp_path, methods, regions, score_fn):
    """Lay out ROSMAP + every region, observed + both shuffle arms, for ``methods``."""
    ros = tmp_path / "rosmap"
    for method in methods:
        _write_summary(ros, method, score_fn("rosmap", method, "observed"))
        for kind in mod.SHUFFLE_KINDS:
            _write_summary(ros, method, score_fn("rosmap", method, kind), shuffle=kind)
    for region in regions:
        base = tmp_path / "seaad" / region
        for method in methods:
            _write_summary(base, method, score_fn(region, method, "observed"))
            for kind in mod.SHUFFLE_KINDS:
                _write_summary(
                    base, method, score_fn(region, method, kind), shuffle=kind
                )


def _random_scores(*parts) -> dict[str, float]:
    """Process-independent seeded per-CT scores (hash() is salted per process)."""
    rng = np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))
    return dict(zip(_CTS, rng.random(len(_CTS)).tolist()))


def _args(tmp_path, *, regions=("DFC", "MTG"), methods=None, n_perm=1000, seed=7):
    args = mod.build_parser().parse_args([])
    args.rosmap_root = tmp_path / "rosmap"
    args.seaad_root = tmp_path / "seaad"
    args.out_dir = tmp_path / "out"
    args.regions = list(regions)
    args.methods = list(methods) if methods is not None else list(mod.METHODS)
    args.n_perm = n_perm
    args.seed = seed
    return args


def _disk_scores(path) -> dict[str, float]:
    """Independently recomputed P6 scores, read straight off the fixture file."""
    return gradient_per_ct_scores(json.loads(path.read_text()))


# --------------------------------------------------------------------------- #
# the P6 port
# --------------------------------------------------------------------------- #
def test_gradient_per_ct_scores_matches_the_p6_reference_including_an_empty_ct():
    summary = {
        "top_genes_per_cell_type": {
            "Astrocyte": [
                {"gene": "A1", "mean_abs_attribution": 0.4},
                {"gene": "A2", "mean_abs_attribution": 0.2},
            ],
            "Microglia": [{"gene": "M1", "mean_abs_attribution": 0.9}],
            "Splatter": [],
        }
    }
    ours = gradient_per_ct_scores(summary)
    assert ours == _p6_reference(summary)
    assert ours == {"Astrocyte": pytest.approx(0.3), "Microglia": pytest.approx(0.9)}
    # a CT with an empty top-gene list is ABSENT, not scored 0 (as in the source)
    assert "Splatter" not in ours


def test_gradient_per_ct_scores_does_not_read_total_abs_attribution():
    summary = {
        "top_genes_per_cell_type": {
            "Astrocyte": [{"gene": "A", "mean_abs_attribution": 0.1}],
            "Microglia": [{"gene": "M", "mean_abs_attribution": 0.9}],
        },
        # rank-REVERSED against the top-gene means, and on a different scale
        "cell_types_ranked_by_total_attribution": [
            {"cell_type": "Astrocyte", "total_abs_attribution": 99.0},
            {"cell_type": "Microglia", "total_abs_attribution": 1.0},
        ],
    }
    scores = gradient_per_ct_scores(summary)
    assert scores == {"Astrocyte": pytest.approx(0.1), "Microglia": pytest.approx(0.9)}
    assert scores["Astrocyte"] < scores["Microglia"]


def test_gradient_per_ct_scores_is_exported():
    assert "gradient_per_ct_scores" in tc.__all__


def test_gradient_per_ct_scores_requires_the_top_gene_block():
    with pytest.raises(KeyError, match="top_genes_per_cell_type"):
        gradient_per_ct_scores({"cell_types_ranked_by_total_attribution": []})


# --------------------------------------------------------------------------- #
# path derivation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", sorted(_OBSERVED_RELPATH))
def test_summary_path_matches_the_deployed_layout(tmp_path, method):
    subdir, filename = _OBSERVED_RELPATH[method]
    assert mod.summary_path(tmp_path, method) == tmp_path / subdir / filename
    for kind in mod.SHUFFLE_KINDS:
        assert (
            mod.summary_path(tmp_path, method, kind)
            == tmp_path / f"{subdir}_shuffle_{kind}" / filename
        )


# --------------------------------------------------------------------------- #
# input_driven is wired FLOOR-vs-FLOOR
# --------------------------------------------------------------------------- #
def test_input_driven_is_floor_versus_floor_not_observed_versus_floor(tmp_path):
    """The two compositions give DIFFERENT numbers here, and the floor-vs-floor one wins.

    ROSMAP observed is the exact reversal of the region's observed (rho = -1). The
    gene_axis floors AGREE (floor-vs-floor = +1) while ROSMAP-observed-vs-region-floor
    is -1; the marginal_matched arm is built to swap those two, so a wrong arm is
    caught as well as a wrong composition.
    """
    ranks = [float(i) for i in range(1, len(_CTS) + 1)]
    ascending = dict(zip(_CTS, ranks))
    descending = dict(zip(_CTS, reversed(ranks)))
    table = {
        ("rosmap", "observed"): descending,
        ("rosmap", "gene_axis"): ascending,
        ("rosmap", "marginal_matched"): ascending,
        ("DFC", "observed"): ascending,
        ("DFC", "gene_axis"): ascending,
        ("DFC", "marginal_matched"): descending,
    }
    _write_tree(
        tmp_path, ["ig"], ["DFC"], lambda cohort, method, arm: table[(cohort, arm)]
    )

    summary, _ = mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    block = summary["results"]["ig"]["rosmap_vs_region"]["DFC"]

    assert block["observed"]["spearman"] == pytest.approx(-1.0)

    gene_axis = block["floor"]["gene_axis"]
    assert gene_axis["floor_concordance"]["spearman"] == pytest.approx(1.0)
    assert gene_axis["input_driven_concordance"] == pytest.approx(-2.0)

    marginal = block["floor"]["marginal_matched"]
    assert marginal["floor_concordance"]["spearman"] == pytest.approx(-1.0)
    assert marginal["input_driven_concordance"] == pytest.approx(0.0)

    # The observed-vs-floor composition would have produced 0.0 and -2.0 instead,
    # i.e. exactly the two values swapped between the arms.
    assert gene_axis["input_driven_concordance"] != pytest.approx(0.0)
    assert marginal["input_driven_concordance"] != pytest.approx(-2.0)


# --------------------------------------------------------------------------- #
# P12 draw count
# --------------------------------------------------------------------------- #
def test_n_perm_below_1000_is_rejected(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    args = _args(tmp_path, regions=["DFC"], methods=["ig"], n_perm=999)
    with pytest.raises(ValueError, match="n_perm"):
        mod.main(args)
    with pytest.raises(ValueError, match="n_perm"):
        mod.build_summary(args)


# --------------------------------------------------------------------------- #
# end to end through the driver's own loader
# --------------------------------------------------------------------------- #
def test_end_to_end_on_the_deployed_directory_layout(tmp_path):
    methods = list(mod.METHODS)
    regions = ["DFC", "MTG"]
    _write_tree(tmp_path, methods, regions, _random_scores)

    args = _args(tmp_path, regions=regions, methods=methods)
    assert mod.main(args) == 0

    out = json.loads((tmp_path / "out" / "gradient_trio_transport.json").read_text())
    assert out["methods"] == methods
    assert out["regions"] == regions
    assert out["shuffle_kinds"] == list(mod.SHUFFLE_KINDS)

    # the BH family is NAMED and its size is recorded explicitly
    assert out["bh_family"]["size"] == len(methods) * len(regions)
    assert out["bh_family"]["name"]
    assert len(out["bh_family"]["members"]) == len(methods) * len(regions)

    nulls = np.load(tmp_path / "out" / "gradient_trio_transport_nulls.npz")

    for method in methods:
        subdir, filename = _OBSERVED_RELPATH[method]
        ros_obs = _disk_scores(tmp_path / "rosmap" / subdir / filename)
        ros_floor = {
            kind: _disk_scores(
                tmp_path / "rosmap" / f"{subdir}_shuffle_{kind}" / filename
            )
            for kind in mod.SHUFFLE_KINDS
        }
        for region in regions:
            base = tmp_path / "seaad" / region
            reg_obs = _disk_scores(base / subdir / filename)
            block = out["results"][method]["rosmap_vs_region"][region]

            _, a, b = align_scores(ros_obs, reg_obs, fill=None)
            expected_obs = concordance(a, b)
            assert block["observed"]["spearman"] == pytest.approx(expected_obs)
            assert block["observed"]["n_units"] == len(_CTS)
            assert block["observed"]["n_perm"] == 1000
            assert 0.0 < block["observed"]["p"] <= 1.0
            assert np.isfinite(block["observed"]["p_bh"])
            assert nulls[f"{method}__{region}"].shape == (1000,)

            for kind in mod.SHUFFLE_KINDS:
                reg_floor = _disk_scores(base / f"{subdir}_shuffle_{kind}" / filename)
                _, fa, fb = align_scores(ros_floor[kind], reg_floor, fill=None)
                expected_floor = concordance(fa, fb)
                arm = block["floor"][kind]
                assert arm["floor_concordance"]["spearman"] == pytest.approx(
                    expected_floor
                )
                assert arm["input_driven_concordance"] == pytest.approx(
                    expected_obs - expected_floor
                )

            # the three arms are genuinely distinct files: a shuffle path that
            # collapsed onto the observed one (or onto the other arm) would tie these
            floors = [
                block["floor"][kind]["floor_concordance"]["spearman"]
                for kind in mod.SHUFFLE_KINDS
            ]
            assert floors[0] != pytest.approx(floors[1])
            for value in floors:
                assert value != pytest.approx(block["observed"]["spearman"])


# --------------------------------------------------------------------------- #
# fail loudly
# --------------------------------------------------------------------------- #
def test_a_missing_shuffle_arm_fails_loudly_naming_the_path(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    missing = (
        tmp_path
        / "seaad"
        / "DFC"
        / "captum_ig_shuffle_marginal_matched"
        / "composite_attribution_summary.json"
    )
    missing.unlink()
    with pytest.raises(FileNotFoundError, match=str(missing)):
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))


def test_a_missing_observed_input_fails_loudly_naming_the_path(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    missing = tmp_path / "rosmap" / "captum_ig" / "composite_attribution_summary.json"
    missing.unlink()
    with pytest.raises(FileNotFoundError, match=str(missing)):
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))


def test_a_malformed_input_fails_loudly_naming_the_path(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    broken = (
        tmp_path
        / "seaad"
        / "DFC"
        / "captum_ig_shuffle_gene_axis"
        / "composite_attribution_summary.json"
    )
    broken.write_text('{"top_genes_per_cell_type": {')
    with pytest.raises(mod.CorruptInputError, match=str(broken)):
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
