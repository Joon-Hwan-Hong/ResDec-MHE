"""Tests for the attention-family transport readout (AttnLRP / GMAR / the three GAF arms).

GPU-free, network-free: the driver only reads already-written attribution summary
jsons, so the fixtures are miniature versions of the deployed summary schema laid out
on ``tmp_path`` in the deployed directory structure.

They pin:
  * ``attention_per_ct_scores`` as a faithful RESTATEMENT of the consensus score
    (the registry scorer), reading
    ``mean_importance`` and not the block's truncated rank lists,
  * that all five readouts are five BLOCKS of ONE file per arm, so a block key is what
    tells them apart and a missing block fails with the path named,
  * that this family writes its OWN file under its OWN BH family name, so the gradient
    trio's already-reported ``p_bh`` values cannot move,
  * the deployed path derivation for the observed arm and for both shuffle arms,
  * the identity guards this driver inherits: a summary from the wrong ARM, from the
    wrong COHORT, or ensembled over a partial fold roster all raise with the path named,
  * one END-TO-END run through the driver's own loader on an on-disk fixture.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from scripts.resdec_mhe.whole_model import run_attention_family_transport as mod
from scripts.resdec_mhe.whole_model import run_gradient_trio_transport as trio_mod
from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.replication.transport_metrics import spearman
from src.analysis.whole_model import transport_concordance as tc
from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE, stamp_provenance
from src.analysis.whole_model.transport_concordance import (
    align_scores,
    attention_per_ct_scores,
    concordance,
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
# path-derivation bug instead of exposing it. All five readouts share ONE file.
_ARM_SUBDIR = "attention_attribution"
_SUMMARY_FILENAME = "attention_attribution_summary.json"
_READOUTS = ("attnlrp", "gmar", "gaf_af", "gaf_agf", "gaf_gf")


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _block(scores: dict[str, float]) -> dict:
    """One readout block whose per-CT score is exactly ``scores[ct]``.

    ``top_1_cell_type`` and ``top_k_cell_types`` are deliberately INCONSISTENT with the
    ranking implied by ``mean_importance``, so a scorer that read them would be visible.
    """
    return {
        "rank_by_mean_importance": [
            {"cell_type": ct, "mean_importance": float(s)} for ct, s in scores.items()
        ],
        "top_1_cell_type": sorted(scores)[0],
        "top_k_cell_types": sorted(scores)[:3],
    }


def _summary(
    scores_by_readout: dict[str, dict[str, float]],
    *,
    cohort: str = "rosmap",
    region: str | None = None,
    input_shuffle: str = INPUT_SHUFFLE_NONE,
) -> dict:
    """An attention-attribution summary carrying all five readouts, as the producer writes it.

    The run-provenance stamps are written by ``stamp_provenance`` itself, the producer's
    own writer, so the fixture cannot drift from the shared artifact schema.
    ``cohort='seaad'`` additionally carries the fold-ensemble block the SEA-AD branch
    writes and the ROSMAP branch does not.
    """
    payload: dict = {readout: _block(s) for readout, s in scores_by_readout.items()}
    payload["n_subjects"] = 4
    payload["n_cell_types"] = len(_CTS)
    payload["n_folds"] = 5
    stamp_provenance(
        payload,
        cohort=cohort,
        region=region,
        smoke=False,
        estimand="signed_mean_then_abs",
        input_shuffle=input_shuffle,
        shuffle_seed_rule=(
            None
            if input_shuffle == INPUT_SHUFFLE_NONE
            else "np.random.default_rng(fold_index) per shuffle (P-floor)"
        ),
    )
    if cohort == "seaad":
        payload["fold_ensembled"] = True
        payload["n_folds_ensembled"] = 5
        payload["folds_ensembled"] = [0, 1, 2, 3, 4]
    return payload


def _summary_path(base, *, shuffle=None):
    subdir = _ARM_SUBDIR if shuffle is None else f"{_ARM_SUBDIR}_shuffle_{shuffle}"
    return base / subdir / _SUMMARY_FILENAME


def _write_summary(base, scores_by_readout, *, shuffle=None, cohort="rosmap", region=None):
    """Write one arm. The ``input_shuffle`` stamp AGREES with the directory by default."""
    path = _summary_path(base, shuffle=shuffle)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _summary(
                scores_by_readout,
                cohort=cohort,
                region=region,
                input_shuffle=INPUT_SHUFFLE_NONE if shuffle is None else shuffle,
            )
        )
    )
    return path


def _random_scores(*parts) -> dict[str, float]:
    """Process-independent seeded per-CT scores (hash() is salted per process)."""
    rng = np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))
    return dict(zip(_CTS, rng.random(len(_CTS)).tolist()))


def _write_tree(tmp_path, regions, score_fn, readouts=_READOUTS):
    """Lay out ROSMAP + every region, observed + both shuffle arms, all readouts."""

    def blocks(cohort, arm):
        return {r: score_fn(cohort, r, arm) for r in readouts}

    ros = tmp_path / "rosmap"
    _write_summary(ros, blocks("rosmap", "observed"))
    for kind in mod.SHUFFLE_KINDS:
        _write_summary(ros, blocks("rosmap", kind), shuffle=kind)
    for region in regions:
        base = tmp_path / "seaad" / region
        _write_summary(base, blocks(region, "observed"), cohort="seaad", region=region)
        for kind in mod.SHUFFLE_KINDS:
            _write_summary(
                base, blocks(region, kind), shuffle=kind, cohort="seaad", region=region
            )


def _args(tmp_path, *, regions=("DFC", "MTG"), methods=None, n_perm=1000, seed=7):
    args = mod.build_parser().parse_args([])
    args.rosmap_root = tmp_path / "rosmap"
    args.seaad_root = tmp_path / "seaad"
    args.out_dir = tmp_path / "out"
    args.regions = list(regions)
    args.methods = list(methods) if methods is not None else list(mod.METHODS)
    args.n_perm = n_perm
    args.seed = seed
    # The fixtures carry a miniature roster; the deployed default is the real 31.
    args.expected_n_units = len(_CTS)
    return args


def _disk_scores(path, readout) -> dict[str, float]:
    """Independently recomputed per-CT scores, read straight off the fixture file."""
    return attention_per_ct_scores(json.loads(path.read_text())[readout])


def _expect_raise(tmp_path, exc, match, *, regions=("DFC",), methods=("attnlrp",)):
    with pytest.raises(exc, match=match):
        mod.build_summary(_args(tmp_path, regions=list(regions), methods=list(methods)))


# --------------------------------------------------------------------------- #
# the consensus score restatement
# --------------------------------------------------------------------------- #
def test_attention_per_ct_scores_reads_the_readout_block():
    block = {
        "rank_by_mean_importance": [
            {"cell_type": "Splatter", "mean_importance": 0.5},
            {"cell_type": "Astrocyte", "mean_importance": 0.25},
        ]
    }
    assert attention_per_ct_scores(block) == {"Splatter": 0.5, "Astrocyte": 0.25}


def test_attention_per_ct_scores_reads_mean_importance_and_nothing_else():
    """Pinned against the INPUT rather than against a second implementation of the
    same reduction: the scorer must return exactly the mean_importance values it was
    given, keyed by cell type, so a scorer reading another field fails here."""
    scores = _random_scores("reference")
    block = _block(scores)
    expected = {
        item["cell_type"]: item["mean_importance"]
        for item in block["rank_by_mean_importance"]
    }
    assert attention_per_ct_scores(block) == expected
    assert len(expected) == len(block["rank_by_mean_importance"])


def test_attention_per_ct_scores_does_not_read_the_truncated_rank_lists():
    """``top_1_cell_type``/``top_k_cell_types`` are a different, truncated statistic."""
    block = {
        "rank_by_mean_importance": [
            {"cell_type": "Astrocyte", "mean_importance": 0.1},
            {"cell_type": "Microglia", "mean_importance": 0.9},
        ],
        # names the LOW-scoring cell type as the top one, and omits the high one
        "top_1_cell_type": "Astrocyte",
        "top_k_cell_types": ["Astrocyte"],
    }
    scores = attention_per_ct_scores(block)
    assert scores == {"Astrocyte": pytest.approx(0.1), "Microglia": pytest.approx(0.9)}
    assert scores["Astrocyte"] < scores["Microglia"]


def test_attention_per_ct_scores_requires_the_rank_block():
    with pytest.raises(KeyError, match="rank_by_mean_importance"):
        attention_per_ct_scores({"top_1_cell_type": "Astrocyte"})


def test_attention_per_ct_scores_is_exported():
    assert "attention_per_ct_scores" in tc.__all__


# --------------------------------------------------------------------------- #
# the family is FIVE readouts of ONE file, in its OWN output
# --------------------------------------------------------------------------- #
def test_the_five_readouts_are_blocks_of_one_file(tmp_path):
    assert sorted(mod.METHODS) == sorted(_READOUTS)
    resolved = {mod.summary_path(tmp_path, readout) for readout in mod.METHODS}
    assert resolved == {tmp_path / _ARM_SUBDIR / _SUMMARY_FILENAME}
    assert {mod.METHODS[r].block for r in mod.METHODS} == set(_READOUTS)


def test_the_deployed_family_is_fifty_comparisons():
    assert len(mod.METHODS) * len(mod.REGIONS) == 50


def test_summary_path_matches_the_deployed_layout(tmp_path):
    for readout in mod.METHODS:
        assert mod.summary_path(tmp_path, readout) == (
            tmp_path / _ARM_SUBDIR / _SUMMARY_FILENAME
        )
        for kind in mod.SHUFFLE_KINDS:
            assert mod.summary_path(tmp_path, readout, kind) == (
                tmp_path / f"{_ARM_SUBDIR}_shuffle_{kind}" / _SUMMARY_FILENAME
            )


def test_this_family_does_not_share_the_gradient_trio_file_or_bh_family():
    """Folding the two together would retroactively move 30 already-reported p_bh."""
    assert mod.SPEC.name != trio_mod.SPEC.name
    assert mod.BH_FAMILY != trio_mod.BH_FAMILY
    assert mod.OUT_DEFAULT.resolve() != trio_mod.OUT_DEFAULT.resolve()
    assert mod.ROSMAP_ROOT_DEFAULT.resolve() != trio_mod.ROSMAP_ROOT_DEFAULT.resolve()


def test_the_rosmap_root_is_not_the_deployed_attention_tree():
    """The deployed summary is the G1 reference and several published readers' input."""
    deployed = (
        Path(__file__).resolve().parents[4]
        / "outputs/canonical/interpretability/attention_attribution"
    )
    assert mod.summary_path(mod.ROSMAP_ROOT_DEFAULT, "attnlrp").parent != deployed
    assert mod.OUT_DEFAULT.resolve() != deployed.resolve()


def test_the_scoring_text_discloses_the_shared_shuffled_draw():
    assert "identical shuffled input draw" in mod.SPEC.scoring
    assert "positive dependence" in mod.SPEC.scoring


# --------------------------------------------------------------------------- #
# a missing or mis-pathed block
# --------------------------------------------------------------------------- #
def test_a_summary_missing_a_readout_block_fails_loudly_naming_the_path(tmp_path):
    """A file from a producer that emitted fewer readouts is a truncated input."""
    _write_tree(tmp_path, ["DFC"], _random_scores)
    path = _summary_path(tmp_path / "seaad" / "DFC", shuffle="gene_axis")
    payload = json.loads(path.read_text())
    payload.pop("gaf_gf")
    path.write_text(json.dumps(payload))
    _expect_raise(
        tmp_path, mod.CorruptInputError, re.escape(str(path)), methods=("gaf_gf",)
    )


def test_load_ct_scores_rejects_an_unknown_readout(tmp_path):
    _write_tree(tmp_path, ["DFC"], _random_scores)
    with pytest.raises(KeyError, match="unknown readout"):
        mod.load_ct_scores(
            _summary_path(tmp_path / "rosmap"), "attn_lrp", expected_cohort="rosmap"
        )


def test_each_readout_is_scored_from_its_own_block(tmp_path):
    """One file, five vectors: reading the wrong block would tie two readouts."""
    _write_tree(tmp_path, ["DFC"], _random_scores)
    path = _summary_path(tmp_path / "rosmap")
    loaded = {
        readout: mod.load_ct_scores(path, readout, expected_cohort="rosmap").scores
        for readout in mod.METHODS
    }
    for readout in mod.METHODS:
        assert loaded[readout] == _disk_scores(path, readout)
    ordered = list(mod.METHODS)
    for i, first in enumerate(ordered):
        for second in ordered[i + 1 :]:
            assert loaded[first] != loaded[second]


# --------------------------------------------------------------------------- #
# identity: the ARM guard
# --------------------------------------------------------------------------- #
def test_an_observed_summary_copied_into_a_floor_directory_raises(tmp_path):
    """The case that would otherwise report input_driven of 0.0, the 'entirely
    structural' headline, with no raise at all.

    Same cohort and same fold roster on both sides, so neither of those guards can fire
    and the arm stamp is the only thing standing between this copy and a wrong result.
    """
    _write_tree(tmp_path, ["DFC"], _random_scores)
    for base in (tmp_path / "rosmap", tmp_path / "seaad" / "DFC"):
        _summary_path(base, shuffle="gene_axis").write_text(
            _summary_path(base).read_text()
        )
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))
    message = str(excinfo.value)
    assert f"input_shuffle={INPUT_SHUFFLE_NONE!r}" in message
    assert "'gene_axis' arm" in message


def test_a_summary_with_no_arm_stamp_is_rejected_not_read_leniently(tmp_path):
    """A pre-seam artifact cannot have its arm established, so it must fail."""
    _write_tree(tmp_path, ["DFC"], _random_scores)
    path = _summary_path(tmp_path / "seaad" / "DFC")
    payload = json.loads(path.read_text())
    payload.pop("input_shuffle")
    path.write_text(json.dumps(payload))
    _expect_raise(tmp_path, mod.CorruptInputError, "input_shuffle=None")


def test_a_gene_axis_summary_copied_into_the_marginal_matched_directory_raises(tmp_path):
    _write_tree(tmp_path, ["DFC"], _random_scores)
    for base in (tmp_path / "rosmap", tmp_path / "seaad" / "DFC"):
        _summary_path(base, shuffle="marginal_matched").write_text(
            _summary_path(base, shuffle="gene_axis").read_text()
        )
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))
    message = str(excinfo.value)
    assert "input_shuffle='gene_axis'" in message
    assert "'marginal_matched' arm" in message


# --------------------------------------------------------------------------- #
# identity: the COHORT guard
# --------------------------------------------------------------------------- #
def _assert_cohort_guard_fired(excinfo, target):
    """The COHORT guard must be what fired, not a neighbour.

    The copies below are taken from the SAME arm as their destination, so the arm stamp
    agrees and the arm guard cannot fire. Asserting on the ``fold_ensembled`` wording
    keeps it that way: a copy taken from another arm would satisfy a path-only
    assertion while the arm guard did all the work.
    """
    message = str(excinfo.value)
    assert str(target) in message
    assert "'fold_ensembled' stamp" in message


def test_a_rosmap_summary_copied_into_a_seaad_directory_raises(tmp_path):
    _write_tree(tmp_path, ["DFC"], _random_scores)
    target = _summary_path(tmp_path / "seaad" / "DFC", shuffle="gene_axis")
    target.write_text(_summary_path(tmp_path / "rosmap", shuffle="gene_axis").read_text())
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))
    _assert_cohort_guard_fired(excinfo, target)


def test_a_seaad_summary_copied_into_a_rosmap_directory_raises(tmp_path):
    _write_tree(tmp_path, ["DFC"], _random_scores)
    target = _summary_path(tmp_path / "rosmap", shuffle="marginal_matched")
    target.write_text(
        _summary_path(tmp_path / "seaad" / "DFC", shuffle="marginal_matched").read_text()
    )
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))
    _assert_cohort_guard_fired(excinfo, target)


# --------------------------------------------------------------------------- #
# identity: the REGION
# --------------------------------------------------------------------------- #
def _assert_region_guard_fired(excinfo, target):
    """The REGION guard must be what fired, not a neighbour.

    Every fixture below leaves the cohort, the arm and the fold roster AGREEING with the
    destination, so those three guards cannot fire and only the region check can. The
    assertion is on the region wording for the same reason.
    """
    message = str(excinfo.value)
    assert str(target) in message
    assert "region=" in message


def test_a_summary_from_another_region_raises(tmp_path):
    """One region's vector scored under another's name makes BOTH regions wrong.

    Same cohort, same arm and the same fold roster on both sides, so this copy is
    invisible to every other guard while every number it touches, including a whole row
    and column of the region matrix, would be wrong and look reasonable.
    """
    _write_tree(tmp_path, ["DFC", "MTG"], _random_scores)
    target = _summary_path(tmp_path / "seaad" / "DFC")
    target.write_text(_summary_path(tmp_path / "seaad" / "MTG").read_text())
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC", "MTG"], methods=["attnlrp"]))
    _assert_region_guard_fired(excinfo, target)
    assert "'MTG'" in str(excinfo.value) and "'DFC'" in str(excinfo.value)


def test_a_floor_arm_from_another_region_raises(tmp_path):
    """The floor arms are checked on the same axis as the observed one."""
    _write_tree(tmp_path, ["DFC", "MTG"], _random_scores)
    target = _summary_path(tmp_path / "seaad" / "MTG", shuffle="gene_axis")
    target.write_text(
        _summary_path(tmp_path / "seaad" / "DFC", shuffle="gene_axis").read_text()
    )
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC", "MTG"], methods=["attnlrp"]))
    _assert_region_guard_fired(excinfo, target)


def test_a_rosmap_summary_carrying_a_region_raises(tmp_path):
    """``stamp_provenance`` forces region=None off the seaad path, so a region is a lie."""
    _write_tree(tmp_path, ["DFC"], _random_scores)
    target = _summary_path(tmp_path / "rosmap")
    payload = json.loads(target.read_text())
    payload["region"] = "DFC"
    target.write_text(json.dumps(payload))
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))
    _assert_region_guard_fired(excinfo, target)


def test_a_summary_with_no_region_stamp_is_rejected_not_read_leniently(tmp_path):
    """A payload without the stamp cannot have its region established at all."""
    _write_tree(tmp_path, ["DFC"], _random_scores)
    target = _summary_path(tmp_path / "seaad" / "DFC", shuffle="marginal_matched")
    payload = json.loads(target.read_text())
    payload.pop("region")
    target.write_text(json.dumps(payload))
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))
    message = str(excinfo.value)
    assert str(target) in message
    assert "no 'region' stamp" in message


# --------------------------------------------------------------------------- #
# identity: the fold ROSTER
# --------------------------------------------------------------------------- #
def _restamp_every_arm(tmp_path, region, folds):
    """Restamp ALL of one region's arms, so the cross-input agreement check stays happy.

    That isolates the PER-INPUT roster check: with every arm on the same wrong roster,
    the agreement backstop cannot fire and only the per-input comparison against
    ``--expected-folds`` can catch it.
    """
    for shuffle in (None, *mod.SHUFFLE_KINDS):
        path = _summary_path(tmp_path / "seaad" / region, shuffle=shuffle)
        payload = json.loads(path.read_text())
        payload["n_folds_ensembled"] = len(folds)
        payload["folds_ensembled"] = list(folds)
        path.write_text(json.dumps(payload))


@pytest.mark.parametrize("folds", [[0], [0, 1, 2, 3]])
def test_a_partial_fold_roster_is_rejected(tmp_path, folds):
    """A one-fold --smoke artifact and a resumed run that lost a fold both raise."""
    _write_tree(tmp_path, ["DFC"], _random_scores)
    _restamp_every_arm(tmp_path, "DFC", folds)
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))
    message = str(excinfo.value)
    assert "was ensembled over folds" in message, "the PER-INPUT roster check must fire"
    assert str(_summary_path(tmp_path / "seaad" / "DFC")) in message
    assert f"{folds}" in message and "[0, 1, 2, 3, 4]" in message


# --------------------------------------------------------------------------- #
# the fill=None pin
# --------------------------------------------------------------------------- #
def test_a_cell_type_asymmetry_raises_under_the_fill_none_pin(tmp_path):
    """A region that ranked one fewer cell type is a wiring error, not an absence."""
    _write_tree(tmp_path, ["DFC"], _random_scores)
    region_path = _summary_path(tmp_path / "seaad" / "DFC")
    payload = json.loads(region_path.read_text())
    payload["attnlrp"]["rank_by_mean_importance"].pop()
    region_path.write_text(json.dumps(payload))
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))
    message = str(excinfo.value)
    assert "identical unit sets" in message
    assert "method='attnlrp'" in message and "region='DFC'" in message
    assert "arm='observed'" in message
    assert str(region_path) in message


# --------------------------------------------------------------------------- #
# fail loudly
# --------------------------------------------------------------------------- #
def test_a_missing_shuffle_arm_fails_loudly_naming_the_path(tmp_path):
    _write_tree(tmp_path, ["DFC"], _random_scores)
    missing = _summary_path(tmp_path / "seaad" / "DFC", shuffle="marginal_matched")
    missing.unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))


def test_a_malformed_input_fails_loudly_naming_the_path(tmp_path):
    _write_tree(tmp_path, ["DFC"], _random_scores)
    broken = _summary_path(tmp_path / "seaad" / "DFC", shuffle="gene_axis")
    broken.write_text('{"attnlrp": {')
    with pytest.raises(mod.CorruptInputError, match=re.escape(str(broken))):
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["attnlrp"]))


def test_n_perm_below_1000_is_rejected(tmp_path):
    _write_tree(tmp_path, ["DFC"], _random_scores)
    args = _args(tmp_path, regions=["DFC"], methods=["attnlrp"], n_perm=999)
    with pytest.raises(ValueError, match=r"n_perm must be >= 1000"):
        mod.main(args)
    with pytest.raises(ValueError, match=r"n_perm must be >= 1000"):
        mod.build_summary(args)


def test_an_all_degenerate_comparison_raises_instead_of_reporting_nan(tmp_path):
    """A constant score vector on both sides gives a NaN Spearman and a NaN p_bh."""
    flat = {ct: 1.0 for ct in _CTS}
    _write_tree(tmp_path, ["DFC"], lambda cohort, readout, arm: flat)
    _expect_raise(tmp_path, mod.DegenerateResultError, "non-finite")


def test_an_empty_family_raises_rather_than_writing_a_complete_looking_file(tmp_path):
    _write_tree(tmp_path, ["DFC"], _random_scores)
    args = _args(tmp_path, regions=["DFC"], methods=["attnlrp"])
    args.regions = []
    with pytest.raises(mod.DegenerateResultError, match="empty family"):
        mod.build_summary(args)


# --------------------------------------------------------------------------- #
# end to end through the driver's own loader
# --------------------------------------------------------------------------- #
def test_end_to_end_on_the_deployed_directory_layout(tmp_path):
    readouts = list(mod.METHODS)
    regions = ["DFC", "MTG"]
    _write_tree(tmp_path, regions, _random_scores)

    args = _args(tmp_path, regions=regions)
    assert mod.main(args) == 0

    out_json = tmp_path / "out" / "attention_family_transport.json"
    out_npz = tmp_path / "out" / "attention_family_transport_nulls.npz"
    # its OWN file, not the gradient trio's
    assert not (tmp_path / "out" / "gradient_trio_transport.json").exists()
    out = json.loads(out_json.read_text())
    assert out["methods"] == readouts
    assert out["regions"] == regions
    assert out["shuffle_kinds"] == list(mod.SHUFFLE_KINDS)

    assert out["bh_family"]["name"] == "attention_family_observed_rosmap_vs_region"
    assert out["bh_family"]["size"] == len(readouts) * len(regions)
    assert len(out["bh_family"]["members"]) == len(readouts) * len(regions)

    nulls = np.load(out_npz)
    assert set(out["bh_family"]["members"]) == set(nulls.files)

    # BH spans the WHOLE family (readouts x regions), not one readout at a time
    family_p = [
        out["results"][m]["rosmap_vs_region"][r]["observed"]["p"]
        for m in readouts
        for r in regions
    ]
    expected_bh = bh_fdr(np.array(family_p, dtype=float))
    actual_bh = [
        out["results"][m]["rosmap_vs_region"][r]["observed"]["p_bh"]
        for m in readouts
        for r in regions
    ]
    np.testing.assert_allclose(actual_bh, expected_bh)

    for readout in readouts:
        ros_obs = _disk_scores(_summary_path(tmp_path / "rosmap"), readout)
        ros_floor = {
            kind: _disk_scores(
                _summary_path(tmp_path / "rosmap", shuffle=kind), readout
            )
            for kind in mod.SHUFFLE_KINDS
        }
        for region in regions:
            base = tmp_path / "seaad" / region
            reg_obs = _disk_scores(_summary_path(base), readout)
            block = out["results"][readout]["rosmap_vs_region"][region]

            _, a, b = align_scores(ros_obs, reg_obs, fill=None)
            expected_obs = concordance(a, b)
            assert block["observed"]["spearman"] == pytest.approx(expected_obs)
            assert block["observed"]["n_units"] == len(_CTS)
            assert block["observed"]["n_perm"] == 1000
            assert 0.0 < block["observed"]["p"] <= 1.0
            assert np.isfinite(block["observed"]["p_bh"])
            assert nulls[f"{readout}__{region}"].shape == (1000,)

            # the null permutes the REGION labels with ROSMAP held fixed, from ONE
            # seed: recomputing it pins the argument order and the seed together
            rng = np.random.default_rng(7)
            expected_null = [spearman(a, rng.permutation(b)) for _ in range(1000)]
            np.testing.assert_allclose(nulls[f"{readout}__{region}"], expected_null)

            region_floors = {
                kind: _disk_scores(_summary_path(base, shuffle=kind), readout)
                for kind in mod.SHUFFLE_KINDS
            }
            # the three arms are genuinely distinct files: a shuffle path that
            # collapsed onto the observed directory (or onto the other arm) would feed
            # the same score vector twice. Checked on the VECTORS rather than on their
            # Spearman, which takes few enough discrete values over a short roster that
            # two distinct arms can tie by chance.
            assert list(region_floors.values())[0] != list(region_floors.values())[1]
            for kind, vec in region_floors.items():
                assert vec != reg_obs
                assert ros_floor[kind] != ros_obs

            for kind in mod.SHUFFLE_KINDS:
                reg_floor = region_floors[kind]
                _, fa, fb = align_scores(ros_floor[kind], reg_floor, fill=None)
                expected_floor = concordance(fa, fb)
                arm = block["floor"][kind]
                assert arm["floor_concordance"]["spearman"] == pytest.approx(
                    expected_floor
                )
                # FLOOR-vs-FLOOR, never observed-vs-floor
                assert arm["input_driven_concordance"] == pytest.approx(
                    expected_obs - expected_floor
                )

        matrix_block = out["results"][readout]["region_matrix"]
        assert matrix_block["regions"] == regions
        matrix = np.asarray(matrix_block["matrix"], dtype=float)
        assert matrix.shape == (len(regions), len(regions))
        np.testing.assert_allclose(np.diag(matrix), 1.0)
        np.testing.assert_allclose(matrix, matrix.T)

    # every SEA-AD input read is recorded with the roster it reported: ONE file per arm
    observed_folds = out["provenance"]["folds_ensembled_observed"]
    assert len(observed_folds) == len(regions) * (1 + len(mod.SHUFFLE_KINDS))
    assert all(v == [0, 1, 2, 3, 4] for v in observed_folds.values())
