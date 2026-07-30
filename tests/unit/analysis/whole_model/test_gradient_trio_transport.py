"""Tests for the gradient-trio transport-concordance readout (IG / GradientSHAP / SmoothGrad).

GPU-free, network-free: the driver only reads already-written attribution summary
jsons, so the fixtures are miniature versions of the deployed summary schema laid out
on ``tmp_path`` in the deployed directory structure.

They pin:
  * ``gradient_per_ct_scores`` as a faithful PORT of the P6 consensus score
    (the registry scorer), including the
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
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from scripts.resdec_mhe.whole_model import run_gradient_trio_transport as mod
from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.replication.transport_metrics import spearman
from src.analysis.whole_model import transport_concordance as tc
from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE, stamp_provenance
from src.analysis.whole_model.transport_concordance import (
    align_scores,
    concordance,
    gradient_per_ct_scores,
)

# Twelve units, not a handful: Spearman over a short vector takes so few discrete
# values that two independent arms tie by chance, which would blunt the "the three arms
# are genuinely distinct files" check below.
_REPO_ROOT = Path(__file__).resolve().parents[4]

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
def _summary(
    scores: dict[str, float],
    *,
    cohort: str = "rosmap",
    region: str | None = None,
    input_shuffle: str = INPUT_SHUFFLE_NONE,
) -> dict:
    """A gradient-attribution summary whose P6 per-CT score is exactly ``scores[ct]``.

    The two top genes average to the requested score, so the fixture exercises the
    mean rather than passing a single value straight through. The
    ``cell_types_ranked_by_total_attribution`` block is deliberately RANK-REVERSED
    against the top-gene means, so an adapter that read it would be visible.

    The run-provenance stamps are written by ``stamp_provenance`` itself, the producers'
    own writer, so the fixture cannot drift from the shared artifact schema.
    ``cohort='seaad'`` additionally carries the fold-ensemble block the SEA-AD branch
    writes and the ROSMAP branch does not.
    """
    payload = {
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


def _summary_path(base, method: str, *, shuffle=None):
    subdir, filename = _OBSERVED_RELPATH[method]
    if shuffle is not None:
        subdir = f"{subdir}_shuffle_{shuffle}"
    return base / subdir / filename


def _write_summary(
    base, method: str, scores, *, shuffle=None, cohort="rosmap", region=None
):
    """Write one arm. The ``input_shuffle`` stamp AGREES with the directory by default."""
    path = _summary_path(base, method, shuffle=shuffle)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _summary(
                scores,
                cohort=cohort,
                region=region,
                input_shuffle=INPUT_SHUFFLE_NONE if shuffle is None else shuffle,
            )
        )
    )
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
            _write_summary(
                base,
                method,
                score_fn(region, method, "observed"),
                cohort="seaad",
                region=region,
            )
            for kind in mod.SHUFFLE_KINDS:
                _write_summary(
                    base,
                    method,
                    score_fn(region, method, kind),
                    shuffle=kind,
                    cohort="seaad",
                    region=region,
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
    # The fixtures carry a miniature roster; the deployed default is the real 31.
    args.expected_n_units = len(_CTS)
    return args


def _disk_scores(path) -> dict[str, float]:
    """Independently recomputed P6 scores, read straight off the fixture file."""
    return gradient_per_ct_scores(json.loads(path.read_text()))


def _expect_raise(tmp_path, exc, match, *, regions=("DFC",), methods=("ig",)):
    with pytest.raises(exc, match=match):
        mod.build_summary(
            _args(tmp_path, regions=list(regions), methods=list(methods))
        )


# --------------------------------------------------------------------------- #
# the P6 port
# --------------------------------------------------------------------------- #
def test_gradient_per_ct_scores_averages_top_genes_and_omits_an_empty_ct():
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
    # the DRIVER's own wording, not the library guard's, which would otherwise satisfy
    # this test from inside concordance_with_null
    with pytest.raises(ValueError, match=r"n_perm must be >= 1000"):
        mod.main(args)
    with pytest.raises(ValueError, match=r"n_perm must be >= 1000"):
        mod.build_summary(args)


def test_n_perm_is_rejected_before_any_input_is_read(tmp_path):
    """Fail FAST: with no inputs at all the draw-count guard must still be what fires.

    If the driver relied on the library guard inside ``concordance_with_null`` it would
    have to load every summary first, so this run would die on a missing file instead.
    """
    (tmp_path / "rosmap").mkdir(parents=True)
    args = _args(tmp_path, regions=["DFC"], methods=["ig"], n_perm=999)
    with pytest.raises(ValueError, match=r"n_perm must be >= 1000"):
        mod.build_summary(args)


# --------------------------------------------------------------------------- #
# identity: a file from the wrong cohort must not score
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


def test_a_rosmap_summary_copied_into_a_seaad_floor_directory_raises(tmp_path):
    """The C1 case: a mis-pathed copy would otherwise report input_driven of about 0."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    target = _summary_path(
        tmp_path / "seaad" / "DFC", "ig", shuffle="gene_axis"
    )
    target.write_text(
        _summary_path(tmp_path / "rosmap", "ig", shuffle="gene_axis").read_text()
    )
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    _assert_cohort_guard_fired(excinfo, target)


def test_a_summary_from_another_region_raises(tmp_path):
    """One region's vector scored under another's name makes BOTH regions wrong.

    Same cohort, same arm and the same fold roster on both sides, so this copy is
    invisible to every other guard, and the driver must pass the region its path implies
    through to the loader for the check to exist at all.
    """
    _write_tree(tmp_path, ["ig"], ["DFC", "MTG"], _random_scores)
    target = _summary_path(tmp_path / "seaad" / "DFC", "ig")
    target.write_text(_summary_path(tmp_path / "seaad" / "MTG", "ig").read_text())
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC", "MTG"], methods=["ig"]))
    message = str(excinfo.value)
    assert str(target) in message
    assert "region='MTG'" in message and "region='DFC'" in message


def _restamp_folds(path, folds):
    payload = json.loads(path.read_text())
    payload["n_folds_ensembled"] = len(folds)
    payload["folds_ensembled"] = list(folds)
    path.write_text(json.dumps(payload))


# --------------------------------------------------------------------------- #
# identity: a summary from the wrong ARM must not score
# --------------------------------------------------------------------------- #
def _restamp_arm(path, input_shuffle):
    """Rewrite ONLY the arm stamp, leaving cohort, folds and scores untouched.

    That isolation matters: the cohort guard, the fold-roster guard and the
    equal-floor-arms suspicion all stay satisfied, so the arm check is the only thing
    that can fire and each test fails on its own defect rather than on a neighbour's.
    """
    payload = json.loads(path.read_text())
    payload["input_shuffle"] = input_shuffle
    path.write_text(json.dumps(payload))


@pytest.mark.parametrize(
    ("shuffle", "wrong_stamp"),
    [
        (None, "gene_axis"),
        ("gene_axis", INPUT_SHUFFLE_NONE),
        ("marginal_matched", "gene_axis"),
    ],
)
def test_a_stamp_disagreeing_with_its_directory_raises(tmp_path, shuffle, wrong_stamp):
    """Every arm is matched against the directory that claims it, on both cohorts."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    path = _summary_path(tmp_path / "seaad" / "DFC", "ig", shuffle=shuffle)
    _restamp_arm(path, wrong_stamp)
    expected_arm = INPUT_SHUFFLE_NONE if shuffle is None else shuffle
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    message = str(excinfo.value)
    assert str(path) in message
    assert f"input_shuffle={wrong_stamp!r}" in message
    assert f"{expected_arm!r} arm" in message


def test_a_rosmap_stamp_disagreeing_with_its_directory_raises(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    path = _summary_path(tmp_path / "rosmap", "ig", shuffle="gene_axis")
    _restamp_arm(path, INPUT_SHUFFLE_NONE)
    _expect_raise(tmp_path, mod.CorruptInputError, re.escape(str(path)))


def test_an_observed_summary_copied_into_a_floor_directory_raises(tmp_path):
    """The case that would otherwise report input_driven of 0.0, the 'entirely
    structural' headline, with no raise at all.

    Same cohort and same fold roster on both sides, so neither of those guards can fire
    and the arm stamp is the only thing standing between this copy and a wrong result.
    """
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    for base, cohort in (
        (tmp_path / "rosmap", "rosmap"),
        (tmp_path / "seaad" / "DFC", "seaad"),
    ):
        target = _summary_path(base, "ig", shuffle="gene_axis")
        target.write_text(_summary_path(base, "ig").read_text())
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    message = str(excinfo.value)
    assert f"input_shuffle={INPUT_SHUFFLE_NONE!r}" in message
    assert "'gene_axis' arm" in message


def test_a_gene_axis_summary_copied_into_the_marginal_matched_directory_raises(tmp_path):
    """A crossed copy is an identity error and raises outright.

    Being merely RECORDED as suspicious stays the treatment for the case the stamp
    cannot see (two genuinely distinct arms that happen to tie).
    """
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    for base in (tmp_path / "rosmap", tmp_path / "seaad" / "DFC"):
        source = _summary_path(base, "ig", shuffle="gene_axis")
        _summary_path(base, "ig", shuffle="marginal_matched").write_text(
            source.read_text()
        )
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    message = str(excinfo.value)
    assert "input_shuffle='gene_axis'" in message
    assert "'marginal_matched' arm" in message


def test_a_summary_with_no_arm_stamp_is_rejected_not_read_leniently(tmp_path):
    """A pre-seam artifact cannot have its arm established, so it must fail."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    path = _summary_path(tmp_path / "seaad" / "DFC", "ig")
    payload = json.loads(path.read_text())
    payload.pop("input_shuffle")
    path.write_text(json.dumps(payload))
    _expect_raise(tmp_path, mod.CorruptInputError, "input_shuffle=None")


def _restamp_every_arm(tmp_path, region, method, folds):
    """Restamp ALL of one region's arms, so the cross-input agreement check stays happy.

    That isolates the PER-INPUT roster check: with every arm on the same wrong roster,
    the agreement backstop cannot fire and only the per-input comparison against
    ``--expected-folds`` can catch it.
    """
    for shuffle in (None, *mod.SHUFFLE_KINDS):
        _restamp_folds(
            _summary_path(tmp_path / "seaad" / region, method, shuffle=shuffle), folds
        )


def test_a_one_fold_smoke_artifact_is_rejected(tmp_path):
    """A ``--smoke`` producer run stamps fold_ensembled=True over a SINGLE fold.

    Presence of the stamp alone cannot tell that apart from the real five-fold ensemble,
    and the concordance against a one-fold attribution would look entirely plausible.
    """
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    _restamp_every_arm(tmp_path, "DFC", "ig", [0])
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    message = str(excinfo.value)
    assert "was ensembled over folds" in message, "the PER-INPUT roster check must fire"
    assert str(_summary_path(tmp_path / "seaad" / "DFC", "ig")) in message
    assert "[0]" in message and "[0, 1, 2, 3, 4]" in message


def test_a_resumed_run_missing_one_fold_is_rejected(tmp_path):
    """Same shape as a legal roster, but the IDS are what is checked."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    _restamp_every_arm(tmp_path, "DFC", "ig", [0, 1, 2, 3])
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    message = str(excinfo.value)
    assert "was ensembled over folds" in message, "the PER-INPUT roster check must fire"
    assert "[0, 1, 2, 3]" in message


def test_a_seaad_summary_without_a_fold_roster_is_rejected(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    unrostered = _summary_path(tmp_path / "seaad" / "DFC", "ig")
    payload = json.loads(unrostered.read_text())
    payload.pop("folds_ensembled")
    unrostered.write_text(json.dumps(payload))
    _expect_raise(tmp_path, mod.CorruptInputError, "carries no 'folds_ensembled' roster")


def test_the_observed_fold_roster_is_recorded_in_provenance(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    summary, _ = mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    provenance = summary["provenance"]
    assert provenance["expected_folds"] == [0, 1, 2, 3, 4]
    observed = provenance["folds_ensembled_observed"]
    # one entry per SEA-AD input actually read: observed plus both shuffle arms
    assert len(observed) == 1 + len(mod.SHUFFLE_KINDS)
    assert all(v == [0, 1, 2, 3, 4] for v in observed.values())
    assert str(_summary_path(tmp_path / "seaad" / "DFC", "ig")) in observed


def test_regions_ensembled_over_different_fold_rosters_are_rejected(tmp_path):
    """Two regions on different rosters make the region matrix incomparable."""
    _write_tree(tmp_path, ["ig"], ["DFC", "MTG"], _random_scores)
    for shuffle in (None, *mod.SHUFFLE_KINDS):
        _restamp_folds(
            _summary_path(tmp_path / "seaad" / "MTG", "ig", shuffle=shuffle), [0, 1]
        )
    _expect_raise(
        tmp_path, mod.CorruptInputError, "expects", regions=("DFC", "MTG")
    )


def test_check_fold_agreement_rejects_disagreeing_rosters():
    """The backstop as a unit.

    End to end the per-input ``--expected-folds`` check fires first, so this invariant
    is currently unreachable through ``build_summary``. It is asserted directly because
    it is the property the region matrix depends on, and it is what would still catch a
    future relaxation of the per-input check to a count or a presence test.
    """
    mod.check_fold_agreement({"a": [0, 1, 2, 3, 4], "b": [0, 1, 2, 3, 4]})
    with pytest.raises(mod.CorruptInputError, match="disagree on the fold roster"):
        mod.check_fold_agreement({"a": [0, 1, 2, 3, 4], "b": [0, 1]})


def test_an_unknown_expected_cohort_raises_rather_than_expecting_no_stamp(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    with pytest.raises(ValueError, match="unknown cohort"):
        mod.load_ct_scores(
            _summary_path(tmp_path / "rosmap", "ig"), expected_cohort="ROSMAP"
        )


def test_a_seaad_summary_copied_into_a_rosmap_floor_directory_raises(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    target = _summary_path(tmp_path / "rosmap", "ig", shuffle="marginal_matched")
    target.write_text(
        _summary_path(
            tmp_path / "seaad" / "DFC", "ig", shuffle="marginal_matched"
        ).read_text()
    )
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    _assert_cohort_guard_fired(excinfo, target)


# --------------------------------------------------------------------------- #
# the fill=None pin
# --------------------------------------------------------------------------- #
def _blank_one_cell_type(path):
    payload = json.loads(path.read_text())
    payload["top_genes_per_cell_type"][_CTS[0]] = []
    path.write_text(json.dumps(payload))


def test_an_observed_cell_type_asymmetry_raises_under_the_fill_none_pin(tmp_path):
    """``gradient_per_ct_scores`` drops an empty-top-gene CT, so this is reachable.

    Under ``fill=None`` the unit-set difference is the wiring error it is and raises.
    Were the pin flipped to a fill, the pair would be unioned and a silently wrong rho
    reported instead. The raise must NAME the comparison and both files: this is the
    failure most likely to fire on real data, where a rare cell type in a small region
    yields an empty top-gene list.
    """
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    region_path = _summary_path(tmp_path / "seaad" / "DFC", "ig")
    _blank_one_cell_type(region_path)
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    message = str(excinfo.value)
    assert "identical unit sets" in message
    assert "method='ig'" in message and "region='DFC'" in message
    assert "arm='observed'" in message
    assert str(region_path) in message
    assert str(_summary_path(tmp_path / "rosmap", "ig")) in message


def test_a_floor_cell_type_asymmetry_raises_under_the_fill_none_pin(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    region_path = _summary_path(tmp_path / "seaad" / "DFC", "ig", shuffle="gene_axis")
    _blank_one_cell_type(region_path)
    with pytest.raises(mod.CorruptInputError) as excinfo:
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    message = str(excinfo.value)
    assert "identical unit sets" in message
    assert "arm='gene_axis'" in message
    assert str(region_path) in message
    assert (
        str(_summary_path(tmp_path / "rosmap", "ig", shuffle="gene_axis")) in message
    )


# --------------------------------------------------------------------------- #
# degeneracy
# --------------------------------------------------------------------------- #
def test_an_all_empty_summary_raises_instead_of_reporting_nan(tmp_path):
    """Every top-gene list empty on BOTH sides: 0 units, NaN rho, NaN p_bh.

    Symmetric emptiness passes the fill=None check (the unit sets agree, both empty),
    so only the result-side guard stands between this and a json full of quiet blanks.
    """
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    for base, shuffle in (
        (tmp_path / "rosmap", None),
        (tmp_path / "seaad" / "DFC", None),
    ):
        path = _summary_path(base, "ig", shuffle=shuffle)
        payload = json.loads(path.read_text())
        payload["top_genes_per_cell_type"] = {ct: [] for ct in _CTS}
        path.write_text(json.dumps(payload))
    _expect_raise(tmp_path, mod.DegenerateResultError, "non-finite")


def test_an_empty_family_raises_rather_than_writing_a_complete_looking_file(tmp_path):
    """Producing nothing at all must not read as producing nothing wrong."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    args = _args(tmp_path, regions=["DFC"], methods=["ig"])
    args.regions = []
    with pytest.raises(mod.DegenerateResultError, match="empty family"):
        mod.build_summary(args)


def test_two_identical_floor_arms_are_recorded_as_suspicious(tmp_path):
    """Two floor arms carrying the same scores leave no independent floor.

    Written with each arm CORRECTLY stamped for its own directory, so the arm-identity
    check stays satisfied and this exercises the suspicion rather than the raise. A
    crossed COPY is a different defect and is fatal (see the arm-identity tests); this
    is the residue the stamp cannot see, two genuinely distinct arms that agree exactly.
    """
    same = _random_scores("tied-floor")
    _write_tree(
        tmp_path,
        ["ig"],
        ["DFC"],
        lambda cohort, method, arm: same
        if arm in mod.SHUFFLE_KINDS
        else _random_scores(cohort, method, arm),
    )
    summary, _ = mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    assert len(summary["suspicious"]) == 1
    assert "gene_axis" in summary["suspicious"][0]
    assert "marginal_matched" in summary["suspicious"][0]
    # a clean tree records nothing
    clean = tmp_path / "clean"
    _write_tree(clean, ["ig"], ["DFC"], _random_scores)
    clean_summary, _ = mod.build_summary(_args(clean, regions=["DFC"], methods=["ig"]))
    assert clean_summary["suspicious"] == []


def test_a_truncated_summary_raises_on_the_expected_unit_count(tmp_path):
    """A finite Spearman over the WRONG support is the harder failure to spot."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    dropped = _CTS[0]
    for base, cohort in ((tmp_path / "rosmap", "rosmap"), (tmp_path / "seaad" / "DFC", "seaad")):
        for shuffle in (None, *mod.SHUFFLE_KINDS):
            path = _summary_path(base, "ig", shuffle=shuffle)
            payload = json.loads(path.read_text())
            payload["top_genes_per_cell_type"].pop(dropped)
            path.write_text(json.dumps(payload))
    # the two cohorts still AGREE on their (reduced) unit set, so fill=None is happy
    _expect_raise(tmp_path, mod.DegenerateResultError, r"n_units=11 \(expected 12\)")


@pytest.mark.parametrize("field", ["methods", "regions"])
def test_duplicate_entries_are_rejected(tmp_path, field):
    """A repeat does the work twice and enters the BH family twice."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    args = _args(tmp_path, regions=["DFC"], methods=["ig"])
    setattr(args, field, getattr(args, field) * 2)
    with pytest.raises(ValueError, match=f"--{field} contains duplicate"):
        mod.build_summary(args)


def test_overriding_the_unit_roster_warns(tmp_path, caplog):
    """The flag is an escape hatch that lets a truncated run pass."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    with caplog.at_level("WARNING"):
        mod.main(_args(tmp_path, regions=["DFC"], methods=["ig"]))
    assert any("--expected-n-units" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# the shared-permutation claim the output text makes
# --------------------------------------------------------------------------- #
def test_one_seed_is_reused_so_every_comparison_shares_its_permutation_orders(tmp_path):
    """``_SCORING`` tells the reader the nulls are dependent across regions.

    That is a claim about the BH adjustment's validity, so it is pinned: two regions
    given IDENTICAL observed vectors must return byte-identical null draws.
    """
    shared = _random_scores("shared")
    _write_tree(
        tmp_path,
        ["ig"],
        ["DFC", "MTG"],
        lambda cohort, method, arm: shared
        if (cohort in {"DFC", "MTG"} and arm == "observed")
        else _random_scores(cohort, method, arm),
    )
    _, nulls = mod.build_summary(_args(tmp_path, regions=["DFC", "MTG"], methods=["ig"]))
    np.testing.assert_array_equal(nulls["ig__DFC"], nulls["ig__MTG"])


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
    # every family member has its draws on disk, and nothing else does
    assert set(out["bh_family"]["members"]) == set(nulls.files)

    # BH spans the WHOLE family (methods x regions), not one method at a time
    family_p = [
        out["results"][m]["rosmap_vs_region"][r]["observed"]["p"]
        for m in methods
        for r in regions
    ]
    expected_bh = bh_fdr(np.array(family_p, dtype=float))
    actual_bh = [
        out["results"][m]["rosmap_vs_region"][r]["observed"]["p_bh"]
        for m in methods
        for r in regions
    ]
    np.testing.assert_allclose(actual_bh, expected_bh)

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

            # the null permutes the REGION labels with ROSMAP held fixed, from ONE
            # seed: recomputing it pins the argument order and the seed together
            rng = np.random.default_rng(7)
            expected_null = [
                spearman(a, rng.permutation(b)) for _ in range(1000)
            ]
            np.testing.assert_allclose(nulls[f"{method}__{region}"], expected_null)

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

        # region-invariance matrix over the same observed vectors
        matrix_block = out["results"][method]["region_matrix"]
        assert matrix_block["regions"] == regions
        matrix = np.asarray(matrix_block["matrix"], dtype=float)
        assert matrix.shape == (len(regions), len(regions))
        np.testing.assert_allclose(np.diag(matrix), 1.0)
        np.testing.assert_allclose(matrix, matrix.T)
        first, second = (
            _disk_scores(tmp_path / "seaad" / r / subdir / filename) for r in regions
        )
        _, ma, mb = align_scores(first, second, fill=None)
        assert matrix[0, 1] == pytest.approx(concordance(ma, mb))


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
    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))


def test_a_missing_observed_input_fails_loudly_naming_the_path(tmp_path):
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    missing = tmp_path / "rosmap" / "captum_ig" / "composite_attribution_summary.json"
    missing.unlink()
    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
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
    with pytest.raises(mod.CorruptInputError, match=re.escape(str(broken))):
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["ig"]))


def test_a_schema_invalid_input_fails_loudly_naming_the_path(tmp_path):
    """Valid json, wrong schema. The bare adapter KeyError would name no path at all."""
    _write_tree(tmp_path, ["ig"], ["DFC"], _random_scores)
    wrong_schema = _summary_path(tmp_path / "seaad" / "DFC", "ig", shuffle="gene_axis")
    wrong_schema.write_text(
        json.dumps({"fold_ensembled": True, "cell_types_ranked_by_total_attribution": []})
    )
    _expect_raise(tmp_path, mod.CorruptInputError, re.escape(str(wrong_schema)))


# --------------------------------------------------------------------------- #
# the two real ROSMAP trees: the DEPLOYED G1 reference, and the PILOT's own
# --------------------------------------------------------------------------- #
# The deployed v8 tree, spelled out rather than derived from the driver: it is the G1
# REFERENCE that 20+ committed scripts read, and the pilot must never write into it.
_DEPLOYED_ROSMAP_ROOT = _REPO_ROOT / "outputs/canonical/interpretability"
# Per-cell-type P6 score for each real deployed gradient summary, pinned as
# LITERAL values. Generated from the artifacts and hardcoded on purpose: comparing
# against a second live implementation of the same reduction cannot fail, and the
# only reference that tests the world is the number itself.
_REAL_P6_SCORES: dict[str, dict[str, float]] = {
    "ig": {
        'Amygdala excitatory': 3.6589569062925876e-05,
        'Astrocyte': 0.0001901054076733999,
        'Bergmann glia': 3.906121110048843e-05,
        'CGE interneuron': 0.00012156126438640059,
        'Cerebellar inhibitory': 8.665027024107986e-05,
        'Choroid plexus': 6.658582649833989e-05,
        'Committed oligodendrocyte precursor': 0.00021444781799800694,
        'Deep-layer corticothalamic and 6b': 0.0001620737969642505,
        'Deep-layer intratelencephalic': 0.00014093950754613617,
        'Deep-layer near-projecting': 0.0001739253316191025,
        'Eccentric medium spiny neuron': 1.717361070404877e-05,
        'Ependymal': 7.105705968569964e-05,
        'Fibroblast': 0.0003174955217400566,
        'Hippocampal CA1-3': 0.0001708701383904554,
        'Hippocampal CA4': 2.386154497798998e-05,
        'Hippocampal dentate gyrus': 1.9833019832731226e-05,
        'LAMP5-LHX6 and Chandelier': 0.0001712933019734919,
        'Lower rhombic lip': 1.0717916957219132e-05,
        'MGE interneuron': 0.00011312679926049896,
        'Mammillary body': 1.3794271690130699e-05,
        'Medium spiny neuron': 1.8370751040492904e-05,
        'Microglia': 0.00020190413226373494,
        'Midbrain-derived inhibitory': 3.2012297124310864e-05,
        'Miscellaneous': 0.00027470558416098356,
        'Oligodendrocyte': 0.00018376950843958185,
        'Oligodendrocyte precursor': 0.0001656378011102788,
        'Splatter': 0.0006123598664999008,
        'Thalamic excitatory': 4.333590077294502e-05,
        'Upper rhombic lip': 0.0001675959436397534,
        'Upper-layer intratelencephalic': 0.00011054382674046792,
        'Vascular': 0.00018428745504934341,
    },
    "gradientshap": {
        'Amygdala excitatory': 3.936373705073493e-05,
        'Astrocyte': 0.0001678953299415298,
        'Bergmann glia': 4.258628214302007e-05,
        'CGE interneuron': 0.00011824597750091926,
        'Cerebellar inhibitory': 7.655323628569022e-05,
        'Choroid plexus': 6.2035885930527e-05,
        'Committed oligodendrocyte precursor': 0.00020947232784237712,
        'Deep-layer corticothalamic and 6b': 0.0001549376899492927,
        'Deep-layer intratelencephalic': 0.00013587627530796452,
        'Deep-layer near-projecting': 0.00016469016118207945,
        'Eccentric medium spiny neuron': 2.0237056523910724e-05,
        'Ependymal': 6.71801227144897e-05,
        'Fibroblast': 0.00033956293191295117,
        'Hippocampal CA1-3': 0.00016490817099111156,
        'Hippocampal CA4': 2.6189373129454908e-05,
        'Hippocampal dentate gyrus': 2.33875932826777e-05,
        'LAMP5-LHX6 and Chandelier': 0.00016491941263666377,
        'Lower rhombic lip': 1.5455721550097222e-05,
        'MGE interneuron': 0.00010993105461238883,
        'Mammillary body': 1.5810622444405452e-05,
        'Medium spiny neuron': 1.74273899756372e-05,
        'Microglia': 0.0001852568268077448,
        'Midbrain-derived inhibitory': 2.7661306339723525e-05,
        'Miscellaneous': 0.0002688247096375562,
        'Oligodendrocyte': 0.0001785860417294316,
        'Oligodendrocyte precursor': 0.00014833383465884253,
        'Splatter': 0.0005766359658446163,
        'Thalamic excitatory': 3.805039694270818e-05,
        'Upper rhombic lip': 0.0001417944789864123,
        'Upper-layer intratelencephalic': 0.00010786823680973612,
        'Vascular': 0.0001859887596219778,
    },
    "smoothgrad": {
        'Amygdala excitatory': 3.891471278620884e-05,
        'Astrocyte': 0.00017620051425183193,
        'Bergmann glia': 4.264390252501471e-05,
        'CGE interneuron': 0.00011985741934040561,
        'Cerebellar inhibitory': 8.471159984765109e-05,
        'Choroid plexus': 6.351247437123675e-05,
        'Committed oligodendrocyte precursor': 0.00021453477180330082,
        'Deep-layer corticothalamic and 6b': 0.00015747938203276136,
        'Deep-layer intratelencephalic': 0.00014083500907872805,
        'Deep-layer near-projecting': 0.00016850745800184086,
        'Eccentric medium spiny neuron': 2.214650376117788e-05,
        'Ependymal': 6.803788324759808e-05,
        'Fibroblast': 0.0003014616656582803,
        'Hippocampal CA1-3': 0.00018229194247396663,
        'Hippocampal CA4': 2.7685160603141412e-05,
        'Hippocampal dentate gyrus': 2.3058726437739096e-05,
        'LAMP5-LHX6 and Chandelier': 0.0001646490639541298,
        'Lower rhombic lip': 1.5061610192788066e-05,
        'MGE interneuron': 0.00011136581539176404,
        'Mammillary body': 1.800747155357385e-05,
        'Medium spiny neuron': 2.0837181036768015e-05,
        'Microglia': 0.00019437555514741688,
        'Midbrain-derived inhibitory': 3.1746497297717726e-05,
        'Miscellaneous': 0.0002744500883272849,
        'Oligodendrocyte': 0.00018018756876699626,
        'Oligodendrocyte precursor': 0.0001521304529160261,
        'Splatter': 0.000572437298251316,
        'Thalamic excitatory': 4.385487707622815e-05,
        'Upper rhombic lip': 0.00015367289539426566,
        'Upper-layer intratelencephalic': 0.00010827696343767456,
        'Vascular': 0.00018047395395115017,
    },
}


_DEPLOYED_ROSMAP_PATHS = {
    method: mod.summary_path(_DEPLOYED_ROSMAP_ROOT, method) for method in mod.METHODS
}
# Where the pilot's OWN ROSMAP arm lands. Absent until the pilot has run.
_PILOT_ROSMAP_PATHS = {
    method: mod.summary_path(mod.ROSMAP_ROOT_DEFAULT, method) for method in mod.METHODS
}


def test_the_pilot_rosmap_root_is_not_the_deployed_tree():
    """Overwriting the deployed tree would destroy the G1 reference silently.

    ``run_fidelity_anchor.py``, the supplementary-table builders, the figure scripts and
    the consensus builder all read it, so a pilot root that resolved inside it would
    change the inputs of analyses already published without any error being raised.
    """
    deployed_dirs = {p.parent.resolve() for p in _DEPLOYED_ROSMAP_PATHS.values()}
    for path in _PILOT_ROSMAP_PATHS.values():
        assert path.parent.resolve() not in deployed_dirs
    # nor may the driver's own OUTPUT land there
    assert mod.OUT_DEFAULT.resolve() not in deployed_dirs
    assert mod.ROSMAP_ROOT_DEFAULT.resolve() != _DEPLOYED_ROSMAP_ROOT.resolve()


@pytest.mark.skipif(
    not all(p.is_file() for p in _DEPLOYED_ROSMAP_PATHS.values()),
    reason="deployed ROSMAP gradient summaries not present in this checkout",
)
@pytest.mark.parametrize("method", sorted(_DEPLOYED_ROSMAP_PATHS))
def test_the_real_committed_rosmap_summary_scores_31_finite_cell_types(method):
    """The only case in the file that touches a real full-roster attribution vector.

    Reads the DEPLOYED tree, which is legitimate here: this exercises the P6 adapter on
    real data and needs no provenance stamp.
    """
    payload = json.loads(_DEPLOYED_ROSMAP_PATHS[method].read_text())
    scores = gradient_per_ct_scores(payload)
    assert len(scores) == mod.EXPECTED_N_UNITS == 31
    assert all(np.isfinite(v) for v in scores.values())
    assert scores == _REAL_P6_SCORES[method]


@pytest.mark.skipif(
    not all(p.is_file() for p in _PILOT_ROSMAP_PATHS.values()),
    reason="the pilot's ROSMAP arm has not been produced yet",
)
@pytest.mark.parametrize("method", sorted(_PILOT_ROSMAP_PATHS))
def test_the_loader_agrees_with_the_real_summary_own_arm_stamp(method):
    """Pins the loader against what is actually on disk in the PILOT's own tree.

    Accepts a correctly stamped observed arm and rejects anything else, so it stays
    correct whether the pilot has run yet or not, and never quietly loosens the guard to
    accommodate an artifact that predates the provenance seam.
    """
    path = _PILOT_ROSMAP_PATHS[method]
    stamp = json.loads(path.read_text()).get("input_shuffle")
    if stamp == INPUT_SHUFFLE_NONE:
        loaded = mod.load_ct_scores(path, expected_cohort="rosmap")
        assert len(loaded.scores) == mod.EXPECTED_N_UNITS
        # ROSMAP folds PARTITION the cohort, so there is no ensemble roster
        assert loaded.folds_ensembled is None
    else:
        with pytest.raises(mod.CorruptInputError, match=re.escape(str(path))):
            mod.load_ct_scores(path, expected_cohort="rosmap")
