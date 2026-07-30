"""Tests for the label-based transport-concordance readout (Wasserstein / CMI / LOCO).

GPU-free, network-free: the driver only reads already-written per-cell-type summary
jsons, so the fixtures are miniature versions of the deployed schema laid out on
``tmp_path`` in the deployed directory structure.

They pin:
  * each scorer against the consensus AUTHORITY it is a restatement of, on payloads where
    the fields it must NOT read rank differently from the one it must,
  * that the family reports NO ``floor_concordance`` and NO ``input_driven``, which is
    what separates a label-based method (label-permutation null) from a
    prediction-attributing one (structural floor),
  * the per-cohort path asymmetry, which no single shared subdirectory can express,
  * the per-method identity guards, including the LOCO branch whose ROSMAP artifact
    carries no stamps and is checked for the ABSENCE of the other cohort's,
  * the donor-overlap block reported beside the region matrix,
  * a missing, mis-pathed or malformed input FAILING LOUDLY with the offending path named.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from scripts.resdec_mhe.whole_model import run_label_based_transport as mod
from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.whole_model import transport_concordance as tc
from src.analysis.whole_model.inputs import INPUT_SHUFFLE_NONE, stamp_provenance
from src.analysis.whole_model.transport_concordance import (
    cmi_per_ct_scores,
    loco_per_ct_scores,
    wasserstein_per_ct_scores,
)
from src.analysis.whole_model.transport_driver import (
    COHORT_STAMP_EXPLICIT,
    MethodSpec,
    StampPolicy,
    load_ct_scores,
    method_scorer,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]

# Twelve units, not a handful: Spearman over a short vector takes so few discrete values
# that two independent vectors tie by chance.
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
# path-derivation bug instead of exposing it. Each entry is
# (ROSMAP relpath, SEA-AD relpath template, filename).
_RELPATHS = {
    "wasserstein": (
        "whole_model/consensus_refresh/rosmap/distributional_resilience",
        "interpretability/{region}/distributional_resilience",
        "wasserstein_per_celltype_pseudobulk.json",
    ),
    "cmi": (
        "whole_model/consensus_refresh/rosmap",
        "interpretability/{region}",
        "conditional_mi_per_celltype_raw_max.json",
    ),
    "loco": (
        "loco_zero_out",
        "whole_model/loco/{region}",
        "loco_per_celltype.json",
    ),
}

# The field each method's per-CT score is built from, and the sign it carries.
_SCORED_FIELD = {
    "wasserstein": ("wasserstein_per_gene_mean", 1.0),
    "cmi": ("conditional_mi_given_pathology", 1.0),
    "loco": ("delta_r2_vs_canonical", -1.0),
}

_STAMPED_ARM = ("wasserstein", "cmi")


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _records(method: str, scores: dict[str, float]) -> list[dict]:
    """``per_cell_type`` records whose scored field yields exactly ``scores[ct]``.

    Every field the scorer must NOT read is filled with a RANK-REVERSED value on a
    different scale, so an adapter that read one of them would be visible rather than
    merely differently scaled.
    """
    field, sign = _SCORED_FIELD[method]
    reversed_scores = dict(zip(scores, reversed(list(scores.values()))))
    out = []
    for ct, value in scores.items():
        record = {"cell_type": ct, field: sign * float(value)}
        decoy = 10.0 + float(reversed_scores[ct])
        if method == "wasserstein":
            record["wasserstein_per_gene_top10"] = decoy
        elif method == "cmi":
            record["unconditional_mi"] = decoy
            record["delta"] = decoy - record[field]
            record["n_used"] = 40
        else:
            record["base_delta_r2"] = decoy
            record["true_composite_delta_r2"] = decoy
        out.append(record)
    return out


def _summary(
    method: str,
    scores: dict[str, float],
    *,
    cohort: str = "rosmap",
    region: str | None = None,
    input_shuffle: str = INPUT_SHUFFLE_NONE,
) -> dict:
    """One method's summary, stamped the way ITS producer stamps.

    The distributional producers stamp flat through ``stamp_provenance``, the producers'
    own writer, so the fixture cannot drift from the shared artifact schema. LOCO stamps
    cohort and region inside its provenance block on the SEA-AD branch and stamps nothing
    at all on the ROSMAP branch, which is the asymmetry the loader must handle.
    """
    payload: dict = {"per_cell_type": _records(method, scores)}
    if method == "loco":
        provenance = {"n_cell_types": len(scores)}
        if cohort == "seaad":
            provenance["cohort"] = cohort
            provenance["region"] = region
        payload["provenance"] = provenance
        return payload
    stamp_provenance(
        payload,
        cohort=cohort,
        region=region,
        smoke=False,
        estimand="fixture",
        input_shuffle=input_shuffle,
    )
    return payload


def _path(tmp_path: Path, method: str, *, region: str | None = None) -> Path:
    ros_rel, seaad_rel, filename = _RELPATHS[method]
    if region is None:
        return tmp_path / "rosmap" / ros_rel / filename
    return tmp_path / "seaad" / seaad_rel.format(region=region) / filename


def _write(tmp_path, method, scores, *, region=None, **kwargs) -> Path:
    path = _path(tmp_path, method, region=region)
    path.parent.mkdir(parents=True, exist_ok=True)
    cohort = "rosmap" if region is None else "seaad"
    payload = _summary(
        method, scores, cohort=kwargs.pop("cohort", cohort), region=region, **kwargs
    )
    path.write_text(json.dumps(payload))
    return path


def _scores(*parts) -> dict[str, float]:
    """Process-independent seeded per-CT scores (``hash()`` is salted per process)."""
    rng = np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))
    return dict(zip(_CTS, (rng.random(len(_CTS)) + 0.5).tolist()))


def _write_tree(tmp_path, methods, regions):
    for method in methods:
        _write(tmp_path, method, _scores("rosmap", method))
        for region in regions:
            _write(tmp_path, method, _scores(region, method), region=region)


def _pseudobulk(tmp_path, regions, *, n_rosmap=5, n_region=4) -> Path:
    """A donor substrate: the roster reads the ``.pt`` STEMS and never loads a tensor.

    Consecutive regions share all but one donor, so the overlap matrix has a structure a
    count-only assertion could not distinguish from a constant one.
    """
    ros = tmp_path / "pseudobulk" / "rosmap"
    ros.mkdir(parents=True, exist_ok=True)
    for i in range(n_rosmap):
        (ros / f"R{i}.pt").touch()
    for offset, region in enumerate(regions):
        base = tmp_path / "pseudobulk" / "seaad" / region
        base.mkdir(parents=True, exist_ok=True)
        for i in range(n_region):
            (base / f"D{i + offset}.pt").touch()
    return tmp_path / "pseudobulk"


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
    root = _pseudobulk(tmp_path, args.regions)
    args.rosmap_pseudobulk_root = root / "rosmap"
    args.seaad_pseudobulk_root = root / "seaad"
    return args


def _expect_raise(tmp_path, exc, match, *, regions=("DFC",), methods):
    with pytest.raises(exc, match=match):
        mod.build_summary(
            _args(tmp_path, regions=list(regions), methods=list(methods))
        )


# --------------------------------------------------------------------------- #
# the three scorers, against the consensus authority
# --------------------------------------------------------------------------- #
def test_wasserstein_scorer_reads_the_per_gene_mean_not_the_top10():
    summary = {
        "per_cell_type": [
            {
                "cell_type": "Astrocyte",
                "wasserstein_per_gene_mean": 0.1,
                "wasserstein_per_gene_top10": 99.0,
            },
            {
                "cell_type": "Microglia",
                "wasserstein_per_gene_mean": 0.9,
                "wasserstein_per_gene_top10": 1.0,
            },
        ]
    }
    scores = wasserstein_per_ct_scores(summary)
    assert scores == {
        record["cell_type"]: record["wasserstein_per_gene_mean"]
        for record in summary["per_cell_type"]
    }
    assert scores == {"Astrocyte": pytest.approx(0.1), "Microglia": pytest.approx(0.9)}
    # the top10 field ranks the two cell types the other way round
    assert scores["Astrocyte"] < scores["Microglia"]


def test_cmi_scorer_reads_the_conditional_mi_not_the_unconditional_and_not_the_delta():
    """The three fields rank the two cell types three DIFFERENT ways.

    ``unconditional_mi`` is the association before pathology is conditioned out and
    ``delta`` is how far conditioning moved it; either would produce a perfectly finite
    per-cell-type vector of a different quantity, so the fixture separates all three.
    """
    summary = {
        "per_cell_type": [
            {
                "cell_type": "Astrocyte",
                "conditional_mi_given_pathology": 0.10,
                "unconditional_mi": 0.90,
                "delta": 0.80,
            },
            {
                "cell_type": "Microglia",
                "conditional_mi_given_pathology": 0.70,
                "unconditional_mi": 0.75,
                "delta": 0.05,
            },
        ]
    }
    scores = cmi_per_ct_scores(summary)
    assert scores == {
        record["cell_type"]: record["conditional_mi_given_pathology"]
        for record in summary["per_cell_type"]
    }
    assert scores == {"Astrocyte": pytest.approx(0.10), "Microglia": pytest.approx(0.70)}

    unconditional = {
        r["cell_type"]: r["unconditional_mi"] for r in summary["per_cell_type"]
    }
    delta = {r["cell_type"]: r["delta"] for r in summary["per_cell_type"]}
    # conditional ranks Microglia above Astrocyte; BOTH alternatives rank it the other way
    assert scores["Astrocyte"] < scores["Microglia"]
    assert unconditional["Astrocyte"] > unconditional["Microglia"]
    assert delta["Astrocyte"] > delta["Microglia"]
    assert scores != unconditional
    assert scores != delta


def test_loco_scorer_negates_the_residual_delta_r2():
    """The sign flip is the whole point: the raw delta ranks importance BACKWARDS."""
    summary = {
        "per_cell_type": [
            {
                "cell_type": "Astrocyte",
                "delta_r2_vs_canonical": 0.02,
                "base_delta_r2": -9.0,
                "true_composite_delta_r2": 9.0,
            },
            {
                "cell_type": "Microglia",
                "delta_r2_vs_canonical": -0.05,
                "base_delta_r2": 9.0,
                "true_composite_delta_r2": -9.0,
            },
        ]
    }
    scores = loco_per_ct_scores(summary)
    assert scores == {
        record["cell_type"]: -record["delta_r2_vs_canonical"]
        for record in summary["per_cell_type"]
    }
    assert scores == {"Astrocyte": pytest.approx(-0.02), "Microglia": pytest.approx(0.05)}
    # removing Microglia HURT, so it is the load-bearing one and must score highest
    assert scores["Microglia"] > scores["Astrocyte"]
    raw = {r["cell_type"]: r["delta_r2_vs_canonical"] for r in summary["per_cell_type"]}
    assert raw["Microglia"] < raw["Astrocyte"]


@pytest.mark.parametrize(
    "scorer", [wasserstein_per_ct_scores, cmi_per_ct_scores, loco_per_ct_scores]
)
def test_every_scorer_requires_the_per_cell_type_block(scorer):
    with pytest.raises(KeyError, match="per_cell_type"):
        scorer({"provenance": {}})


def test_a_duplicated_cell_type_raises_rather_than_keeping_the_last_record():
    summary = {
        "per_cell_type": [
            {"cell_type": "Astrocyte", "wasserstein_per_gene_mean": 0.1},
            {"cell_type": "Astrocyte", "wasserstein_per_gene_mean": 0.9},
        ]
    }
    with pytest.raises(ValueError, match="duplicate cell type"):
        wasserstein_per_ct_scores(summary)


@pytest.mark.parametrize(
    "name",
    ["wasserstein_per_ct_scores", "cmi_per_ct_scores", "loco_per_ct_scores"],
)
def test_the_scorers_are_exported(name):
    assert name in tc.__all__


# --------------------------------------------------------------------------- #
# the per-cohort path asymmetry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", sorted(_RELPATHS))
def test_summary_path_resolves_each_cohort_under_its_own_root(tmp_path, method):
    ros_rel, seaad_rel, filename = _RELPATHS[method]
    assert mod.summary_path(tmp_path, method) == tmp_path / ros_rel / filename
    assert (
        mod.summary_path(tmp_path, method, region="DFC")
        == tmp_path / seaad_rel.format(region="DFC") / filename
    )


def test_loco_places_the_region_at_a_different_depth_than_the_other_two():
    """The asymmetry a single shared subdirectory cannot express, pinned explicitly."""
    seaad = Path("/seaad")
    assert mod.summary_path(seaad, "loco", region="DFC").parent == (
        seaad / "whole_model/loco/DFC"
    )
    assert mod.summary_path(seaad, "cmi", region="DFC").parent == (
        seaad / "interpretability/DFC"
    )
    # the ROSMAP trees are unrelated to one another too
    assert mod.summary_path(Path("/ros"), "loco").parent == Path("/ros/loco_zero_out")


def test_the_rosmap_distributional_inputs_come_from_the_refresh_tree():
    """Not the deployed copies, which predate the current model generation.

    Mixing them would compare a ROSMAP vector from one model generation against a SEA-AD
    vector from another while looking entirely well formed. LOCO is the exception and
    reads its deployed artifact, which is current.
    """
    deployed = _REPO_ROOT / "outputs/canonical/interpretability"
    for method in ("wasserstein", "cmi"):
        resolved = mod.summary_path(mod.ROSMAP_ROOT_DEFAULT, method)
        assert "consensus_refresh" in resolved.parts
        assert resolved.parent.resolve() != (deployed / "distributional_resilience").resolve()
    assert mod.summary_path(mod.ROSMAP_ROOT_DEFAULT, "loco").parent.resolve() == (
        deployed / "loco_zero_out"
    ).resolve()


# --------------------------------------------------------------------------- #
# NO floor, NO input_driven
# --------------------------------------------------------------------------- #
def test_the_output_carries_no_input_driven_and_no_floor_concordance(tmp_path):
    """The estimand these methods actually have, and the one they must not be given.

    By spec the label-based methods get the label-permutation null rather than an input
    shuffle, so there is no floor arm to subtract. An empty or zero one would read as a
    floor that was computed and came back at nothing, and would invite these numbers into
    the frozen-model families' ``input_driven`` column.
    """
    regions = ["DFC", "MTG"]
    _write_tree(tmp_path, mod.METHODS, regions)
    summary, nulls = mod.build_summary(_args(tmp_path, regions=regions))

    # The RESULTS, not the whole summary: the scoring text names both quantities in
    # order to say that this family does not have them.
    serialised = json.dumps(summary["results"])
    assert "input_driven" not in serialised
    assert "floor_concordance" not in serialised
    assert "floor" not in serialised
    assert summary["shuffle_kinds"] == []
    for method in mod.METHODS:
        for region in regions:
            block = summary["results"][method]["rosmap_vs_region"][region]
            assert "floor" not in block
            assert set(block) == {"observed"}
    assert set(nulls) == {
        f"{method}__{region}" for method in mod.METHODS for region in regions
    }


def test_no_shuffle_arm_directory_is_read(tmp_path):
    """Nothing but the observed arm exists on disk, and the run still completes.

    A driver that loaded a floor arm would raise ``FileNotFoundError`` naming a
    ``_shuffle_`` directory here, so this is the guard's own failure mode rather than an
    assertion about a key.
    """
    _write_tree(tmp_path, mod.METHODS, ["DFC"])
    summary, _ = mod.build_summary(_args(tmp_path, regions=["DFC"]))
    assert not list(tmp_path.rglob("*_shuffle_*"))
    assert summary["bh_family"]["size"] == len(mod.METHODS)


def test_the_scoring_text_states_that_none_of_the_three_is_model_free():
    text = mod.SPEC.scoring
    assert "NONE OF THE THREE IS MODEL-FREE" in text
    assert "NO STRUCTURAL FLOOR EXISTS FOR THESE METHODS" in text
    # the CMI conditioning asymmetry and the LOCO stability caveat travel with the numbers
    assert "CONDITIONING DIMENSION DIFFERS BY COHORT" in text
    assert "LEAST STABLE VECTOR" in text


# --------------------------------------------------------------------------- #
# the identity guards
# --------------------------------------------------------------------------- #
# The message each mis-pathing must produce, per method. Asserted rather than merely
# "something raised": a ROSMAP summary read from a region directory disagrees with its
# path on BOTH the cohort and the region axes, so a raise alone cannot tell which guard
# fired and the cohort guard could be removed entirely without any test noticing.
_WRONG_REGION = "region='MTG' but its path implies region='DFC'"
_ROSMAP_IN_REGION_DIR = {
    "wasserstein": "cohort='rosmap' but its path implies cohort='seaad'",
    "cmi": "cohort='rosmap' but its path implies cohort='seaad'",
    "loco": "carries no provenance 'cohort' stamp",
}
_REGION_IN_ROSMAP_DIR = {
    "wasserstein": "cohort='seaad' but its path implies cohort='rosmap'",
    "cmi": "cohort='seaad' but its path implies cohort='rosmap'",
    "loco": "carries \\['cohort', 'region'\\] in its provenance stamps",
}


@pytest.mark.parametrize("method", sorted(_RELPATHS))
def test_one_region_summary_read_under_another_region_name_raises(tmp_path, method):
    _write_tree(tmp_path, [method], ["DFC", "MTG"])
    target = _path(tmp_path, method, region="DFC")
    target.write_text(_path(tmp_path, method, region="MTG").read_text())
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        re.escape(str(target)),
        regions=("DFC",),
        methods=(method,),
    )
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        _WRONG_REGION,
        regions=("DFC",),
        methods=(method,),
    )


@pytest.mark.parametrize("method", sorted(_RELPATHS))
def test_a_rosmap_summary_read_from_a_region_directory_raises(tmp_path, method):
    _write_tree(tmp_path, [method], ["DFC"])
    target = _path(tmp_path, method, region="DFC")
    target.write_text(_path(tmp_path, method).read_text())
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        re.escape(str(target)),
        regions=("DFC",),
        methods=(method,),
    )
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        _ROSMAP_IN_REGION_DIR[method],
        regions=("DFC",),
        methods=(method,),
    )


@pytest.mark.parametrize("method", sorted(_RELPATHS))
def test_a_region_summary_read_from_the_rosmap_directory_raises(tmp_path, method):
    _write_tree(tmp_path, [method], ["DFC"])
    target = _path(tmp_path, method)
    target.write_text(_path(tmp_path, method, region="DFC").read_text())
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        re.escape(str(target)),
        regions=("DFC",),
        methods=(method,),
    )
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        _REGION_IN_ROSMAP_DIR[method],
        regions=("DFC",),
        methods=(method,),
    )


def test_the_loco_rosmap_branch_is_refused_by_the_stamps_it_must_not_carry(tmp_path):
    """The ROSMAP LOCO artifact carries no stamps, so ABSENCE is what is checked.

    A SEA-AD LOCO summary names its cohort and region inside its provenance block, so it
    is still refused when read from the ROSMAP path even though the ROSMAP file it
    displaced could not have been verified positively.
    """
    _write_tree(tmp_path, ["loco"], ["DFC"])
    target = _path(tmp_path, "loco")
    target.write_text(_path(tmp_path, "loco", region="DFC").read_text())
    with pytest.raises(mod.CorruptInputError, match="cohort.*region"):
        mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["loco"]))


@pytest.mark.parametrize("method", _STAMPED_ARM)
def test_a_shuffle_arm_summary_in_the_observed_directory_raises(tmp_path, method):
    """The arm check stays STRICT for the two producers that stamp an arm."""
    _write_tree(tmp_path, [method], ["DFC"])
    target = _write(
        tmp_path,
        method,
        _scores("DFC", method),
        region="DFC",
        input_shuffle="gene_axis",
    )
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        re.escape(str(target)),
        regions=("DFC",),
        methods=(method,),
    )
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        "input_shuffle='gene_axis' but its path implies the 'none' arm",
        regions=("DFC",),
        methods=(method,),
    )


@pytest.mark.parametrize("method", _STAMPED_ARM)
def test_an_unstamped_arm_raises_for_a_producer_that_stamps_one(tmp_path, method):
    _write_tree(tmp_path, [method], ["DFC"])
    target = _path(tmp_path, method, region="DFC")
    payload = json.loads(target.read_text())
    del payload["input_shuffle"]
    target.write_text(json.dumps(payload))
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        re.escape(str(target)),
        regions=("DFC",),
        methods=(method,),
    )
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        "input_shuffle=None but its path implies the 'none' arm",
        regions=("DFC",),
        methods=(method,),
    )


def test_loco_declares_that_its_arm_cannot_be_established_from_content(tmp_path):
    """LOCO stamps no ``input_shuffle`` on either branch, and that is DECLARED.

    Pinned so that the exemption stays a per-method declaration rather than becoming a
    lenient-when-absent arm check applied to every producer at once.
    """
    assert mod.METHODS["loco"].stamps.arm is False
    assert all(mod.METHODS[m].stamps.arm for m in _STAMPED_ARM)

    _write_tree(tmp_path, ["loco"], ["DFC"])
    summary, _ = mod.build_summary(_args(tmp_path, regions=["DFC"], methods=["loco"]))
    checks = summary["provenance"]["identity_checks"]["loco"]
    assert checks["input_shuffle_stamped"] is False
    assert checks["cohort_stamp"] == "explicit_seaad_only"
    assert checks["stamp_scope"] == "provenance"


def test_an_unrecognised_stamp_policy_raises_rather_than_falling_through(tmp_path):
    """Each policy value selects a different check, so an unknown one must not pass."""
    _write_tree(tmp_path, ["cmi"], ["DFC"])
    path = _path(tmp_path, "cmi")
    with pytest.raises(ValueError, match="unknown cohort-stamp policy"):
        load_ct_scores(
            path,
            scorer=cmi_per_ct_scores,
            expected_cohort="rosmap",
            stamps=StampPolicy(cohort="whatever"),
        )
    with pytest.raises(ValueError, match="unknown stamp scope"):
        load_ct_scores(
            path,
            scorer=cmi_per_ct_scores,
            expected_cohort="rosmap",
            stamps=StampPolicy(cohort=COHORT_STAMP_EXPLICIT, scope="elsewhere"),
        )


def test_a_method_with_no_scorer_anywhere_raises(tmp_path):
    spec = mod.SPEC._replace(
        methods={"nameless": MethodSpec("d", "f.json")}, scorer=None
    )
    with pytest.raises(ValueError, match="names no scorer"):
        method_scorer(spec, "nameless")


def test_a_malformed_input_fails_loudly_naming_the_path(tmp_path):
    _write_tree(tmp_path, ["cmi"], ["DFC"])
    broken = _path(tmp_path, "cmi", region="DFC")
    broken.write_text("{not json")
    _expect_raise(
        tmp_path,
        mod.CorruptInputError,
        re.escape(str(broken)),
        regions=("DFC",),
        methods=("cmi",),
    )


def test_a_missing_input_fails_loudly_naming_the_path(tmp_path):
    _write_tree(tmp_path, ["loco"], ["DFC"])
    missing = _path(tmp_path, "loco", region="DFC")
    missing.unlink()
    _expect_raise(
        tmp_path,
        FileNotFoundError,
        re.escape(str(missing)),
        regions=("DFC",),
        methods=("loco",),
    )


# --------------------------------------------------------------------------- #
# the BH family and the donor rosters
# --------------------------------------------------------------------------- #
def test_the_bh_family_is_this_file_own_comparisons(tmp_path):
    regions = ["DFC", "MTG"]
    _write_tree(tmp_path, mod.METHODS, regions)
    summary, _ = mod.build_summary(_args(tmp_path, regions=regions))

    family = summary["bh_family"]
    assert family["name"] == mod.BH_FAMILY
    assert family["size"] == len(mod.METHODS) * len(regions)
    assert set(family["members"]) == {
        f"{method}__{region}" for method in mod.METHODS for region in regions
    }
    # p_bh is the shared adjustment over exactly those members, in that order
    raw = [
        summary["results"][method]["rosmap_vs_region"][region]["observed"]["p"]
        for method, region in (key.split("__") for key in family["members"])
    ]
    expected = bh_fdr(np.array(raw, dtype=float))
    got = [
        summary["results"][method]["rosmap_vs_region"][region]["observed"]["p_bh"]
        for method, region in (key.split("__") for key in family["members"])
    ]
    assert got == pytest.approx(list(expected))


def test_the_donor_overlap_is_reported_beside_the_region_matrix(tmp_path):
    """A region pair scored over largely the same people is not independent replication."""
    regions = ["DFC", "MTG"]
    _write_tree(tmp_path, ["cmi"], regions)
    summary, _ = mod.build_summary(_args(tmp_path, regions=regions, methods=["cmi"]))

    overlap = summary["rosters"]["seaad"]
    assert overlap["regions"] == regions == summary["results"]["cmi"]["region_matrix"][
        "regions"
    ]
    # the fixture's consecutive regions share all but one donor
    assert overlap["n_donors_per_region"] == {"DFC": 4, "MTG": 4}
    assert overlap["matrix"] == [[4, 3], [3, 4]]
    assert overlap["n_donors_union"] == 5
    assert overlap["n_donor_rows_total"] == 8
    assert summary["rosters"]["rosmap"]["n_donors"] == 5


def test_a_missing_pseudobulk_root_is_fatal_and_names_the_root(tmp_path):
    """The region matrix is not interpretable without knowing how much of it is one
    person, so the roster block is required rather than best-effort."""
    _write_tree(tmp_path, ["cmi"], ["DFC"])
    args = _args(tmp_path, regions=["DFC"], methods=["cmi"])
    args.seaad_pseudobulk_root = tmp_path / "absent"
    with pytest.raises(FileNotFoundError, match=re.escape(str(tmp_path / "absent"))):
        mod.build_summary(args)


# --------------------------------------------------------------------------- #
# the real committed artifacts
# --------------------------------------------------------------------------- #
_REAL_PATHS = {
    **{
        f"{method}__rosmap": mod.summary_path(mod.ROSMAP_ROOT_DEFAULT, method)
        for method in mod.METHODS
    },
    **{
        f"{method}__{region}": mod.summary_path(
            mod.SEAAD_ROOT_DEFAULT, method, region=region
        )
        for method in mod.METHODS
        for region in mod.REGIONS
    },
}


@pytest.mark.skipif(
    not all(p.is_file() for p in _REAL_PATHS.values()),
    reason="the committed label-based summaries are not present in this checkout",
)
@pytest.mark.parametrize("key", sorted(_REAL_PATHS))
def test_the_real_committed_summary_scores_31_finite_cell_types(key):
    """The one stage-boundary case that touches the real on-disk artifacts.

    A fixture builds its own inputs and so cannot see a wiring error between the
    driver's defaults and what the producers actually wrote.
    """
    method, where = key.split("__")
    path = _REAL_PATHS[key]
    loaded = mod.load_ct_scores(
        path,
        method,
        expected_cohort="rosmap" if where == "rosmap" else "seaad",
        expected_region=None if where == "rosmap" else where,
    )
    assert len(loaded.scores) == mod.EXPECTED_N_UNITS == 31
    assert all(np.isfinite(v) for v in loaded.scores.values())
