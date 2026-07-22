"""Tests for the transport-concordance driver ``run_transport_concordance.py`` (Task 2.7).

GPU-free, network-free: the driver only reads already-written attribution jsons, so the
fixtures are miniature versions of the Task-2.1/2.3/2.4/2.5 output schemas on tmp_path.

They pin:
  * one json written with all three granularities x all three targets, PRIMARY = pathway,
  * ROSMAP-vs-region concordance + null + BH-adjusted p, and the region-to-region matrix,
  * the permutation draws persisted so every p can be re-derived,
  * the per-CT floor subtraction when floors exist on BOTH sides, RAW bracket only,
  * the GATE G2 block FAILING CLOSED on every route: a missing/partial/non-finite/
    under-powered floor, a failed or absent G1 anchor, an INCOMPLETE region roster, a
    mis-pathed (cohort/region-mismatched) payload, absent or non-finite concordance
    outputs, and a corrupt json,
  * the scale-align bracket being reported when present and recorded as missing (never
    silently dropped) when absent,
  * the n_perm >= 1000 guard.
"""
from __future__ import annotations

import json
import zlib

import numpy as np
import pytest

from scripts.resdec_mhe.whole_model import run_transport_concordance as mod

_TARGETS = ("base", "residual", "composite")
_REGIONS = ("DFC", "MTG")
_CTS = ["Astrocyte", "Microglia", "Oligodendrocyte", "MGE interneuron"]
_N_GENES = 6


def _rng(*parts) -> np.random.Generator:
    """Process-independent seeded generator (hash() is salted per process)."""
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))


def _ct_values(seed, target):
    return _rng(seed, target).random(len(_CTS)).tolist()


def _write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def _identity(region):
    return {"cohort": "rosmap" if region is None else "seaad", "region": region}


def _write_occlusion(root, region, seed, bracket=mod.RAW):
    _write(
        mod.granularity_path(root, "per_ct", bracket, region),
        {
            **_identity(region),
            "cell_types": _CTS,
            "per_ct_importance": {t: _ct_values(seed, t) for t in _TARGETS},
        },
    )


def _write_per_gene(root, region, seed, bracket=mod.RAW):
    rng = _rng(seed, "gene")
    _write(
        mod.granularity_path(root, "per_gene", bracket, region),
        {
            **_identity(region),
            "n_genes": _N_GENES,
            "per_gene_importance": {t: rng.random(_N_GENES).tolist() for t in _TARGETS},
        },
    )


def _write_pathway(root, region, seed):
    rng = _rng(seed, "path")
    _write(
        mod.granularity_path(root, "pathway", mod.RAW, region),
        {
            **_identity(region),
            "per_target": {
                t: {
                    "enrichment": {
                        "DB": [
                            {"term": f"T{i}", "adjusted_p_value": float(p)}
                            for i, p in enumerate(rng.random(5))
                        ]
                    },
                    "n_terms_total": {"DB": 42},
                }
                for t in _TARGETS
            },
        },
    )


def _floor_payload(region, seed, *, n_perm=1000):
    return {
        **_identity(region),
        "cell_types": _CTS,
        "structural_floor": {
            kind: {
                "per_ct_importance": {
                    t: _ct_values(f"{seed}-{kind}", t) for t in _TARGETS
                }
            }
            for kind in mod.SHUFFLE_KINDS
        },
        "label_permutation_null": {
            "loco": {t: {"p": [0.1] * len(_CTS), "score_obs": [0.2] * len(_CTS)}
                     for t in _TARGETS}
        },
        "random_model_control": {
            "per_ct_importance": {t: _ct_values(f"{seed}-ctrl", t) for t in _TARGETS}
        },
        "provenance": {"n_perm": n_perm},
    }


def _build_inputs(tmp_path, *, rosmap_floor=True, anchor_pass=True):
    ros_root = tmp_path / "rosmap"
    seaad_root = tmp_path / "seaad"
    _write_occlusion(ros_root, None, "ros")
    _write_per_gene(ros_root, None, "ros")
    _write_pathway(ros_root, None, "ros")
    for region in _REGIONS:
        _write_occlusion(seaad_root, region, region)
        _write_per_gene(seaad_root, region, region)
        _write_pathway(seaad_root, region, region)
        _write(
            seaad_root / "structural_floor" / region / "structural_floor.json",
            _floor_payload(region, region),
        )
    if rosmap_floor:
        _write(
            ros_root / "structural_floor" / "structural_floor.json",
            _floor_payload(None, "ros"),
        )
    anchor = tmp_path / "fidelity_anchor_report.json"
    _write(anchor, {"threshold": 0.99, "n_methods": 9, "all_pass": anchor_pass})
    return ros_root, seaad_root, anchor


def _args(tmp_path, ros_root, seaad_root, anchor, **overrides):
    args = mod.build_parser().parse_args(
        [
            "--rosmap-root", str(ros_root),
            "--seaad-root", str(seaad_root),
            "--anchor-report", str(anchor),
            "--out-dir", str(tmp_path / "out"),
            "--regions", *_REGIONS,
            "--n-perm", "1000",
            "--seed", "3",
        ]
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@pytest.fixture(autouse=True)
def _full_roster_is_the_fixture_roster(monkeypatch):
    """The fixture builds 2 regions; treat those as the FULL roster by default.

    G2 requires the complete roster, so the scope check is exercised explicitly by the
    partial-roster test rather than tripping every other test.
    """
    monkeypatch.setattr(mod, "REGIONS", _REGIONS)


def _run(tmp_path, **kwargs):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path, **kwargs)
    args = _args(tmp_path, ros_root, seaad_root, anchor)
    assert mod.main(args) == 0
    return json.loads((tmp_path / "out" / "transport_concordance.json").read_text())


# --------------------------------------------------------------------------- #
# structure
# --------------------------------------------------------------------------- #
def test_one_json_with_all_granularities_targets_and_regions(tmp_path):
    out = _run(tmp_path)
    assert out["primary_granularity"] == "pathway"
    assert set(out["granularities"]) == {"per_ct", "per_gene", "pathway"}
    raw = out["results"]["raw"]
    assert set(raw) == {"per_ct", "per_gene", "pathway"}
    for granularity, block in raw.items():
        assert set(block) == set(_TARGETS), granularity
        for target, payload in block.items():
            assert set(payload["rosmap_vs_region"]) == set(_REGIONS)
            for region, res in payload["rosmap_vs_region"].items():
                assert np.isfinite(res["spearman"])
                assert 0.0 < res["p"] <= 1.0
                assert res["p"] >= 1.0 / (res["n_perm"] + 1)
                assert res["n_perm"] == 1000
                assert "null" not in res
            matrix = np.asarray(payload["region_matrix"]["matrix"])
            assert payload["region_matrix"]["regions"] == list(_REGIONS)
            np.testing.assert_allclose(np.diag(matrix), 1.0)
            np.testing.assert_allclose(matrix, matrix.T)


def test_bh_adjustment_over_the_whole_family(tmp_path):
    out = _run(tmp_path)
    records = [
        res
        for bracket in out["results"].values()
        for gran in bracket.values()
        for block in gran.values()
        for res in block["rosmap_vs_region"].values()
    ]
    assert out["n_comparisons"] == len(records) == 3 * 3 * len(_REGIONS)
    for res in records:
        assert res["p_bh"] >= res["p"] - 1e-12
        assert res["p_bh"] <= 1.0


def test_permutation_draws_are_persisted_for_every_comparison(tmp_path):
    out = _run(tmp_path)
    with np.load(tmp_path / "out" / "transport_concordance_nulls.npz") as npz:
        keys = set(npz.files)
        assert len(keys) == out["n_comparisons"]
        key = "raw__pathway__residual__DFC"
        assert key in keys
        draws = npz[key]
        assert draws.shape == (1000,)
        # the reported add-one p is re-derivable from the persisted draws
        res = out["results"]["raw"]["pathway"]["residual"]["rosmap_vs_region"]["DFC"]
        expected = (1 + int(np.sum(draws >= res["spearman"]))) / (1000 + 1)
        assert res["p"] == pytest.approx(expected)


def test_pathway_fill_and_truncation_counts_are_reported(tmp_path):
    out = _run(tmp_path)
    res = out["results"]["raw"]["pathway"]["base"]["rosmap_vs_region"]["DFC"]
    assert res["n_filled_rosmap"] >= 0
    assert res["n_filled_region"] >= 0
    assert res["n_terms_total_rosmap"] == {"DB": 42}
    assert res["n_terms_total_region"] == {"DB": 42}
    # the fixed-panel granularities can never fill
    per_ct = out["results"]["raw"]["per_ct"]["base"]["rosmap_vs_region"]["DFC"]
    assert per_ct["n_filled_rosmap"] == 0 and per_ct["n_filled_region"] == 0
    assert "truncat" in out["scoring"].lower()
    assert "n_terms_total" in out["scoring"]


def test_provenance_block(tmp_path):
    out = _run(tmp_path)
    prov = out["provenance"]
    assert prov["n_perm"] == 1000
    assert prov["seed"] == 3
    assert isinstance(prov["git_commit"], str)
    assert prov["elapsed_min"] >= 0.0
    assert set(prov["inputs"]) == {"per_ct", "per_gene", "pathway"}


def test_deterministic_given_seed(tmp_path):
    first = _run(tmp_path)
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    second, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    for gran in ("per_ct", "pathway"):
        a = first["results"]["raw"][gran]["residual"]["rosmap_vs_region"]["DFC"]
        b = second["results"]["raw"][gran]["residual"]["rosmap_vs_region"]["DFC"]
        assert a["p"] == b["p"]
        assert a["spearman"] == pytest.approx(b["spearman"])


def test_missing_inputs_are_deduped(tmp_path):
    out = _run(tmp_path)
    assert out["missing_inputs"] == sorted(set(out["missing_inputs"]))


# --------------------------------------------------------------------------- #
# floors
# --------------------------------------------------------------------------- #
def test_floor_subtraction_when_both_floors_exist(tmp_path):
    out = _run(tmp_path)
    block = out["results"]["raw"]["per_ct"]["residual"]
    for shuffle in mod.SHUFFLE_KINDS:
        arm = block["floor"][shuffle]
        for region in _REGIONS:
            entry = arm[region]
            assert entry["floor_available"] is True
            assert entry["input_driven_concordance"] == pytest.approx(
                entry["observed_concordance"] - entry["floor_concordance"]
            )


def test_floor_reported_unavailable_when_rosmap_floor_absent(tmp_path):
    out = _run(tmp_path, rosmap_floor=False)
    arm = out["results"]["raw"]["per_ct"]["residual"]["floor"]["gene_axis"]
    for region in _REGIONS:
        assert arm[region]["floor_available"] is False
        assert "ROSMAP" in arm[region]["reason"]
        assert "input_driven_concordance" not in arm[region]


def test_scale_align_bracket_never_subtracts_the_raw_floor(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    for region in _REGIONS:
        _write_occlusion(seaad_root, region, f"{region}-sa", bracket=mod.SCALE_ALIGN)
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    arm = summary["results"]["scale-align"]["per_ct"]["residual"]["floor"]["gene_axis"]
    for region in _REGIONS:
        assert arm[region]["floor_available"] is False
        assert "raw-bracket only" in arm[region]["reason"]
        assert "input_driven_concordance" not in arm[region]
    # the RAW bracket still gets its real floor
    raw_arm = summary["results"]["raw"]["per_ct"]["residual"]["floor"]["gene_axis"]
    assert raw_arm["DFC"]["floor_available"] is True


# --------------------------------------------------------------------------- #
# GATE G2 (fails closed on every route)
# --------------------------------------------------------------------------- #
def test_g2_met_on_a_complete_fixture(tmp_path):
    gate = _run(tmp_path)["gate_g2"]
    assert gate["g2_met"] is True
    assert gate["failing_cohorts_regions"] == []
    assert gate["g1_still_holds"]["status"] == "ok"
    assert gate["scope"]["complete"] is True
    assert gate["concordance_outputs"]["status"] == "ok"
    for name in ("rosmap", *_REGIONS):
        item = gate["per_cohort_region"][name]
        assert item["ok"] is True
        assert set(item["structural_floor"]) == set(mod.SHUFFLE_KINDS)
        assert all(v == "ok" for v in item["structural_floor"].values())
        assert item["label_permutation_null"] == "ok"
        assert item["random_model_control"] == "ok"


def test_g2_not_met_and_names_the_missing_rosmap_floor(tmp_path):
    out = _run(tmp_path, rosmap_floor=False)
    gate = out["gate_g2"]
    assert gate["g2_met"] is False
    assert gate["failing_cohorts_regions"] == ["rosmap"]
    rosmap_item = gate["per_cohort_region"]["rosmap"]
    assert rosmap_item["ok"] is False
    assert all("MISSING" in v for v in rosmap_item["structural_floor"].values())
    assert "MISSING" in rosmap_item["label_permutation_null"]
    assert "MISSING" in rosmap_item["random_model_control"]
    # the regions that DO have floors are still reported as ok
    assert gate["per_cohort_region"]["DFC"]["ok"] is True
    assert any("structural_floor.json" in p for p in out["missing_inputs"])


def test_partial_region_roster_cannot_certify_g2(tmp_path, monkeypatch):
    """An operator-supplied --regions subset must NOT certify the gate."""
    monkeypatch.setattr(mod, "REGIONS", (*_REGIONS, "MEC"))
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    gate = summary["gate_g2"]
    assert gate["g2_met"] is False
    assert gate["scope"]["complete"] is False
    assert gate["scope"]["regions_evaluated"] == list(_REGIONS)
    assert gate["scope"]["regions_expected"] == [*_REGIONS, "MEC"]
    assert "PARTIAL" in gate["scope"]["status"]
    # every per-cohort/region item is otherwise fine, so scope is the ONLY failure
    assert gate["failing_cohorts_regions"] == []


def test_mispathed_floor_payload_raises(tmp_path):
    """A copied/mis-pathed floor must never certify G2 for another cohort/region."""
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    _write(
        ros_root / "structural_floor" / "structural_floor.json",
        _floor_payload("DFC", "DFC"),  # a SEA-AD DFC payload placed on the ROSMAP path
    )
    with pytest.raises(ValueError, match="self-identifies as cohort='seaad'"):
        mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))


def test_mispathed_region_granularity_payload_raises(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    path = mod.granularity_path(seaad_root, "per_ct", mod.RAW, "MTG")
    payload = json.loads(path.read_text())
    payload["region"] = "DFC"
    _write(path, payload)
    with pytest.raises(ValueError, match="refusing to score a mis-pathed"):
        mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))


def test_unstamped_payload_raises(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    path = mod.granularity_path(ros_root, "pathway", mod.RAW, None)
    payload = json.loads(path.read_text())
    payload.pop("cohort")
    _write(path, payload)
    with pytest.raises(ValueError, match="does not self-identify"):
        mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))


def test_g2_not_met_when_a_floor_arm_is_missing(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    path = seaad_root / "structural_floor" / "DFC" / "structural_floor.json"
    payload = json.loads(path.read_text())
    payload["structural_floor"].pop("marginal_matched")
    _write(path, payload)
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    gate = summary["gate_g2"]
    assert gate["g2_met"] is False
    assert gate["failing_cohorts_regions"] == ["DFC"]
    assert "MISSING" in gate["per_cohort_region"]["DFC"]["structural_floor"]["marginal_matched"]


def test_g2_not_met_on_a_non_finite_floor(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    path = seaad_root / "structural_floor" / "MTG" / "structural_floor.json"
    payload = json.loads(path.read_text())
    # json.dumps/loads round-trip NaN as the non-standard `NaN` literal, which is how a
    # degenerate floor would actually reach this driver.
    payload["structural_floor"]["gene_axis"]["per_ct_importance"]["base"][0] = float("nan")
    _write(path, payload)
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    gate = summary["gate_g2"]
    assert gate["g2_met"] is False
    assert "NON-FINITE" in gate["per_cohort_region"]["MTG"]["structural_floor"]["gene_axis"]


def test_g2_not_met_when_the_floor_null_is_under_powered(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    _write(
        seaad_root / "structural_floor" / "DFC" / "structural_floor.json",
        _floor_payload("DFC", "DFC", n_perm=100),
    )
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    gate = summary["gate_g2"]
    assert gate["g2_met"] is False
    assert "UNDER-POWERED" in gate["per_cohort_region"]["DFC"]["label_permutation_null"]


def test_g2_not_met_when_g1_no_longer_holds(tmp_path):
    gate = _run(tmp_path, anchor_pass=False)["gate_g2"]
    assert gate["g2_met"] is False
    assert gate["g1_still_holds"]["all_pass"] is False
    assert "G1" in gate["g1_still_holds"]["status"]


def test_g2_not_met_when_the_anchor_report_is_absent(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    anchor.unlink()
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    assert summary["gate_g2"]["g2_met"] is False
    assert summary["gate_g2"]["g1_still_holds"]["all_pass"] is None
    assert str(anchor) in summary["missing_inputs"]


def test_g2_not_met_when_the_concordance_outputs_are_absent(tmp_path):
    """Everything Task-2.5 side is perfect but no concordance was computed."""
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    for granularity in ("per_ct", "per_gene", "pathway"):
        mod.granularity_path(ros_root, granularity, mod.RAW, None).unlink()
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    gate = summary["gate_g2"]
    assert gate["g2_met"] is False
    assert gate["failing_cohorts_regions"] == []
    assert "MISSING" in gate["concordance_outputs"]["status"]


def test_g2_not_met_on_a_non_finite_concordance(tmp_path):
    """A constant score vector gives a NaN Spearman and a NaN p; the gate must catch it."""
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    path = mod.granularity_path(seaad_root, "per_ct", mod.RAW, "DFC")
    payload = json.loads(path.read_text())
    payload["per_ct_importance"]["base"] = [1.0] * len(_CTS)
    _write(path, payload)
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    gate = summary["gate_g2"]
    assert gate["g2_met"] is False
    assert gate["concordance_outputs"]["n_nonfinite"] > 0
    assert any(
        "raw.per_ct.base.rosmap_vs_region.DFC" in p
        for p in gate["concordance_outputs"]["nonfinite"]
    )


def test_corrupt_json_is_reported_not_fatal(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    path = seaad_root / "structural_floor" / "DFC" / "structural_floor.json"
    path.write_text('{"cohort": "seaad", "region": "DF')  # a partial write
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    gate = summary["gate_g2"]
    assert gate["g2_met"] is False
    assert gate["failing_cohorts_regions"] == ["DFC"]
    assert "CORRUPT" in gate["per_cohort_region"]["DFC"]["label_permutation_null"]
    assert summary["corrupt_inputs"]


# --------------------------------------------------------------------------- #
# brackets
# --------------------------------------------------------------------------- #
def test_absent_scale_align_bracket_is_recorded_not_silently_dropped(tmp_path):
    out = _run(tmp_path)
    assert "scale-align" not in out["results"]
    assert any("scale_align" in p for p in out["missing_inputs"])


def test_scale_align_bracket_reported_when_present(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    for region in _REGIONS:
        _write_per_gene(seaad_root, region, f"{region}-sa", bracket=mod.SCALE_ALIGN)
    summary, _ = mod.build_summary(_args(tmp_path, ros_root, seaad_root, anchor))
    sa = summary["results"]["scale-align"]
    # only per-gene has a scale-align arm on disk, so only per-gene is reported
    assert set(sa) == {"per_gene"}
    assert set(sa["per_gene"]["residual"]["rosmap_vs_region"]) == set(_REGIONS)


# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #
def test_n_perm_below_1000_raises(tmp_path):
    ros_root, seaad_root, anchor = _build_inputs(tmp_path)
    args = _args(tmp_path, ros_root, seaad_root, anchor, n_perm=999)
    with pytest.raises(ValueError, match="n-perm must be >= 1000"):
        mod.main(args)
