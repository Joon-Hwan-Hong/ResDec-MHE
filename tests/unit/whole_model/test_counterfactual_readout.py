"""The counterfactual readout driver: arm resolution, self-stamp checking, input_driven."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.resdec_mhe.whole_model import run_counterfactual_readout as rd


def _summary(kind: str, deltas: list[list[float]], y=(0.0, 1.0)) -> dict:
    return {
        "input_shuffle": kind,
        "cell_types": ["A", "B"],
        "results": [
            {
                "subject_id": f"S{i}", "y_init": float(y[i]), "y_cf": float(y[i]) + 0.5,
                "l2_distance": 1.0, "per_ct_abs_delta": d,
            }
            for i, d in enumerate(deltas)
        ],
    }


def _write(root: Path, kind: str, payload: dict, fold: int = 0) -> Path:
    d = root / "rosmap" if kind == rd.OBSERVED else root / f"rosmap_shuffle_{kind}"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"counterfactuals_fold{fold}.json").write_text(json.dumps(payload))
    return d


def test_a_floor_arm_is_read_from_the_SIBLING_directory(tmp_path):
    _write(tmp_path, rd.OBSERVED, _summary(rd.OBSERVED, [[1.0, 2.0], [1.0, 2.0]]))
    _write(tmp_path, "gene_axis", _summary("gene_axis", [[0.5, 1.0], [0.5, 1.0]]))
    got = rd.load_arm(tmp_path / "rosmap", "gene_axis", 0)
    assert got["input_shuffle"] == "gene_axis"


def test_a_summary_in_the_WRONG_directory_is_REFUSED(tmp_path):
    """THE DEFECT THIS NAMES: a floor and an observed summary are structurally
    identical, so a copied file is invisible to anything that trusts the directory name.
    Copying the observed summary into the floor directory would make input_driven
    exactly zero and read as a complete dissolution."""
    _write(tmp_path, rd.OBSERVED, _summary(rd.OBSERVED, [[1.0, 2.0], [1.0, 2.0]]))
    _write(tmp_path, "gene_axis", _summary(rd.OBSERVED, [[1.0, 2.0], [1.0, 2.0]]))
    with pytest.raises(ValueError, match="refusing to score it"):
        rd.load_arm(tmp_path / "rosmap", "gene_axis", 0)


def test_an_absent_floor_is_RECORDED_not_silently_skipped(tmp_path):
    """An arm that was never run is a different statement from a floor that came out at
    zero, and the output must not let a reader confuse them."""
    _write(tmp_path, rd.OBSERVED, _summary(rd.OBSERVED, [[1.0, 2.0], [1.0, 2.0]]))
    args = rd.build_parser().parse_args([])
    args.observed_dir = tmp_path / "rosmap"
    args.fold = 0
    args.out_dir = tmp_path / "out"
    assert rd.main(args) == 0
    payload = json.loads(
        (tmp_path / "out" / "counterfactual_readout_fold0.json").read_text()
    )
    for kind in ("gene_axis", "marginal_matched"):
        assert payload["arms"][kind]["status"].startswith("MISSING")


def test_input_driven_is_observed_minus_floor_per_cell_type():
    got = rd.input_driven_per_ct({"A": 1.0, "B": 3.0}, {"A": 0.25, "B": 1.0})
    assert got["input_driven"] == {"A": 0.75, "B": 2.0}
    assert got["n_shared_cell_types"] == 2


def test_a_cell_type_missing_from_one_arm_is_NAMED_not_filled_with_zero():
    """The two arms run on the same donors and differ only in the shuffle, so an
    asymmetry is a wiring fact. Filling it with 0.0 would report 'no input-driven
    signal' for a cell type that was never scored on one side."""
    got = rd.input_driven_per_ct({"A": 1.0, "B": 3.0}, {"A": 0.25})
    assert got["input_driven"] == {"A": 0.75}
    assert got["only_in_observed"] == ["B"]
    assert got["only_in_floor"] == []


def test_the_readout_carries_no_success_rate_anywhere(tmp_path):
    """D176: the estimand is continuous. A success rate reintroduced here would report
    the residual SCALE, which varies 5.5x across folds of one model."""
    _write(tmp_path, rd.OBSERVED, _summary(rd.OBSERVED, [[1.0, 2.0], [1.0, 2.0]]))
    _write(tmp_path, "gene_axis", _summary("gene_axis", [[0.5, 1.0], [0.5, 1.0]]))
    args = rd.build_parser().parse_args([])
    args.observed_dir = tmp_path / "rosmap"
    args.fold = 0
    args.out_dir = tmp_path / "out"
    rd.main(args)
    payload = json.loads(
        (tmp_path / "out" / "counterfactual_readout_fold0.json").read_text()
    )

    # A KEY scan, not a substring scan: the estimand text deliberately SAYS the success
    # flag is not read, so a substring check matches the very sentence documenting the
    # decision and can never fail.
    def keys(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield k
                yield from keys(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from keys(v)

    assert not [k for k in keys(payload["arms"]) if "success" in k.lower()]
    ga = payload["arms"]["gene_axis"]
    assert ga["input_driven"] == {"A": 0.5, "B": 1.0}
    assert set(ga["movement"]["residual_movement"]) == {"raw", "per_span", "per_sd"}
