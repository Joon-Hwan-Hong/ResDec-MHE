"""Tests for the model-free data-profile transport probe.

The fixture writes REAL per-subject ``.pt`` files and drives the script through its own
parser and ``main``, so the production loader, reductions, alignment, null and writer are
all exercised end to end. No helper here re-implements a reduction: each cell type's
expected scalar follows from how the fixture was CONSTRUCTED (a donor's value for cell
type ``c`` is a fixed multiple of a per-cell-type weight), so an expectation cannot agree
with a production bug by sharing its axis logic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.whole_model.inputs import CorruptInputError
from src.data.constants import CELL_TYPE_ORDER

import importlib.util

_SCRIPT = (
    Path(__file__).resolve().parents[4]
    / "scripts/resdec_mhe/whole_model/run_data_profile_transport.py"
)
_spec = importlib.util.spec_from_file_location("run_data_profile_transport", _SCRIPT)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

N_CT = len(CELL_TYPE_ORDER)
N_GENES = 4
# Donor multipliers: a donor's matrix is its multiplier times the per-cell-type weight,
# so every reduction's expected value is a closed form in the weight.
MULTIPLIERS = (1.0, 2.0, 3.0)


def _write_root(
    root: Path,
    donors: list[str],
    weights: np.ndarray,
    counts: np.ndarray,
    *,
    n_genes: int = N_GENES,
    multipliers: tuple[float, ...] = MULTIPLIERS,
) -> None:
    """One cohort/region root of per-subject ``.pt`` files.

    Donor ``i``'s pseudobulk row for cell type ``c`` is ``weights[c] * multipliers[i]``
    in every gene, and its cell count for ``c`` is ``counts[c]``.
    """
    root.mkdir(parents=True, exist_ok=True)
    for donor, mult in zip(donors, multipliers):
        pb = torch.from_numpy(
            np.outer(weights * mult, np.ones(n_genes))
        ).float()
        torch.save(
            {
                "pseudobulk": pb,
                "cell_counts": torch.from_numpy(counts).long(),
            },
            root / f"{donor}.pt",
        )


def _ascending() -> np.ndarray:
    return np.arange(1, N_CT + 1, dtype=float)


def _descending() -> np.ndarray:
    return np.arange(N_CT, 0, -1, dtype=float)


@pytest.fixture()
def substrate(tmp_path: Path) -> dict:
    """ROSMAP plus two SEA-AD-shaped regions with known per-cell-type structure.

    ROSMAP expression rises with the cell-type index and region A's falls, so every
    expression reduction must transport at exactly -1 there. Both carry the SAME
    descending cell counts, so the abundance reduction must transport at +1 on the same
    pair: a reduction wired to the wrong field cannot produce that pattern. Region B
    repeats ROSMAP's structure and shares two of its three donors with region A.
    """
    rosmap = tmp_path / "rosmap"
    seaad = tmp_path / "seaad"
    _write_root(rosmap, ["R1", "R2", "R3"], _ascending(), _descending())
    _write_root(seaad / "DFC", ["D1", "D2", "D3"], _descending(), _descending())
    _write_root(seaad / "MTG", ["D2", "D3", "D9"], _ascending(), _ascending())
    return {"rosmap": rosmap, "seaad": seaad, "out": tmp_path / "out"}


def _args(substrate: dict, **overrides):
    argv = [
        "--rosmap-root", str(substrate["rosmap"]),
        "--seaad-root", str(substrate["seaad"]),
        "--out-dir", str(overrides.pop("out_dir", substrate["out"])),
        "--regions", *overrides.pop("regions", ["DFC", "MTG"]),
    ]
    for key, value in overrides.items():
        argv += [f"--{key.replace('_', '-')}", *[str(v) for v in value]]
    return mod.build_parser().parse_args(argv)


def _run(substrate: dict, **overrides) -> dict:
    args = _args(substrate, **overrides)
    assert mod.main(args) == 0
    return json.loads(
        (Path(args.out_dir) / "data_profile_transport.json").read_text()
    )


# --------------------------------------------------------------------------- #
# the reductions themselves, through the real loader
# --------------------------------------------------------------------------- #
def test_reductions_match_their_closed_form_on_disk(substrate):
    payload = _run(substrate)
    profile = {
        name: payload["results"][name]["rosmap_profile"] for name in payload["results"]
    }
    names = list(CELL_TYPE_ORDER)
    weight = _ascending()
    counts = _descending()
    n_donors = len(MULTIPLIERS)
    mult = np.array(MULTIPLIERS)

    for c, name in enumerate(names):
        # mean over genes then donors: the gene axis is constant, so the mean of the
        # donor multipliers times the weight.
        assert profile["mean_expression"][name] == pytest.approx(
            weight[c] * mult.mean()
        )
        # sum over genes then donors.
        assert profile["total_expression"][name] == pytest.approx(
            weight[c] * N_GENES * mult.sum()
        )
        # per-gene variance across donors (ddof=1), averaged over genes.
        assert profile["gene_variance"][name] == pytest.approx(
            weight[c] ** 2 * np.var(mult, ddof=1)
        )
        # cells summed over donors.
        assert profile["cell_abundance"][name] == pytest.approx(counts[c] * n_donors)

    assert set(profile["mean_expression"]) == set(names)


def test_expression_and_abundance_transport_in_opposite_directions(substrate):
    payload = _run(substrate)
    for name in ("mean_expression", "total_expression", "gene_variance"):
        record = payload["results"][name]["rosmap_vs_region"]["DFC"]["observed"]
        assert record["spearman"] == pytest.approx(-1.0)
        assert record["n_units"] == N_CT
        assert record["n_used"] == N_CT
    abundance = payload["results"]["cell_abundance"]["rosmap_vs_region"]["DFC"][
        "observed"
    ]
    assert abundance["spearman"] == pytest.approx(1.0)
    assert abundance["p"] == pytest.approx(1.0 / 1001.0)


def test_family_is_its_own_and_sized(substrate):
    payload = _run(substrate)
    family = payload["bh_family"]
    assert family["name"] == "data_profile_observed_rosmap_vs_region"
    assert family["size"] == len(mod.REDUCTIONS) * 2
    assert sorted(family["members"]) == sorted(
        f"{name}__{region}" for name in mod.REDUCTIONS for region in ("DFC", "MTG")
    )
    for name in mod.REDUCTIONS:
        for region in ("DFC", "MTG"):
            assert "p_bh" in payload["results"][name]["rosmap_vs_region"][region][
                "observed"
            ]


def test_no_floor_is_reported_anywhere(substrate):
    payload = _run(substrate)
    text = json.dumps(payload["results"])
    assert "input_driven" not in text
    assert "floor_concordance" not in text


# --------------------------------------------------------------------------- #
# the SEA-AD donor structure
# --------------------------------------------------------------------------- #
def test_region_matrix_carries_its_donor_overlap(substrate):
    payload = _run(substrate)
    overlap = payload["rosters"]["seaad"]
    assert overlap["regions"] == ["DFC", "MTG"]
    assert overlap["matrix"] == [[3, 2], [2, 3]]
    assert overlap["n_donors_union"] == 4
    assert overlap["n_donor_rows_total"] == 6
    matrix = payload["results"]["mean_expression"]["region_matrix"]
    assert matrix["regions"] == ["DFC", "MTG"]
    assert matrix["matrix"][0][1] == pytest.approx(-1.0)


# --------------------------------------------------------------------------- #
# the null
# --------------------------------------------------------------------------- #
def test_null_draws_are_seeded_and_reproducible(substrate, tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _run(substrate, out_dir=first)
    _run(substrate, out_dir=second)
    a = np.load(first / "data_profile_transport_nulls.npz")
    b = np.load(second / "data_profile_transport_nulls.npz")
    assert sorted(a.files) == sorted(b.files)
    assert len(a.files) == len(mod.REDUCTIONS) * 2
    for key in a.files:
        assert np.array_equal(a[key], b[key])
        assert a[key].shape == (1000,)


def test_a_different_seed_moves_the_null(substrate, tmp_path):
    first = tmp_path / "seed42"
    other = tmp_path / "seed7"
    _run(substrate, out_dir=first)
    _run(substrate, out_dir=other, seed=[7])
    a = np.load(first / "data_profile_transport_nulls.npz")
    b = np.load(other / "data_profile_transport_nulls.npz")
    assert not np.array_equal(a["mean_expression__DFC"], b["mean_expression__DFC"])


def test_n_perm_below_the_minimum_raises(substrate):
    with pytest.raises(ValueError, match="n_perm must be >= "):
        mod.main(_args(substrate, n_perm=[999]))


# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #
def test_cell_type_set_asymmetry_raises(substrate, tmp_path):
    """A region scored on fewer cell types raises through the fill=None alignment."""
    short = tmp_path / "short"
    _write_root(
        short / "DFC",
        ["D1", "D2", "D3"],
        _descending()[: N_CT - 1],
        _descending()[: N_CT - 1],
    )
    args = _args(substrate, regions=["DFC"])
    args.seaad_root = short
    with pytest.raises(CorruptInputError, match="cell-type set mismatch"):
        mod.main(args)


def test_gene_panel_disagreement_raises(substrate, tmp_path):
    wide = tmp_path / "wide"
    _write_root(
        wide / "DFC", ["D1", "D2", "D3"], _descending(), _descending(), n_genes=N_GENES + 1
    )
    args = _args(substrate, regions=["DFC"])
    args.seaad_root = wide
    with pytest.raises(CorruptInputError, match="reduces over a gene axis"):
        mod.main(args)


def test_non_finite_input_raises_naming_the_root(substrate, tmp_path):
    dirty = tmp_path / "dirty"
    _write_root(dirty / "DFC", ["D1", "D2", "D3"], _descending(), _descending())
    payload = torch.load(dirty / "DFC" / "D2.pt", weights_only=False)
    payload["pseudobulk"][0, 0] = float("nan")
    torch.save(payload, dirty / "DFC" / "D2.pt")
    args = _args(substrate, regions=["DFC"])
    args.seaad_root = dirty
    with pytest.raises(CorruptInputError, match="non-finite value"):
        mod.main(args)


def test_empty_root_raises(substrate, tmp_path):
    empty = tmp_path / "empty"
    (empty / "DFC").mkdir(parents=True)
    args = _args(substrate, regions=["DFC"])
    args.seaad_root = empty
    with pytest.raises(CorruptInputError, match="no per-subject .pt files"):
        mod.main(args)


def test_single_donor_root_raises(substrate, tmp_path):
    lonely = tmp_path / "lonely"
    _write_root(lonely / "DFC", ["D1"], _descending(), _descending(), multipliers=(1.0,))
    args = _args(substrate, regions=["DFC"])
    args.seaad_root = lonely
    with pytest.raises(CorruptInputError, match="at least 2"):
        mod.main(args)


def test_missing_field_raises_naming_the_file(substrate, tmp_path):
    """A ``.pt`` without the field a reduction reads is a different artifact."""
    partial = tmp_path / "partial"
    _write_root(partial / "DFC", ["D1", "D2", "D3"], _descending(), _descending())
    payload = torch.load(partial / "DFC" / "D1.pt", weights_only=False)
    del payload["cell_counts"]
    torch.save(payload, partial / "DFC" / "D1.pt")
    args = _args(substrate, regions=["DFC"])
    args.seaad_root = partial
    with pytest.raises(KeyError, match=r"D1\.pt carries no 'cell_counts' tensor"):
        mod.main(args)


def test_wrong_rank_field_raises_before_it_is_reduced(substrate, tmp_path):
    """A field stacked to the wrong rank must not be reduced over the wrong axis."""
    flat = tmp_path / "flat"
    (flat / "DFC").mkdir(parents=True)
    for root in (flat, flat / "DFC"):
        for donor in ("D1", "D2", "D3"):
            torch.save(
                {
                    "pseudobulk": torch.from_numpy(_descending()).float(),
                    "cell_counts": torch.from_numpy(_descending()).long(),
                },
                root / f"{donor}.pt",
            )
    args = _args(substrate, regions=["DFC"], reductions=["mean_expression"])
    args.rosmap_root = flat
    args.seaad_root = flat
    with pytest.raises(CorruptInputError, match="stacked to 2 axes"):
        mod.main(args)


def test_duplicate_region_raises(substrate):
    args = _args(substrate, regions=["DFC"])
    args.regions = ["DFC", "DFC"]
    with pytest.raises(ValueError, match="--regions contains duplicate"):
        mod.main(args)


def test_duplicate_reduction_raises(substrate):
    args = _args(substrate)
    args.reductions = ["mean_expression", "mean_expression"]
    with pytest.raises(ValueError, match="--reductions contains duplicate"):
        mod.main(args)


def test_truncated_support_raises_before_the_file_is_written(substrate, tmp_path):
    """A comparison scored on fewer than the full roster must not reach the output."""
    short = tmp_path / "short"
    out = tmp_path / "short_out"
    _write_root(
        short, ["R1", "R2", "R3"], _ascending()[: N_CT - 1], _descending()[: N_CT - 1]
    )
    _write_root(
        short / "DFC",
        ["D1", "D2", "D3"],
        _descending()[: N_CT - 1],
        _descending()[: N_CT - 1],
    )
    args = _args(substrate, regions=["DFC"], out_dir=out)
    args.rosmap_root = short
    args.seaad_root = short
    with pytest.raises(mod.DegenerateResultError):
        mod.main(args)
    assert not (out / "data_profile_transport.json").exists()
