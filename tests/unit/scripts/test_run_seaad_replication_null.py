"""Light end-to-end test for ``run_seaad_replication_null.py`` (Task 5.3).

Drives ``main`` on a synthetic ``SeaadCohort``-like object (monkeypatched
``from_config``) + a tiny frozen-substrate CSV with a small ``--n-perm`` so the
6-cell matrix runs the composition-matched null to completion and writes its
JSON. Null correctness (projection == OLS, add-one p, within-stratum permute) is
covered by ``tests/unit/analysis/cohort_inference/test_composition_matched_null.py``;
this test only checks the driver wiring (matrix cells, primary flag, JSON keys).
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT
    / "scripts"
    / "resdec_mhe"
    / "resilience_ops"
    / "run_seaad_replication_null.py"
)

CELL_TYPES = ["CTa", "CTb"]
GENES = ["Ga", "Gb"]


@pytest.fixture(scope="module")
def mod():
    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    spec = importlib.util.spec_from_file_location(
        "run_seaad_replication_null", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_seaad_replication_null"] = module
    spec.loader.exec_module(module)
    return module


class _FakeCohort:
    """Minimal Cohort-like object exposing the 3 methods the driver calls."""

    def __init__(self, *, seed: int = 0, n_subj: int = 40) -> None:
        rng = np.random.default_rng(seed)
        self._subject_ids = [f"D{i:03d}" for i in range(n_subj)]
        self._pb = rng.standard_normal((n_subj, len(CELL_TYPES), len(GENES)))
        # Plant a strong POSITIVE interaction on (CTb, Gb) for the primary
        # outcome/pathology so that pair is evaluable and its sign recovers;
        # others are noise. Values are position-aligned to the pseudobulk rows.
        path0 = rng.standard_normal(n_subj)
        cogn0 = (
            0.3 * path0
            + 2.0 * path0 * self._pb[:, 1, 1]
            + rng.standard_normal(n_subj) * 0.5
        )
        # Index the adapter series in a SHUFFLED row order (each label still maps
        # to its own value) so ONLY the driver's reindex(subject_ids) realigns
        # them to the pseudobulk rows. If the series were already in subject_ids
        # order the reindex would be a no-op that hides a missing/wrong reindex.
        perm = rng.permutation(n_subj)
        idx = pd.Index([self._subject_ids[p] for p in perm], name="subject_id")

        def _series(values):
            return pd.Series(np.asarray(values)[perm], index=idx)

        self._outcomes = {
            "harmonized_composite": _series(cogn0),
            "casi": _series(rng.standard_normal(n_subj)),
            "mmse": _series(rng.standard_normal(n_subj)),
        }
        self._pathologies = {
            "neuropath_gpath_mirror": _series(path0),
            "cps": _series(rng.standard_normal(n_subj)),
        }

    def pseudobulk(self):
        return (self._pb, list(self._subject_ids), list(CELL_TYPES), list(GENES))

    def outcome(self, name):
        return self._outcomes[name]

    def pathology(self, name):
        return self._pathologies[name]


def _write_frozen(path: Path) -> pd.DataFrame:
    """Frozen substrate over pairs present in the fake cohort's axes.

    Carries the 4 columns ``composition_matched_null`` requires: cell_type,
    gene, effect_sign, sign_interpretable.
    """
    frozen = pd.DataFrame(
        {
            "cell_type": ["CTa", "CTb"],
            "gene": ["Ga", "Gb"],
            "effect_sign": [-1.0, 1.0],
            "sign_interpretable": [True, True],
        }
    )
    frozen.to_csv(path, index=False)
    return frozen


# Keys every cell must carry from composition_matched_null (obs + null counts).
_NULL_KEYS = {
    "obs_count_all",
    "obs_count_interp",
    "n_valid_all",
    "n_valid_interp",
    "obs_concordance_all",
    "obs_concordance_interp",
    "null_mean_all",
    "null_mean_interp",
    "null_q05",
    "null_q50",
    "null_q95",
    "null_q05_all",
    "null_q50_all",
    "null_q95_all",
    "p_all",
    "p_interp",
    "n_perm",
    "n_strata_effective",
    "n_donors_included",
    "seed",
}

_CELL_KEYS = ["harmonized_composite", "casi", "mmse"]
_PATH_KEYS = ["neuropath_gpath_mirror", "cps"]


def _run(mod, tmp_path, monkeypatch, *, seed_cohort=1, n_perm=50):
    tmp_path.mkdir(parents=True, exist_ok=True)
    frozen_path = tmp_path / "frozen_substrate.csv"
    _write_frozen(frozen_path)
    out_dir = tmp_path / "seaad_out"

    fake = _FakeCohort(seed=seed_cohort)

    class _FakeSeaad:
        @staticmethod
        def from_config(config_path, *, region, root=None, n_jobs=None):
            return fake

    monkeypatch.setattr(mod, "SeaadCohort", _FakeSeaad)

    summary = mod.main(
        [
            "--region", "DFC",
            "--config", str(tmp_path / "unused.yaml"),
            "--frozen", str(frozen_path),
            "--out-dir", str(out_dir),
            "--n-perm", str(n_perm),
            "--n-strata", "4",
            "--seed", "7",
        ]
    )
    return summary, out_dir


def test_driver_runs_and_writes_null_json(mod, tmp_path, monkeypatch):
    summary, out_dir = _run(mod, tmp_path, monkeypatch, n_perm=50)

    # Top-level provenance.
    assert summary["region"] == "DFC"
    assert summary["n_perm"] == 50
    assert summary["n_strata"] == 4
    assert summary["seed"] == 7
    assert summary["n_subj"] == 40

    # 6 matrix cells, keyed by "<outcome>__<pathology>".
    cells = summary["cells"]
    expected_keys = {
        f"{o}__{p}" for o in _CELL_KEYS for p in _PATH_KEYS
    }
    assert set(cells.keys()) == expected_keys
    assert len(cells) == 6

    # is_primary set on exactly the harmonized_composite x neuropath_gpath_mirror.
    primaries = [k for k, c in cells.items() if c["is_primary"]]
    assert primaries == ["harmonized_composite__neuropath_gpath_mirror"]

    for key, cell in cells.items():
        # Full null dict present (obs + null counts) plus is_primary.
        assert _NULL_KEYS <= set(cell.keys())
        assert "is_primary" in cell
        # p-values are proper probabilities in [0, 1].
        assert 0.0 <= cell["p_interp"] <= 1.0
        assert 0.0 <= cell["p_all"] <= 1.0
        # Counts present and coherent (concordant <= evaluable denominator).
        assert cell["n_perm"] == 50
        assert cell["n_donors_included"] <= 40
        assert 0 <= cell["obs_count_interp"] <= cell["n_valid_interp"]
        assert 0 <= cell["obs_count_all"] <= cell["n_valid_all"]

    # JSON written to disk with the same 6 cells + keys.
    summary_json = out_dir / "replication_null_DFC.json"
    assert summary_json.is_file()
    on_disk = json.loads(summary_json.read_text())
    assert set(on_disk["cells"].keys()) == expected_keys
    for cell in on_disk["cells"].values():
        assert _NULL_KEYS <= set(cell.keys())
        assert isinstance(cell["is_primary"], bool)


def test_primary_cell_evaluable_and_deterministic(mod, tmp_path, monkeypatch):
    """The PRIMARY cell has a non-empty interpretable denominator (the planted
    (CTb, Gb) pair is well-conditioned) and the null is reproducible under the
    fixed seed. The fake cohort's series are shuffled relative to the pseudobulk,
    so the driver's reindex(subject_ids) is load-bearing end-to-end."""
    # Adapter series genuinely in a non-trivial (shuffled) row order.
    fake = _FakeCohort(seed=3)
    _, subject_ids, _, _ = fake.pseudobulk()
    assert list(fake.outcome("harmonized_composite").index) != subject_ids

    summary_a, _ = _run(mod, tmp_path / "a", monkeypatch, seed_cohort=3, n_perm=64)
    summary_b, _ = _run(mod, tmp_path / "b", monkeypatch, seed_cohort=3, n_perm=64)

    primary = summary_a["cells"]["harmonized_composite__neuropath_gpath_mirror"]
    assert primary["is_primary"] is True
    assert primary["n_valid_interp"] >= 1
    assert not math.isnan(primary["obs_concordance_interp"])

    # Deterministic given the seed: identical p-values across two runs.
    primary_b = summary_b["cells"]["harmonized_composite__neuropath_gpath_mirror"]
    assert primary["p_interp"] == primary_b["p_interp"]
    assert primary["p_all"] == primary_b["p_all"]


def test_outcomes_override_moves_the_is_primary_FLAG_too(mod, tmp_path, monkeypatch):
    """``--outcomes`` must relabel the primary cell, not only select which cells run.

    The defect this guards is a half-threaded override: ``main`` computes the primary
    cell from the overridden list and the worker keeps comparing against the
    module-level ``PRIMARY_CELL``, so under an override NO cell is flagged primary.
    Every value in the file is still correct, which is what makes it dangerous: the
    numbers look fine and any consumer that selects the primary cell by flag instead of
    by key silently finds nothing. ``make_replication_report`` does exactly that and
    died with StopIteration on a real corrected-arm run.

    The observed driver (``run_seaad_replication.py``) already takes ``primary_cell``
    and passes it from ``main``; this asserts the null driver matches, because the two
    files' cells are read side by side.
    """
    frozen_path = tmp_path / "frozen_substrate.csv"
    _write_frozen(frozen_path)
    out_dir = tmp_path / "seaad_out"
    fake = _FakeCohort(seed=1)
    fake._outcomes["casi_alt"] = fake._outcomes["casi"]

    class _FakeSeaad:
        @staticmethod
        def from_config(config_path, *, region, root=None, n_jobs=None):
            return fake

    monkeypatch.setattr(mod, "SeaadCohort", _FakeSeaad)

    summary = mod.main(
        [
            "--region", "DFC",
            "--config", str(tmp_path / "unused.yaml"),
            "--frozen", str(frozen_path),
            "--out-dir", str(out_dir),
            "--n-perm", "50",
            "--seed", "7",
            "--outcomes", "casi_alt",
        ]
    )

    flagged = [k for k, v in summary["cells"].items() if v["is_primary"]]
    assert flagged == ["casi_alt__neuropath_gpath_mirror"], (
        f"expected the overridden outcome to carry the primary flag, got {flagged}"
    )
    # And the shipped default must be untouched: no override, flag on harmonized_composite.
    default_summary, _ = _run(mod, tmp_path / "dflt", monkeypatch, n_perm=50)
    assert [k for k, v in default_summary["cells"].items() if v["is_primary"]] == [
        "harmonized_composite__neuropath_gpath_mirror"
    ]
