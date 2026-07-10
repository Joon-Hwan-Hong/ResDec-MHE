"""Light end-to-end test for ``run_seaad_replication.py`` (Task 5.1).

Drives ``main`` on a synthetic ``SeaadCohort``-like object (monkeypatched
``from_config``) + a tiny frozen-substrate CSV so the 6-cell matrix runs to
completion and writes its outputs. Estimand correctness is covered by
``tests/unit/analysis/replication/test_sign_concordance.py``; this test only
checks the driver wiring (matrix cells, files, JSON keys).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "run_seaad_replication.py"
)

CELL_TYPES = ["CTa", "CTb"]
GENES = ["Ga", "Gb"]


@pytest.fixture(scope="module")
def mod():
    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    spec = importlib.util.spec_from_file_location("run_seaad_replication", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_seaad_replication"] = module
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
    """Frozen substrate over pairs present in the fake cohort's axes."""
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


_CONCORDANCE_KEYS = {
    "n_pairs_total",
    "n_evaluable_all",
    "n_concordant_all",
    "concordance_all",
    "n_evaluable_interp",
    "n_concordant_interp",
    "concordance_interp",
    "n_seaad_nan",
}


def test_driver_runs_and_writes_outputs(mod, tmp_path, monkeypatch):
    frozen_path = tmp_path / "frozen_substrate.csv"
    _write_frozen(frozen_path)
    out_dir = tmp_path / "seaad_out"

    fake = _FakeCohort(seed=1)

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
            "--n-jobs", "1",
        ]
    )

    # Summary structure: 6 matrix cells, primary flagged.
    assert summary["region"] == "DFC"
    assert summary["n_frozen_pairs"] == 2
    assert len(summary["cells"]) == 6
    primaries = [c for c in summary["cells"] if c["is_primary"]]
    assert len(primaries) == 1
    assert primaries[0]["outcome"] == "harmonized_composite"
    assert primaries[0]["pathology"] == "neuropath_gpath_mirror"

    # Every cell carries a full concordance dict + provenance counts.
    for cell in summary["cells"]:
        assert _CONCORDANCE_KEYS <= set(cell["concordance"].keys())
        assert cell["n_subj"] == 40
        assert cell["concordance"]["n_pairs_total"] == 2
        assert Path(cell["signs_csv"]).is_file()

    # JSON written to disk with the same 6 cells + keys.
    summary_json = out_dir / "replication_observed_DFC.json"
    assert summary_json.is_file()
    on_disk = json.loads(summary_json.read_text())
    assert len(on_disk["cells"]) == 6
    for cell in on_disk["cells"]:
        assert _CONCORDANCE_KEYS <= set(cell["concordance"].keys())

    # One signs CSV per cell (6), each with the per-pair fit schema.
    signs_files = sorted(out_dir.glob("signs_DFC_*.csv"))
    assert len(signs_files) == 6
    first = pd.read_csv(signs_files[0])
    assert list(first.columns) == [
        "cell_type",
        "gene",
        "effect_sign",
        "beta_interaction",
        "beta_interaction_ci_lo_95",
        "beta_interaction_ci_hi_95",
        "n_used",
    ]
    assert len(first) == 2  # the 2 frozen pairs


def test_driver_primary_cell_recovers_planted_sign(mod, tmp_path, monkeypatch):
    """The PRIMARY cell's signs CSV recovers the planted POSITIVE interaction on
    (CTb, Gb) as effect_sign == +1. The fake cohort's series are indexed in a
    shuffled row order relative to the pseudobulk, so the driver's
    reindex(subject_ids) is load-bearing end-to-end: without it, cogn/path would
    be misaligned to the pseudobulk rows and the planted sign would not recover."""
    frozen_path = tmp_path / "frozen_substrate.csv"
    _write_frozen(frozen_path)
    out_dir = tmp_path / "seaad_out"

    fake = _FakeCohort(seed=3)
    # The adapter series are genuinely in a non-trivial (shuffled) row order, so
    # a missing/no-op reindex in the driver would misalign them.
    _, subject_ids, _, _ = fake.pseudobulk()
    assert list(fake.outcome("harmonized_composite").index) != subject_ids

    class _FakeSeaad:
        @staticmethod
        def from_config(config_path, *, region, root=None, n_jobs=None):
            return fake

    monkeypatch.setattr(mod, "SeaadCohort", _FakeSeaad)

    mod.main(
        [
            "--region", "DFC",
            "--config", str(tmp_path / "unused.yaml"),
            "--frozen", str(frozen_path),
            "--out-dir", str(out_dir),
            "--n-jobs", "1",
        ]
    )

    primary_csv = (
        out_dir / "signs_DFC_harmonized_composite_neuropath_gpath_mirror.csv"
    )
    assert primary_csv.is_file()
    signs = pd.read_csv(primary_csv).set_index(["cell_type", "gene"])
    assert signs.loc[("CTb", "Gb"), "effect_sign"] == 1.0
    assert signs.loc[("CTb", "Gb"), "beta_interaction"] > 0
