"""Light tests for ``run_seaad_pooling.py`` (Phase 6.1).

Covers the z-standardized frozen-pair fit helper (finite estimate on a
well-conditioned pair; SIGN invariance vs a raw ``_fit_one_pair``) and drives
``main`` end-to-end on synthetic ROSMAP + SEA-AD cohorts (monkeypatched
``from_config``) + a tiny frozen table, asserting the pooling CSV + JSON with its
aggregate block are written. The pooling MATH is covered by
``tests/unit/analysis/replication/test_pooling.py``.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analysis.cohort_inference.interaction_term_de import _fit_one_pair

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "run_seaad_pooling.py"
)

CELL_TYPES = ["CTa", "CTb"]
GENES = ["Ga", "Gb"]


@pytest.fixture(scope="module")
def mod():
    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    spec = importlib.util.spec_from_file_location("run_seaad_pooling", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_seaad_pooling"] = module
    spec.loader.exec_module(module)
    return module


class _FakeCohort:
    """Cohort-like object serving one (outcome_name, pathology_name) pair.

    Plants a NEGATIVE interaction on (CTa, Ga) and a POSITIVE one on (CTb, Gb).
    The per-subject series are indexed in a SHUFFLED row order relative to the
    pseudobulk so the driver's ``reindex(subject_ids)`` is load-bearing.
    """

    def __init__(self, *, outcome_name, pathology_name, seed=0, n_subj=60):
        rng = np.random.default_rng(seed)
        self._outcome_name = outcome_name
        self._pathology_name = pathology_name
        self._subject_ids = [f"D{i:03d}" for i in range(n_subj)]
        self._pb = rng.standard_normal((n_subj, len(CELL_TYPES), len(GENES)))
        path0 = rng.standard_normal(n_subj)
        cogn0 = (
            0.3 * path0
            - 2.0 * path0 * self._pb[:, 0, 0]  # (CTa, Ga): negative
            + 2.0 * path0 * self._pb[:, 1, 1]  # (CTb, Gb): positive
            + rng.standard_normal(n_subj) * 0.4
        )
        perm = rng.permutation(n_subj)
        idx = pd.Index([self._subject_ids[p] for p in perm], name="subject_id")

        def _series(values):
            return pd.Series(np.asarray(values)[perm], index=idx)

        self._outcome_series = _series(cogn0)
        self._pathology_series = _series(path0)

    def pseudobulk(self):
        return (self._pb, list(self._subject_ids), list(CELL_TYPES), list(GENES))

    def outcome(self, name):
        assert name == self._outcome_name, name
        return self._outcome_series

    def pathology(self, name):
        assert name == self._pathology_name, name
        return self._pathology_series


def _write_frozen(path: Path) -> pd.DataFrame:
    """Tiny frozen table: two present pairs + one absent (CTz, GHOST)."""
    frozen = pd.DataFrame(
        {
            "cell_type": ["CTa", "CTb", "CTz"],
            "gene": ["Ga", "Gb", "GHOST"],
        }
    )
    frozen.to_csv(path, index=False)
    return frozen


# ---- fit_pairs_z ----------------------------------------------------------


def test_fit_pairs_z_finite_for_well_conditioned(mod):
    rng = np.random.default_rng(11)
    n_subj = 60
    pb = rng.standard_normal((n_subj, len(CELL_TYPES), len(GENES)))
    path = rng.standard_normal(n_subj)
    cogn = 0.3 * path + 2.0 * path * pb[:, 1, 1] + rng.standard_normal(n_subj) * 0.4
    frozen = pd.DataFrame({"cell_type": ["CTa", "CTb"], "gene": ["Ga", "Gb"]})

    out = mod.fit_pairs_z(pb, list(CELL_TYPES), list(GENES), cogn, path, frozen)
    assert list(out.columns) == ["cell_type", "gene", "beta", "se", "n_used"]
    row = out[(out.cell_type == "CTb") & (out.gene == "Gb")].iloc[0]
    assert np.isfinite(row["beta"])
    assert np.isfinite(row["se"]) and row["se"] > 0
    assert row["n_used"] == n_subj


def test_fit_pairs_z_sign_matches_raw_fit(mod):
    """z-standardization is sign-preserving: the z-fit's interaction sign equals
    a RAW ``_fit_one_pair`` on the identical (fully-finite) data, for both a
    planted-negative and a planted-positive pair."""
    rng = np.random.default_rng(5)
    n_subj = 60
    pb = rng.standard_normal((n_subj, len(CELL_TYPES), len(GENES)))
    path = rng.standard_normal(n_subj)
    cogn = (
        0.3 * path
        - 2.0 * path * pb[:, 0, 0]
        + 2.0 * path * pb[:, 1, 1]
        + rng.standard_normal(n_subj) * 0.4
    )
    frozen = pd.DataFrame({"cell_type": ["CTa", "CTb"], "gene": ["Ga", "Gb"]})
    z = mod.fit_pairs_z(
        pb, list(CELL_TYPES), list(GENES), cogn, path, frozen
    ).set_index(["cell_type", "gene"])

    for ct_idx, g_idx, ct, g in [(0, 0, "CTa", "Ga"), (1, 1, "CTb", "Gb")]:
        raw = _fit_one_pair(
            ct_name=ct, gene_name=g, cogn=cogn, path=path, gene_vec=pb[:, ct_idx, g_idx]
        )
        zbeta = z.loc[(ct, g), "beta"]
        assert np.isfinite(zbeta) and np.isfinite(raw["beta_interaction"])
        assert np.sign(zbeta) == np.sign(raw["beta_interaction"])

    # Planted directions recovered on the z-scale.
    assert z.loc[("CTa", "Ga"), "beta"] < 0
    assert z.loc[("CTb", "Gb"), "beta"] > 0


def test_fit_pairs_z_absent_pair_is_nan_row(mod):
    rng = np.random.default_rng(9)
    n_subj = 40
    pb = rng.standard_normal((n_subj, len(CELL_TYPES), len(GENES)))
    path = rng.standard_normal(n_subj)
    cogn = rng.standard_normal(n_subj)
    frozen = pd.DataFrame(
        {"cell_type": ["CTa", "CTz"], "gene": ["Ga", "GHOST"]}
    )
    out = mod.fit_pairs_z(pb, list(CELL_TYPES), list(GENES), cogn, path, frozen)
    ghost = out.iloc[1]
    assert ghost["cell_type"] == "CTz"
    assert np.isnan(ghost["beta"]) and np.isnan(ghost["se"])
    assert ghost["n_used"] == 0


# ---- main end-to-end ------------------------------------------------------

_AGG_KEYS = {
    "n_pairs_total",
    "n_pairs_pooled",
    "i2_median",
    "i2_q25",
    "i2_q75",
    "n_heterogeneous",
    "frac_heterogeneous",
    "n_directional_evaluable",
    "n_directional_concordant",
    "directional_agreement",
    "forest",
}


def test_main_runs_and_writes_pooling_outputs(mod, tmp_path, monkeypatch):
    frozen_path = tmp_path / "frozen_substrate.csv"
    frozen = _write_frozen(frozen_path)
    out_dir = tmp_path / "pooling_out"

    rosmap_fake = _FakeCohort(
        outcome_name="cogn_global", pathology_name="gpath", seed=1, n_subj=60
    )
    seaad_fake = _FakeCohort(
        outcome_name="harmonized_composite",
        pathology_name="neuropath_gpath_mirror",
        seed=2,
        n_subj=40,
    )

    # Series are genuinely shuffled relative to the pseudobulk order, so the
    # driver's reindex(subject_ids) is load-bearing.
    _, subject_ids, _, _ = rosmap_fake.pseudobulk()
    assert list(rosmap_fake.outcome("cogn_global").index) != subject_ids

    class _FakeRosmap:
        @staticmethod
        def from_config(config_path, *, root=None, n_jobs=None):
            return rosmap_fake

    class _FakeSeaad:
        @staticmethod
        def from_config(config_path, *, region, root=None, n_jobs=None):
            return seaad_fake

    monkeypatch.setattr(mod, "RosmapCohort", _FakeRosmap)
    monkeypatch.setattr(mod, "SeaadCohort", _FakeSeaad)

    summary = mod.main(
        [
            "--region", "DFC",
            "--config", str(tmp_path / "unused_seaad.yaml"),
            "--rosmap-config", str(tmp_path / "unused_rosmap.yaml"),
            "--frozen", str(frozen_path),
            "--out-dir", str(out_dir),
        ]
    )

    # Top-level structure.
    assert summary["region"] == "DFC"
    assert summary["rosmap_outcome"] == "cogn_global"
    assert summary["seaad_outcome"] == "harmonized_composite"
    assert summary["n_frozen_pairs"] == len(frozen)
    assert len(summary["pairs"]) == len(frozen)

    # Aggregate block present with all keys.
    agg = summary["aggregate"]
    assert _AGG_KEYS <= set(agg.keys())
    assert agg["n_pairs_total"] == 3
    # Two present pairs pooled (k == 2); the absent (CTz, GHOST) is not.
    assert agg["n_pairs_pooled"] == 2
    # Both present pairs planted with the SAME sign in both cohorts -> full
    # directional agreement over the 2 evaluable pairs.
    assert agg["n_directional_evaluable"] == 2
    assert agg["directional_agreement"] == 1.0
    # Forest arrays aligned to all frozen pairs.
    assert len(agg["forest"]["rosmap_beta"]) == 3
    assert len(agg["forest"]["beta_pool"]) == 3

    # Per-pair records carry the pooled fields.
    for rec in summary["pairs"]:
        for key in ("rosmap_beta", "seaad_beta", "beta_pool", "ci_lo", "ci_hi",
                    "I2", "p_het", "k"):
            assert key in rec
    pooled = [r for r in summary["pairs"] if r["k"] == 2]
    assert len(pooled) == 2
    for rec in pooled:
        assert np.isfinite(rec["beta_pool"])
        assert rec["ci_lo"] <= rec["beta_pool"] <= rec["ci_hi"]

    # JSON on disk round-trips with the same cells + aggregate keys.
    json_path = out_dir / "pooling_DFC.json"
    assert json_path.is_file()
    on_disk = json.loads(json_path.read_text())
    assert len(on_disk["pairs"]) == 3
    assert _AGG_KEYS <= set(on_disk["aggregate"].keys())

    # CSV on disk with the per-pair pooling schema.
    csv_path = out_dir / "pooling_DFC.csv"
    assert csv_path.is_file()
    csv = pd.read_csv(csv_path)
    assert list(csv.columns) == [
        "cell_type",
        "gene",
        "rosmap_beta",
        "rosmap_se",
        "seaad_beta",
        "seaad_se",
        "beta_pool",
        "se_pool",
        "ci_lo",
        "ci_hi",
        "Q",
        "tau2",
        "I2",
        "p_het",
        "k",
    ]
    assert len(csv) == 3


def test_seaad_outcome_override_reaches_the_FIT_not_just_the_provenance(
    mod, tmp_path, monkeypatch
):
    """``--seaad-outcome`` must change which series is FIT, not only what is recorded.

    The laziest wrong implementation accepts the flag, writes it into the summary's
    ``seaad_outcome`` field, and leaves ``_fit_cohort_betas`` reading the module-level
    ``SEAAD_OUTCOME``. That version pools the UNCORRECTED outcome while labelling the
    result corrected, which is worse than not having the flag at all: the numbers and
    the label disagree and nothing on disk reveals it.

    ``_FakeCohort.outcome`` asserts the name it is handed, so a fake built for the
    corrected outcome raises if the fit still asks for the uncorrected one. The
    provenance assertion alone would pass against the lazy version, which is why both
    are here.
    """
    frozen_path = tmp_path / "frozen_substrate.csv"
    _write_frozen(frozen_path)
    out_dir = tmp_path / "pooling_copath"
    corrected = "harmonized_composite_copath"

    rosmap_fake = _FakeCohort(
        outcome_name="cogn_global", pathology_name="gpath", seed=1, n_subj=60
    )
    seaad_fake = _FakeCohort(
        outcome_name=corrected,
        pathology_name="neuropath_gpath_mirror",
        seed=2,
        n_subj=40,
    )

    class _FakeRosmap:
        @staticmethod
        def from_config(config_path, *, root=None, n_jobs=None):
            return rosmap_fake

    class _FakeSeaad:
        @staticmethod
        def from_config(config_path, *, region, root=None, n_jobs=None):
            return seaad_fake

    monkeypatch.setattr(mod, "RosmapCohort", _FakeRosmap)
    monkeypatch.setattr(mod, "SeaadCohort", _FakeSeaad)

    summary = mod.main(
        [
            "--region", "MTG",
            "--config", str(tmp_path / "unused_seaad.yaml"),
            "--rosmap-config", str(tmp_path / "unused_rosmap.yaml"),
            "--frozen", str(frozen_path),
            "--out-dir", str(out_dir),
            "--seaad-outcome", corrected,
        ]
    )

    assert summary["seaad_outcome"] == corrected
    assert json.loads((out_dir / "pooling_MTG.json").read_text())[
        "seaad_outcome"
    ] == corrected
    # The ROSMAP side is the fixed anchor and must NOT move with the override.
    assert summary["rosmap_outcome"] == "cogn_global"
    assert summary["aggregate"]["n_pairs_pooled"] == 2


def test_seaad_outcome_defaults_to_the_uncorrected_construct(mod):
    """Omitting the flag must leave the shipped default in place.

    Guards the opposite failure: a required flag, or a default silently changed to the
    corrected construct, would retroactively alter what every existing pooling_*.json
    on disk means.
    """
    assert mod.SEAAD_OUTCOME == "harmonized_composite"
