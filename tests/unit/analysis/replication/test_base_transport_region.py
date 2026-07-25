"""Region-scoped SEA-AD base map for the whole-model consumers.

The whole-model consumers compose ``y_hat = y_base + f_hat_1`` by looking the base up
per donor, and a missing donor is not uniformly loud: ``run_loco_zero_out`` defaults
to NaN (``tabpfn_outer_map.get(sid, np.nan)``), ``run_structural_floor`` raises
KeyError, and the CCC composite path raises only when its map is non-empty (see the
survey in ``run_base_transport``'s module docstring). These tests therefore pin the
properties that make a short or mixed-up map impossible to write in the first place:
region- and bracket-scoped output directories, ``val_subject_ids`` covering the
region's FULL donor roster rather than the scored (finite-outcome) subset, each
region's maps carrying THAT region's donor ids, and a fold context whose label
scramble matches the tree it is filed under.

GPU-free: the TabPFN factory and ``predict_with_sigma`` are monkeypatched, and the
SEA-AD cohort adapter / pseudobulk loader are faked, so no model or real data is
touched.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.resdec_mhe.resilience_ops import run_base_transport
from src.analysis.replication import base_transport

_N_FLAT = 148_335
_N_CT = 31
_N_GENES = 4785
_CONSUMER_KEYS = {
    "val_subject_ids", "y_true", "y_tabpfn", "sigma_tabpfn", "train_n",
}


class _ContextSensitiveReg:
    """Stub whose prediction depends on BOTH fitted context arrays, order included.

    A ``fit``-discards-its-arguments stub cannot detect a corrupted context: the raw
    bracket forwards the query untouched and the light bracket standardizes the query
    with its OWN scaler (``base_transport.standardize_bracket``), so no context
    statistic reaches a prediction unless the regressor carries it there. The three
    terms below make a corrupted ``X_ctx``, a reordered ``X_ctx`` row, a corrupted
    ``y_ctx`` and a reordered ``y_ctx`` all observable in the written npz.
    """

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.x_sum = float(X.sum())
        self.x_rowmix = float(X.sum(axis=1) @ np.arange(1, X.shape[0] + 1))
        self.y_mix = float(y @ np.arange(1, y.shape[0] + 1))
        return self


def _write_top_k_json(top_k_dir, fold_idx, indices):
    payload = {
        "fold": fold_idx,
        "top_k": 2000,
        "n_features_total": _N_FLAT,
        "indices": list(indices),
        "seed": 42,
    }
    (top_k_dir / f"top_2000_features_fold{fold_idx}.json").write_text(
        json.dumps(payload)
    )


@pytest.fixture
def region_setup(tmp_path, monkeypatch):
    """Fake ROSMAP context loaders + top-k JSONs + a monkeypatched TabPFN."""
    ctx_ids = [f"R{i}" for i in range(6)]
    splits = {
        "folds": [{"train": list(ctx_ids), "val": []} for _ in range(5)],
        "holdout_test": [],
    }

    rng = np.random.default_rng(0)
    ctx_features = {sid: rng.random(_N_FLAT).astype(np.float32) for sid in ctx_ids}

    def fake_load_flat_features(precomputed_dir, subject_ids):
        return {s: ctx_features[s] for s in subject_ids if s in ctx_features}

    def fake_load_targets(meta_csv, subject_ids, target_col="cogn_global"):
        return {s: float(i) for i, s in enumerate(subject_ids)}

    def fake_factory(**kwargs):
        return _ContextSensitiveReg()

    def fake_predict(reg, X):
        X = np.asarray(X)
        pred = X.sum(axis=1) + reg.x_sum + reg.x_rowmix + reg.y_mix
        sigma = np.full(len(X), 0.5) + 0.001 * reg.y_mix
        return pred, sigma

    monkeypatch.setattr(
        run_base_transport, "load_flat_features", fake_load_flat_features
    )
    monkeypatch.setattr(run_base_transport, "load_targets", fake_load_targets)
    monkeypatch.setattr(run_base_transport, "build_regressor", fake_factory)
    monkeypatch.setattr(base_transport, "predict_with_sigma", fake_predict)

    top_k_dir = tmp_path / "canonical"
    top_k_dir.mkdir()
    for f in range(5):
        _write_top_k_json(top_k_dir, f, list(range(f * 8, f * 8 + 8)))

    roster = ["H20.33.001", "H20.33.017", "H20.33.026", "H21.33.002", "H21.33.045"]
    return {
        "splits": splits,
        "top_k_dir": top_k_dir,
        "query_flat": rng.random((len(roster), _N_FLAT)),
        "roster": roster,
        "y_true": np.array([0.5, np.nan, np.nan, np.nan, 1.2]),
        "out_dir": tmp_path / "tabpfn_outer",
    }


def _run(setup, *, region, brackets):
    return run_base_transport.transport_region(
        splits=setup["splits"],
        rosmap_precomputed_dir=Path("ignored"),
        rosmap_metadata_csv=Path("ignored"),
        top_k_dir=setup["top_k_dir"],
        top_k=2000,
        query_flat=setup["query_flat"],
        query_donor_ids=setup["roster"],
        y_true=setup["y_true"],
        brackets=brackets,
        out_dir=setup["out_dir"],
        seed=42,
        device="cpu",
        region=region,
    )


def test_writes_one_npz_per_fold_under_bracket_then_region_dir(region_setup):
    _run(region_setup, region="MTG", brackets=["raw"])

    region_dir = region_setup["out_dir"] / "raw" / "MTG"
    assert sorted(p.name for p in region_dir.glob("tabpfn_outer_fold*.npz")) == [
        f"tabpfn_outer_fold{f}.npz" for f in range(5)
    ]
    # The consumer points --tabpfn-dir at the region dir; the bracket must be a
    # PATH component, never a filename suffix, and never the unscoped legacy dir.
    assert not (region_setup["out_dir"] / "raw" / "tabpfn_outer_fold0.npz").exists()


def test_fold_npz_carries_the_consumer_schema(region_setup):
    _run(region_setup, region="MTG", brackets=["raw"])

    for fold in range(5):
        d = np.load(
            region_setup["out_dir"] / "raw" / "MTG" / f"tabpfn_outer_fold{fold}.npz",
            allow_pickle=True,
        )
        assert set(d.files) == _CONSUMER_KEYS
        assert d["y_tabpfn"].dtype == np.float32
        assert d["sigma_tabpfn"].dtype == np.float32


def test_val_subject_ids_match_the_region_roster_exactly(region_setup):
    _run(region_setup, region="MTG", brackets=["raw"])

    roster = region_setup["roster"]
    for fold in range(5):
        d = np.load(
            region_setup["out_dir"] / "raw" / "MTG" / f"tabpfn_outer_fold{fold}.npz",
            allow_pickle=True,
        )
        ids = [str(s) for s in d["val_subject_ids"]]
        assert ids == roster
        assert len(ids) == len(roster)
        assert set(ids) == set(roster)
        assert np.isfinite(d["y_tabpfn"]).all()


def test_region_none_keeps_the_unscoped_layout(region_setup):
    """EXP-074 protection: without a region the tree is the pre-existing one."""
    _run(region_setup, region=None, brackets=["raw"])

    assert (region_setup["out_dir"] / "raw" / "tabpfn_outer_fold0.npz").exists()
    assert not (region_setup["out_dir"] / "raw" / "MTG").exists()
    # The bracket-status stamp belongs to the whole-model driver only: the EXP-074
    # tree keeps exactly the artifact set it had.
    assert not (region_setup["out_dir"] / "raw" / "bracket_status.json").exists()


def test_raw_and_light_cannot_overwrite_each_other(region_setup):
    _run(region_setup, region="MTG", brackets=["raw"])
    raw_path = region_setup["out_dir"] / "raw" / "MTG" / "tabpfn_outer_fold0.npz"
    raw_bytes = raw_path.read_bytes()
    raw_pred = np.load(raw_path, allow_pickle=True)["y_tabpfn"].copy()

    _run(region_setup, region="MTG", brackets=["light"])
    light_path = region_setup["out_dir"] / "light" / "MTG" / "tabpfn_outer_fold0.npz"

    assert light_path != raw_path
    assert light_path.exists()
    # The raw arm is untouched by the light run, and the two arms genuinely differ.
    assert raw_path.read_bytes() == raw_bytes
    light_pred = np.load(light_path, allow_pickle=True)["y_tabpfn"]
    assert not np.allclose(raw_pred, light_pred)


def test_empty_query_raises_instead_of_writing_an_empty_map(region_setup):
    with pytest.raises(ValueError, match="donor"):
        run_base_transport.transport_region(
            splits=region_setup["splits"],
            rosmap_precomputed_dir=Path("ignored"),
            rosmap_metadata_csv=Path("ignored"),
            top_k_dir=region_setup["top_k_dir"],
            top_k=2000,
            query_flat=np.zeros((0, _N_FLAT)),
            query_donor_ids=[],
            y_true=np.zeros(0),
            brackets=["raw"],
            out_dir=region_setup["out_dir"],
            seed=42,
            device="cpu",
            region="MTG",
        )
    assert not (region_setup["out_dir"] / "raw" / "MTG").exists()


# --- exactness: a shared ROSMAP context must equal per-region rebuilds --------


def _npz_fingerprint(path):
    """Bitwise fingerprint of every array in an npz (object arrays by value)."""
    d = np.load(path, allow_pickle=True)
    out = {}
    for key in sorted(d.files):
        arr = d[key]
        out[key] = (
            [str(s) for s in arr]
            if arr.dtype == object
            else (str(arr.dtype), arr.shape, arr.tobytes())
        )
    return out


def _rosmap_kwargs(setup):
    return {
        "splits": setup["splits"],
        "rosmap_precomputed_dir": Path("ignored"),
        "rosmap_metadata_csv": Path("ignored"),
        "top_k_dir": setup["top_k_dir"],
        "top_k": 2000,
    }


def _context_fingerprint(contexts):
    return [
        (c.X_ctx.dtype.str, c.X_ctx.shape, c.X_ctx.tobytes(),
         c.y_ctx.dtype.str, c.y_ctx.tobytes(),
         list(np.asarray(c.top_k_indices)), c.train_n, c.negative_control)
        for c in contexts
    ]


def test_shared_context_reproduces_per_region_builds_bitwise(region_setup, tmp_path):
    """Sharing ONE fold context across two regions must be bitwise equal to letting
    each region build its own.

    Scope, stated exactly: both arms here are the POST-refactor code. It compares
    ``transport_region``'s internal-build path (``splits=...``, one build per call)
    against its shared-context path (``fold_contexts=...``, one build for both
    regions). It does NOT compare against the pre-refactor implementation.
    """
    rng = np.random.default_rng(99)
    queries = {
        "MTG": (region_setup["query_flat"], region_setup["roster"]),
        "MEC": (rng.random((3, _N_FLAT)), ["E0", "E1", "E2"]),
    }
    brackets = ["raw", "light"]

    # (a) internal-build path: each region builds its own context inside the call.
    independent = tmp_path / "independent"
    for region, (qflat, ids) in queries.items():
        run_base_transport.transport_region(
            **_rosmap_kwargs(region_setup),
            query_flat=qflat,
            query_donor_ids=ids,
            y_true=np.zeros(len(ids)),
            brackets=brackets,
            out_dir=independent,
            seed=42,
            device="cpu",
            region=region,
        )

    # (b) refactored structure: ONE context build, reused by both regions.
    contexts = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42
    )
    before = _context_fingerprint(contexts)
    shared = tmp_path / "shared"
    for region, (qflat, ids) in queries.items():
        run_base_transport.transport_region(
            fold_contexts=contexts,
            query_flat=qflat,
            query_donor_ids=ids,
            y_true=np.zeros(len(ids)),
            brackets=brackets,
            out_dir=shared,
            seed=42,
            device="cpu",
            region=region,
        )

    names = [f"tabpfn_outer_fold{f}.npz" for f in range(5)] + ["ensemble.npz"]
    for region in queries:
        for bracket in brackets:
            for name in names:
                a = _npz_fingerprint(independent / bracket / region / name)
                b = _npz_fingerprint(shared / bracket / region / name)
                assert a == b, f"{bracket}/{region}/{name} differs"

    # The shared context is not mutated by being transported twice, which is what
    # makes reuse across regions safe rather than merely convenient.
    assert _context_fingerprint(contexts) == before


def test_shared_context_arrays_are_read_only(region_setup):
    """Freezing the shared arrays makes an in-place write by OUR code raise instead
    of silently corrupting the later regions of a sweep.

    This pins the numpy flag, which is the tripwire, not the protection: the flag
    does not survive ``torch.from_numpy`` / ``torch.as_tensor``. What rules out
    aliasing is that TabPFN copies both arrays before any transform (cited in
    ``build_rosmap_fold_contexts``)."""
    contexts = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42
    )
    for ctx in contexts:
        assert not ctx.X_ctx.flags.writeable
        assert not ctx.y_ctx.flags.writeable
        assert not ctx.top_k_indices.flags.writeable
        with pytest.raises(ValueError):
            ctx.X_ctx[0, 0] = 0.0
        with pytest.raises(ValueError):
            ctx.y_ctx[0] = 0.0
        with pytest.raises(ValueError):
            ctx.top_k_indices[0] = 0


def test_context_build_is_deterministic(region_setup):
    a = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42
    )
    b = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42
    )
    assert _context_fingerprint(a) == _context_fingerprint(b)


def test_negative_control_context_scramble_is_shared_by_every_region(region_setup):
    """The control's shuffle is a property of the context, so regions sharing one
    context share the identical scramble (and it still differs from the real labels)."""
    real = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42
    )
    ctrl = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42, negative_control=True
    )
    ctrl_again = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42, negative_control=True
    )
    assert _context_fingerprint(ctrl) == _context_fingerprint(ctrl_again)
    assert all(not c.negative_control for c in real)
    assert all(c.negative_control for c in ctrl)
    for c_real, c_ctrl in zip(real, ctrl):
        assert np.array_equal(np.sort(c_real.y_ctx), np.sort(c_ctrl.y_ctx))
    assert any(
        not np.array_equal(c_real.y_ctx, c_ctrl.y_ctx)
        for c_real, c_ctrl in zip(real, ctrl)
    )


@pytest.mark.parametrize("ctx_control,call_control", [(False, True), (True, False)])
def test_scrambled_labels_and_output_tree_must_agree(
    region_setup, ctx_control, call_control
):
    """The scramble is baked in at BUILD time but the tree is chosen at TRANSPORT
    time, so a mismatch would file real-label predictions under negative_control/
    (reading as a leak) or scrambled ones under the real tree."""
    contexts = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42, negative_control=ctx_control
    )
    with pytest.raises(ValueError, match="negative_control"):
        run_base_transport.transport_region(
            fold_contexts=contexts,
            query_flat=region_setup["query_flat"],
            query_donor_ids=region_setup["roster"],
            y_true=region_setup["y_true"],
            brackets=["raw"],
            out_dir=region_setup["out_dir"],
            seed=42,
            device="cpu",
            region="MTG",
            negative_control=call_control,
        )
    assert not region_setup["out_dir"].exists()


def test_empty_fold_context_raises_instead_of_writing_an_all_nan_ensemble(
    region_setup,
):
    with pytest.raises(ValueError, match="no fold to transport"):
        run_base_transport.transport_region(
            fold_contexts=[],
            query_flat=region_setup["query_flat"],
            query_donor_ids=region_setup["roster"],
            y_true=region_setup["y_true"],
            brackets=["raw"],
            out_dir=region_setup["out_dir"],
            seed=42,
            device="cpu",
        )
    assert not region_setup["out_dir"].exists()


def test_splits_and_fold_contexts_describing_different_fold_sets_raise(region_setup):
    contexts = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42
    )
    kwargs = _rosmap_kwargs(region_setup)
    kwargs["splits"] = {"folds": region_setup["splits"]["folds"][:3]}
    with pytest.raises(ValueError, match="different fold sets"):
        run_base_transport.transport_region(
            **kwargs,
            fold_contexts=contexts,
            query_flat=region_setup["query_flat"],
            query_donor_ids=region_setup["roster"],
            y_true=region_setup["y_true"],
            brackets=["raw"],
            out_dir=region_setup["out_dir"],
            seed=42,
            device="cpu",
        )


# --- build_seaad_query: full region roster vs the EXP-074 scored subset -------


class _FakeCohort:
    @classmethod
    def from_config(cls, config_path, *, region, **kw):
        return cls()


def _fake_query_env(tmp_path, monkeypatch, donors, y_all):
    pb_dir = tmp_path / "pseudobulk" / "MTG"
    pb_dir.mkdir(parents=True)
    for donor in donors:
        torch.save({"pseudobulk": torch.zeros(1)}, pb_dir / f"{donor}.pt")
    array = np.random.default_rng(0).random((len(donors), _N_CT, _N_GENES))

    monkeypatch.setattr(run_base_transport, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(
        run_base_transport, "_resolve_seaad_pseudobulk_paths",
        lambda c, r, root=None: (pb_dir, tmp_path / "pseudobulk" / "gene_names.npy"),
    )
    monkeypatch.setattr(
        run_base_transport, "load_seaad_pseudobulk_matrix",
        lambda d, g, ids: (array, list(ids), ["ct"] * _N_CT, ["g"] * _N_GENES),
    )
    monkeypatch.setattr(
        run_base_transport, "align_outcome", lambda c, n, ids: np.asarray(y_all)
    )
    return pb_dir


def test_full_roster_query_keeps_donors_without_a_finite_outcome(
    tmp_path, monkeypatch
):
    """The 80-vs-77 guard: the LOCO roster is every donor with a pseudobulk .pt."""
    donors = ["D0", "D1", "D2", "D3"]
    _fake_query_env(tmp_path, monkeypatch, donors, [0.5, np.nan, 1.2, -0.3])

    query_flat, query_donor_ids, y_true = run_base_transport.build_seaad_query(
        "ignored_config", "MTG", "harmonized_composite", scored_only=False
    )

    assert query_donor_ids == donors
    assert query_flat.shape == (4, _N_FLAT)
    assert y_true.shape == (4,)
    assert np.isnan(y_true[1])


def test_scored_only_default_still_drops_nonfinite_outcome_donors(
    tmp_path, monkeypatch
):
    """EXP-074 protection: the default estimand is unchanged."""
    donors = ["D0", "D1", "D2", "D3"]
    _fake_query_env(tmp_path, monkeypatch, donors, [0.5, np.nan, 1.2, -0.3])

    _flat, query_donor_ids, y_true = run_base_transport.build_seaad_query(
        "ignored_config", "MTG", "harmonized_composite"
    )

    assert query_donor_ids == ["D0", "D2", "D3"]
    assert np.all(np.isfinite(y_true))


@pytest.mark.parametrize("scored_only", [True, False])
def test_donor_ids_and_row_order_follow_the_loader_not_the_glob(
    tmp_path, monkeypatch, scored_only
):
    """The loader is the donor-id source of truth: ``build_seaad_query`` rebinds
    ``donor_ids`` from ``load_seaad_pseudobulk_matrix``, so ids and feature rows can
    never drift apart even when the loader reorders or drops."""
    donors = ["D0", "D1", "D2", "D3"]
    pb_dir = tmp_path / "pseudobulk" / "MTG"
    pb_dir.mkdir(parents=True)
    for donor in donors:
        torch.save({"pseudobulk": torch.zeros(1)}, pb_dir / f"{donor}.pt")

    # Loader returns a REORDERED, SHORT roster; row i of the array belongs to
    # loader_ids[i], and each row is tagged by its first feature value.
    loader_ids = ["D3", "D1", "D0"]
    array = np.zeros((3, _N_CT, _N_GENES))
    for i in range(3):
        array[i, 0, 0] = float(i + 1)

    monkeypatch.setattr(run_base_transport, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(
        run_base_transport, "_resolve_seaad_pseudobulk_paths",
        lambda c, r, root=None: (pb_dir, tmp_path / "pseudobulk" / "gene_names.npy"),
    )
    monkeypatch.setattr(
        run_base_transport, "load_seaad_pseudobulk_matrix",
        lambda d, g, ids: (array, list(loader_ids), ["ct"] * _N_CT, ["g"] * _N_GENES),
    )
    monkeypatch.setattr(
        run_base_transport, "align_outcome",
        lambda c, n, ids: np.array([float(i) for i in range(len(ids))]),
    )

    query_flat, query_donor_ids, _y = run_base_transport.build_seaad_query(
        "ignored_config", "MTG", "harmonized_composite", scored_only=scored_only
    )

    assert query_donor_ids == loader_ids
    # Row order tracks the loader's ids, not the sorted glob.
    assert [float(row[0]) for row in query_flat] == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("scored_only", [True, False])
def test_region_with_no_donors_raises(tmp_path, monkeypatch, scored_only):
    _fake_query_env(tmp_path, monkeypatch, [], [])

    with pytest.raises(FileNotFoundError, match="no per-donor .pt files"):
        run_base_transport.build_seaad_query(
            "ignored_config", "MTG", "harmonized_composite", scored_only=scored_only
        )


# --- multi-region driver: pre-flight, roster cover, bracket stamp -------------


@pytest.fixture
def regions_setup(tmp_path, monkeypatch):
    """Fake per-region pseudobulk rosters + queries for ``transport_regions``."""
    pb_root = tmp_path / "pb"
    # SAME SIZE on purpose: the real SEA-AD rosters collide on count
    # (43/43/43/84/81/34/40/43/41), so a count-only cross-check would pass a sweep
    # that wrote one region's donors into every region's map.
    rosters = {"AnG": ["A0", "A1", "A2"], "ITG": ["I0", "I1", "I2"]}
    for region, donors in rosters.items():
        region_dir = pb_root / region
        region_dir.mkdir(parents=True)
        for donor in donors:
            torch.save({"pseudobulk": torch.zeros(1)}, region_dir / f"{donor}.pt")

    rng = np.random.default_rng(3)
    queries = {r: rng.random((len(d), _N_FLAT)) for r, d in rosters.items()}

    def fake_build_query(config, region, outcome, root=None, scored_only=True):
        ids = list(rosters[region])
        return queries[region], ids, np.zeros(len(ids))

    monkeypatch.setattr(
        run_base_transport, "_resolve_seaad_pseudobulk_paths",
        lambda c, r, root=None: (pb_root / r, pb_root / "gene_names.npy"),
    )
    monkeypatch.setattr(run_base_transport, "build_seaad_query", fake_build_query)
    return {"rosters": rosters, "queries": queries, "out_dir": tmp_path / "wm"}


def _run_regions(regions_setup, region_setup, regions, brackets=("raw", "light")):
    return run_base_transport.transport_regions(
        regions=list(regions),
        config_path="ignored_config",
        outcome="harmonized_composite",
        fold_contexts=run_base_transport.build_rosmap_fold_contexts(
            **_rosmap_kwargs(region_setup), seed=42
        ),
        brackets=list(brackets),
        out_dir=regions_setup["out_dir"],
        seed=42,
        device="cpu",
    )


def test_written_maps_carry_their_own_regions_donor_ids(regions_setup, region_setup):
    """Read the maps BACK: each region's npz must carry THAT region's roster.

    The pre-flight cross-check compares donor IDENTITY rather than count precisely
    because the real SEA-AD rosters collide on size (43/43/43/84/81/34/40/43/41), so
    a count-only check would pass a sweep that wrote one region's donors everywhere.
    """
    _run_regions(regions_setup, region_setup, ["AnG", "ITG"])

    for region, roster in regions_setup["rosters"].items():
        other = next(r for r in regions_setup["rosters"] if r != region)
        for bracket in ("raw", "light"):
            region_dir = regions_setup["out_dir"] / bracket / region
            for name in [f"tabpfn_outer_fold{f}.npz" for f in range(5)] + [
                "ensemble.npz"
            ]:
                d = np.load(region_dir / name, allow_pickle=True)
                ids = [str(s) for s in d["val_subject_ids"]]
                assert ids == roster, f"{bracket}/{region}/{name}"
                assert set(ids).isdisjoint(regions_setup["rosters"][other])
                assert len(d["y_tabpfn"]) == len(roster)


def test_each_bracket_dir_is_stamped_primary_or_sensitivity(
    regions_setup, region_setup
):
    _run_regions(regions_setup, region_setup, ["AnG", "ITG"])

    for region in ("AnG", "ITG"):
        for bracket, expected in (("raw", "PRIMARY"), ("light", "SENSITIVITY")):
            bracket_dir = regions_setup["out_dir"] / bracket / region
            stamp = json.loads((bracket_dir / "bracket_status.json").read_text())
            assert stamp["status"] == expected
            assert stamp["bracket"] == bracket
            assert stamp["region"] == region
            assert stamp["definition"]
            # Run identity + set shape: a region left over from an earlier run is
            # otherwise indistinguishable from one this run completed.
            assert stamp["n_donors"] == len(regions_setup["rosters"][region])
            assert stamp["n_folds"] == 5
            assert stamp["outcome"] == "harmonized_composite"
            assert stamp["completed_utc"]
            # The in-progress sentinel is cleared only once the region is complete.
            assert not (bracket_dir / ".incomplete").exists()


def test_a_region_that_dies_mid_sweep_keeps_its_incomplete_sentinel(
    regions_setup, region_setup, monkeypatch
):
    real_transport_region = run_base_transport.transport_region
    calls: list[str] = []

    def failing_transport_region(**kwargs):
        calls.append(kwargs["region"])
        if kwargs["region"] == "ITG":
            raise RuntimeError("simulated mid-sweep failure")
        return real_transport_region(**kwargs)

    monkeypatch.setattr(
        run_base_transport, "transport_region", failing_transport_region
    )
    with pytest.raises(RuntimeError, match="simulated"):
        _run_regions(regions_setup, region_setup, ["AnG", "ITG"])

    assert calls == ["AnG", "ITG"]
    # The completed region is stamped and unsentinelled; the dead one is marked.
    assert (
        regions_setup["out_dir"] / "raw" / "AnG" / "bracket_status.json"
    ).exists()
    assert not (regions_setup["out_dir"] / "raw" / "AnG" / ".incomplete").exists()
    assert (regions_setup["out_dir"] / "raw" / "ITG" / ".incomplete").exists()
    assert not (
        regions_setup["out_dir"] / "raw" / "ITG" / "bracket_status.json"
    ).exists()


def test_a_missing_region_stops_the_sweep_before_the_first_write(
    regions_setup, region_setup
):
    with pytest.raises(FileNotFoundError, match="LEC"):
        _run_regions(regions_setup, region_setup, ["AnG", "LEC"])
    # Nothing written: the pre-flight ran before the first region's transport.
    assert not regions_setup["out_dir"].exists()


def test_a_query_short_of_the_roster_never_reaches_disk(
    regions_setup, region_setup, monkeypatch
):
    def short_query(config, region, outcome, root=None, scored_only=True):
        ids = list(regions_setup["rosters"][region])[:-1]
        return regions_setup["queries"][region][: len(ids)], ids, np.zeros(len(ids))

    monkeypatch.setattr(run_base_transport, "build_seaad_query", short_query)

    with pytest.raises(ValueError, match="FULL roster"):
        _run_regions(regions_setup, region_setup, ["AnG"])
    assert not (regions_setup["out_dir"] / "raw" / "AnG").exists()


def test_a_query_with_another_regions_donors_is_rejected_on_identity(
    regions_setup, region_setup, monkeypatch
):
    """SAME length, WRONG donors: only the set comparison can catch this.

    The short-query test above cannot reach this branch. Dropping a donor makes
    ``len(query) != len(roster)`` true, and Python short-circuits the ``or`` before
    the set comparison is evaluated, so deleting that comparison would still pass
    every other test while degrading the guard back to a count-only check. The real
    SEA-AD rosters collide on size, so identity is the branch that matters.
    """
    swapped = {"AnG": "ITG", "ITG": "AnG"}

    def other_regions_query(config, region, outcome, root=None, scored_only=True):
        donors_from = swapped[region]
        ids = list(regions_setup["rosters"][donors_from])
        return regions_setup["queries"][donors_from], ids, np.zeros(len(ids))

    monkeypatch.setattr(run_base_transport, "build_seaad_query", other_regions_query)

    with pytest.raises(ValueError) as excinfo:
        _run_regions(regions_setup, region_setup, ["AnG"])

    # Assert on the identity fields. "FULL roster" is emitted by BOTH branches, so
    # matching on it would not distinguish a count failure from an identity failure.
    message = str(excinfo.value)
    assert "3 query donors vs 3 on disk" in message
    assert "missing=['A0', 'A1', 'A2']" in message
    assert "unexpected=['I0', 'I1', 'I2']" in message
    assert not (regions_setup["out_dir"] / "raw" / "AnG").exists()


def test_an_empty_context_through_the_sweep_names_the_emptiness_not_the_control(
    regions_setup, region_setup
):
    """An empty context must report the emptiness, not a control mismatch.

    ``transport_region`` orders these correctly on its own, but the sweep calls the
    scramble check first (so a mismatch cannot leave sentinelled directories), and an
    empty context has an empty scramble set. Someone debugging a truncated
    ``splits.json`` reaches this through the CLI and must not be pointed at the
    negative control.
    """
    with pytest.raises(ValueError) as excinfo:
        run_base_transport.transport_regions(
            regions=["AnG"],
            config_path="ignored_config",
            outcome="harmonized_composite",
            fold_contexts=[],
            brackets=["raw"],
            out_dir=regions_setup["out_dir"],
            seed=42,
            device="cpu",
        )
    message = str(excinfo.value)
    assert "no fold to transport" in message
    assert "negative_control" not in message


def test_a_control_mismatch_via_the_sweep_leaves_no_sentinelled_dirs(
    regions_setup, region_setup
):
    """The sweep creates directories and drops sentinels, so its scramble-agreement
    check has to run BEFORE the first mkdir or a rejected run leaves empty
    directories marked in-progress forever."""
    contexts = run_base_transport.build_rosmap_fold_contexts(
        **_rosmap_kwargs(region_setup), seed=42, negative_control=True
    )
    with pytest.raises(ValueError, match="negative_control"):
        run_base_transport.transport_regions(
            regions=["AnG"],
            config_path="ignored_config",
            outcome="harmonized_composite",
            fold_contexts=contexts,
            brackets=["raw", "light"],
            out_dir=regions_setup["out_dir"],
            seed=42,
            device="cpu",
            negative_control=False,
        )
    assert not regions_setup["out_dir"].exists()


def test_a_rerun_clears_the_previous_runs_completion_stamp(
    regions_setup, region_setup, monkeypatch
):
    """A directory must never assert both 'completed at T1' and 'in progress since
    T2': the stale stamp goes as the new sentinel lands."""
    _run_regions(regions_setup, region_setup, ["AnG"])
    stamp = regions_setup["out_dir"] / "raw" / "AnG" / "bracket_status.json"
    sentinel = regions_setup["out_dir"] / "raw" / "AnG" / ".incomplete"
    assert stamp.exists() and not sentinel.exists()

    def failing_transport_region(**kwargs):
        raise RuntimeError("simulated failure on re-run")

    monkeypatch.setattr(
        run_base_transport, "transport_region", failing_transport_region
    )
    with pytest.raises(RuntimeError, match="simulated"):
        _run_regions(regions_setup, region_setup, ["AnG"])

    assert sentinel.exists()
    assert not stamp.exists()


def test_completion_survives_an_already_removed_sentinel(
    regions_setup, region_setup, monkeypatch
):
    """Losing the sentinel to an outside cleanup must not abort the regions queued
    behind a region that just succeeded."""
    real_transport_region = run_base_transport.transport_region

    def transport_then_steal_the_sentinel(**kwargs):
        result = real_transport_region(**kwargs)
        for bracket in kwargs["brackets"]:
            bracket_dir = run_base_transport.bracket_output_dir(
                kwargs["out_dir"], bracket, kwargs["region"],
                kwargs.get("negative_control", False),
            )
            (bracket_dir / ".incomplete").unlink(missing_ok=True)
        return result

    monkeypatch.setattr(
        run_base_transport, "transport_region", transport_then_steal_the_sentinel
    )
    summaries = _run_regions(regions_setup, region_setup, ["AnG", "ITG"])

    assert sorted(summaries) == ["AnG", "ITG"]
    for region in ("AnG", "ITG"):
        assert (
            regions_setup["out_dir"] / "raw" / region / "bracket_status.json"
        ).exists()


def test_preflight_returns_donor_identities_not_just_counts(regions_setup):
    rosters = run_base_transport.preflight_region_rosters(
        "ignored_config", ["AnG", "ITG"]
    )
    assert rosters == {"AnG": ["A0", "A1", "A2"], "ITG": ["I0", "I1", "I2"]}
    # Equal counts: only the identities distinguish these two regions.
    assert len(rosters["AnG"]) == len(rosters["ITG"])


# --- CLI seam ----------------------------------------------------------------


@pytest.fixture
def cli_stubs(tmp_path, monkeypatch):
    """Stub out the query build + transport so main() exercises only its wiring.

    BOTH default output roots are redirected into ``tmp_path``. ``main`` resolves an
    omitted ``--out-dir`` from them, and ``transport_regions`` (which is NOT stubbed
    here) drops its in-progress sentinel before the stubbed ``transport_region``
    returns, so an unpatched default would write into the real output tree. Run after
    a real sweep, that would drop a fresh sentinel into regions the sweep had already
    completed, making finished work read as crashed and DESTROYING the very marker
    the sentinel exists to provide. Do not undo this patch.
    """
    calls: dict = {
        "regions": [], "scored_only": [], "context_builds": 0, "preflight_first": None,
    }
    whole_model_root = tmp_path / "default_whole_model"
    efficacy_root = tmp_path / "default_efficacy_transport"
    monkeypatch.setattr(
        run_base_transport, "DEFAULT_WHOLE_MODEL_OUT_DIR", whole_model_root
    )
    monkeypatch.setattr(run_base_transport, "DEFAULT_OUT_DIR", efficacy_root)
    calls["whole_model_root"] = whole_model_root
    calls["efficacy_root"] = efficacy_root
    sentinel_contexts = [
        run_base_transport.FoldContext(
            X_ctx=np.zeros((2, 4), dtype=np.float32),
            y_ctx=np.zeros(2, dtype=np.float32),
            top_k_indices=np.arange(4),
            train_n=7,
            negative_control=False,
        )
    ]

    def fake_build_query(config, region, outcome, root=None, scored_only=True):
        calls["scored_only"].append(scored_only)
        return np.zeros((2, 4)), ["D0", "D1"], np.zeros(2)

    def fake_transport_region(**kwargs):
        calls["out_dir"] = kwargs["out_dir"]
        calls["regions"].append(kwargs.get("region"))
        calls["fold_contexts"] = kwargs.get("fold_contexts")
        return {}

    def fake_build_contexts(**kwargs):
        calls["context_builds"] += 1
        if calls["preflight_first"] is None:
            calls["preflight_first"] = False
        return sentinel_contexts

    def fake_preflight(config_path, regions, root=None):
        if calls["preflight_first"] is None:
            calls["preflight_first"] = True
        return {r: ["D0", "D1"] for r in regions}

    monkeypatch.setattr(run_base_transport, "build_seaad_query", fake_build_query)
    monkeypatch.setattr(run_base_transport, "transport_region", fake_transport_region)
    monkeypatch.setattr(
        run_base_transport, "build_rosmap_fold_contexts", fake_build_contexts
    )
    # Wiring-only: the roster pre-flight is exercised by its own tests below, and
    # would otherwise read the real per-region pseudobulk tree.
    monkeypatch.setattr(
        run_base_transport, "preflight_region_rosters", fake_preflight
    )
    monkeypatch.setattr(
        run_base_transport, "resolve_tabpfn_cache_dir", lambda default: None
    )
    monkeypatch.setattr(run_base_transport, "load_splits", lambda p: {"folds": []})
    calls["sentinel"] = sentinel_contexts
    return calls


def test_cli_whole_model_base_targets_the_region_scoped_tree(cli_stubs):
    run_base_transport.main(["--region", "AnG", "--whole-model-base"])

    assert cli_stubs["out_dir"] == cli_stubs["whole_model_root"]
    assert cli_stubs["regions"] == ["AnG"]
    assert cli_stubs["scored_only"] == [False]
    assert cli_stubs["fold_contexts"] is cli_stubs["sentinel"]


def test_cli_multi_region_run_shares_one_rosmap_context_build(cli_stubs):
    run_base_transport.main(
        ["--region", "AnG", "ITG", "STG", "--whole-model-base"]
    )

    assert cli_stubs["regions"] == ["AnG", "ITG", "STG"]
    # The whole point of the refactor: one context build for the whole sweep.
    assert cli_stubs["context_builds"] == 1
    # A mistyped region must fail before it costs a ~75 s context build.
    assert cli_stubs["preflight_first"] is True


def test_cli_default_run_keeps_the_efficacy_transport_estimand_and_tree(cli_stubs):
    run_base_transport.main([])

    assert cli_stubs["out_dir"] == cli_stubs["efficacy_root"]
    # The EXP-074 arm passes neither region nor a prebuilt context: it builds its
    # own from splits inside transport_region, exactly as before.
    assert cli_stubs["regions"] == [None]
    assert cli_stubs["fold_contexts"] is None
    assert cli_stubs["scored_only"] == [True]
    assert cli_stubs["context_builds"] == 0


def test_cli_rejects_an_unscoped_region_that_would_overwrite_exp074(cli_stubs):
    with pytest.raises(SystemExit):
        run_base_transport.main(["--region", "AnG"])


def test_cli_rejects_multi_region_without_the_region_scoped_tree(cli_stubs):
    with pytest.raises(SystemExit):
        run_base_transport.main(["--region", "DFC", "MTG"])
