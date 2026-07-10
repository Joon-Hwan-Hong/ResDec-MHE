"""Tests for the BASE in-context transport driver (Analysis 2, Phase 2, Task 2.3).

The TabPFN regressor factory and ``predict_with_sigma`` are monkeypatched so NO
GPU / real TabPFN is exercised. Covers the fold loop (``transport_region``) end
to end (context ids read from splits, feature/target load + usable-subject drop,
per-fold top-2000 select, per-donor ensemble average, and the ``compute_outer``
NPZ schema) and the scored-donor (finite-outcome) query filter
(``build_seaad_query``).
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from sklearn.linear_model import LinearRegression

from scripts.resdec_mhe.resilience_ops import run_base_transport
from src.analysis.replication import base_transport
from src.analysis.replication.transport_metrics import HOME_R2_BASE, spearman

_N_FLAT = 148_335
_N_CT = 31
_N_GENES = 4785


class _DummyReg:
    def __init__(self):
        self.fit_X = None
        self.fit_y = None

    def fit(self, X, y):
        self.fit_X = np.asarray(X)
        self.fit_y = np.asarray(y)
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
def transport_setup(tmp_path, monkeypatch):
    """Wire fake ROSMAP loaders + top-k JSONs + a monkeypatched TabPFN."""
    all_ctx = ["R1", "R2", "R3", "R4", "R5", "R6"]
    folds = [
        {"train": ["R1", "R2", "R3"], "val": []},
        {"train": ["R2", "R3", "R4"], "val": []},
        {"train": ["R3", "R4", "R5"], "val": []},
        {"train": ["R4", "R5", "R6"], "val": []},
        {"train": ["R5", "R6", "R1"], "val": []},
    ]
    splits = {"folds": folds, "holdout_test": []}

    rng = np.random.default_rng(0)
    ctx_features = {sid: rng.random(_N_FLAT).astype(np.float32) for sid in all_ctx}

    feat_calls: list[list[str]] = []

    def fake_load_flat_features(precomputed_dir, subject_ids):
        subject_ids = list(subject_ids)
        feat_calls.append(subject_ids)
        return {s: ctx_features[s] for s in subject_ids if s in ctx_features}

    def fake_load_targets(meta_csv, subject_ids, target_col="cogn_global"):
        # R1 has NO target -> filter_usable_subjects drops it wherever it appears.
        return {s: float(i) for i, s in enumerate(subject_ids) if s != "R1"}

    regs: list[_DummyReg] = []

    def fake_factory(**kwargs):
        reg = _DummyReg()
        reg.factory_kwargs = kwargs
        regs.append(reg)
        return reg

    def fake_predict(reg, X):
        X = np.asarray(X)
        return X.sum(axis=1), np.full(len(X), 0.5)

    monkeypatch.setattr(run_base_transport, "load_flat_features", fake_load_flat_features)
    monkeypatch.setattr(run_base_transport, "load_targets", fake_load_targets)
    monkeypatch.setattr(run_base_transport, "build_regressor", fake_factory)
    monkeypatch.setattr(base_transport, "predict_with_sigma", fake_predict)

    top_k_dir = tmp_path / "canonical"
    top_k_dir.mkdir()
    # Distinct top-k columns per fold so each fold's raw prediction differs.
    fold_indices = [list(range(f * 8, f * 8 + 8)) for f in range(5)]
    for f, idx in enumerate(fold_indices):
        _write_top_k_json(top_k_dir, f, idx)

    n_query = 3
    query_flat = rng.random((n_query, _N_FLAT))
    query_donor_ids = ["D0", "D1", "D2"]
    y_true = np.array([0.5, -0.3, 1.2])

    return {
        "splits": splits,
        "top_k_dir": top_k_dir,
        "fold_indices": fold_indices,
        "query_flat": query_flat,
        "query_donor_ids": query_donor_ids,
        "y_true": y_true,
        "feat_calls": feat_calls,
        "regs": regs,
        "out_dir": tmp_path / "base",
    }


def test_transport_region_reads_fold_train_ids_and_drops_unusable(transport_setup):
    s = transport_setup
    run_base_transport.transport_region(
        splits=s["splits"],
        rosmap_precomputed_dir="ignored",
        rosmap_metadata_csv="ignored",
        top_k_dir=s["top_k_dir"],
        top_k=2000,
        query_flat=s["query_flat"],
        query_donor_ids=s["query_donor_ids"],
        y_true=s["y_true"],
        brackets=["raw"],
        out_dir=s["out_dir"],
        seed=42,
        device="cpu",
    )

    # (a) each fold loaded features for exactly that fold's train ids
    for f, fold in enumerate(s["splits"]["folds"]):
        assert s["feat_calls"][f] == fold["train"]

    # (b) filter_usable_subjects dropped R1 (no target); folds 0 and 4 contain R1.
    kept_counts = [reg.fit_X.shape[0] for reg in s["regs"]]
    assert kept_counts == [2, 3, 3, 3, 2]
    # V2_6 + safe regime pinned on every fold's regressor build
    for reg in s["regs"]:
        assert reg.factory_kwargs["model_version"] == "V2_6"
        assert reg.factory_kwargs["ignore_pretraining_limits"] is False


def test_transport_region_topk_predict_and_ensemble_average(transport_setup):
    s = transport_setup
    run_base_transport.transport_region(
        splits=s["splits"],
        rosmap_precomputed_dir="ignored",
        rosmap_metadata_csv="ignored",
        top_k_dir=s["top_k_dir"],
        top_k=2000,
        query_flat=s["query_flat"],
        query_donor_ids=s["query_donor_ids"],
        y_true=s["y_true"],
        brackets=["raw"],
        out_dir=s["out_dir"],
        seed=42,
        device="cpu",
    )

    raw_dir = s["out_dir"] / "raw"
    # (c)+(d) each fold predicts on the SEA-AD query using that fold's top-k cols.
    expected_fold_preds = []
    for f, idx in enumerate(s["fold_indices"]):
        d = np.load(raw_dir / f"tabpfn_outer_fold{f}.npz", allow_pickle=True)
        expected = s["query_flat"][:, idx].sum(axis=1)
        assert d["y_tabpfn"].shape == (3,)
        assert np.allclose(d["y_tabpfn"], expected, atol=1e-5)
        expected_fold_preds.append(expected)

    # (e) ensemble = mean over the 5 folds per donor
    ens = np.load(raw_dir / "ensemble.npz", allow_pickle=True)
    assert np.allclose(
        ens["y_tabpfn"], np.mean(expected_fold_preds, axis=0), atol=1e-5
    )
    assert ens["fold_preds"].shape == (5, 3)
    # honest pooled sigma = sqrt(mean(sigma_f^2) + var(pred_f)); the fake predict
    # returns sigma=0.5 per fold, so within-fold term = 0.25 and the between-fold
    # term is the variance of the (distinct) per-fold predictions.
    expected_sigma = np.sqrt(0.25 + np.var(expected_fold_preds, axis=0))
    assert np.allclose(ens["sigma_tabpfn"], expected_sigma, atol=1e-5)


def test_transport_region_npz_schema_and_labels(transport_setup):
    s = transport_setup
    run_base_transport.transport_region(
        splits=s["splits"],
        rosmap_precomputed_dir="ignored",
        rosmap_metadata_csv="ignored",
        top_k_dir=s["top_k_dir"],
        top_k=2000,
        query_flat=s["query_flat"],
        query_donor_ids=s["query_donor_ids"],
        y_true=s["y_true"],
        brackets=["raw", "light"],
        out_dir=s["out_dir"],
        seed=42,
        device="cpu",
    )

    # the bracket-independent ROSMAP prep runs ONCE per fold (5 loads), NOT once per
    # (bracket, fold) (would be 10 with two brackets).
    assert len(s["feat_calls"]) == 5

    for bracket in ("raw", "light"):
        bdir = s["out_dir"] / bracket
        # (f) per-fold NPZ in the compute_outer schema, keyed by SEA-AD donor id
        d0 = np.load(bdir / "tabpfn_outer_fold0.npz", allow_pickle=True)
        assert set(d0.files) == {
            "val_subject_ids", "y_true", "y_tabpfn", "sigma_tabpfn", "train_n"
        }
        assert list(d0["val_subject_ids"]) == s["query_donor_ids"]
        assert np.allclose(d0["y_true"], s["y_true"])
        assert d0["y_tabpfn"].dtype == np.float32
        assert d0["sigma_tabpfn"].dtype == np.float32

        ens = np.load(bdir / "ensemble.npz", allow_pickle=True)
        assert list(ens["val_subject_ids"]) == s["query_donor_ids"]
        assert np.allclose(ens["y_true"], s["y_true"])
        assert ens["sigma_tabpfn"].shape == (3,)


# --- Task 3.3: negative-control transport (shuffled ROSMAP-context labels) ---


class _RecordingLinReg:
    """A y-DEPENDENT stub: predictions depend on the fitted labels, so shuffling
    ``y_ctx`` genuinely scrambles the transport (a ``predict``-ignores-``y`` dummy
    could not detect the control)."""

    def __init__(self):
        self._lr = LinearRegression()
        self.fit_X = None
        self.fit_y = None

    def fit(self, X, y):
        self.fit_X = np.asarray(X)
        self.fit_y = np.asarray(y)
        self._lr.fit(self.fit_X, self.fit_y)
        return self

    def predict(self, X):
        return self._lr.predict(np.asarray(X))


@pytest.fixture
def negctrl_setup(tmp_path, monkeypatch):
    """Planted linear signal on 5 top-k columns so the REAL transport recovers it
    (Spearman ~1) but a shuffled-label control collapses to ~0."""
    signal_cols = [0, 1, 2, 3, 4]
    w = np.array([2.0, -1.5, 1.0, 0.5, -2.0])
    rng = np.random.default_rng(7)

    ctx_ids = [f"R{i}" for i in range(30)]
    # All five folds share the same context so the control is fully deterministic.
    folds = [{"train": list(ctx_ids), "val": []} for _ in range(5)]
    splits = {"folds": folds, "holdout_test": []}

    ctx_features = {
        sid: rng.standard_normal(_N_FLAT).astype(np.float32) for sid in ctx_ids
    }
    targets_map = {
        sid: float(ctx_features[sid][signal_cols] @ w) for sid in ctx_ids
    }

    def fake_load_flat_features(precomputed_dir, subject_ids):
        return {s: ctx_features[s] for s in subject_ids if s in ctx_features}

    def fake_load_targets(meta_csv, subject_ids, target_col="cogn_global"):
        return {s: targets_map[s] for s in subject_ids if s in targets_map}

    regs: list[_RecordingLinReg] = []

    def fake_factory(**kwargs):
        reg = _RecordingLinReg()
        regs.append(reg)
        return reg

    def fake_predict(reg, X):
        p = reg.predict(X)
        return p, np.full(len(p), 0.5)

    monkeypatch.setattr(run_base_transport, "load_flat_features", fake_load_flat_features)
    monkeypatch.setattr(run_base_transport, "load_targets", fake_load_targets)
    monkeypatch.setattr(run_base_transport, "build_regressor", fake_factory)
    monkeypatch.setattr(base_transport, "predict_with_sigma", fake_predict)

    top_k_dir = tmp_path / "canonical"
    top_k_dir.mkdir()
    for f in range(5):
        _write_top_k_json(top_k_dir, f, signal_cols)

    n_query = 40
    query_flat = rng.standard_normal((n_query, _N_FLAT))
    query_donor_ids = [f"D{i}" for i in range(n_query)]
    y_true = query_flat[:, signal_cols] @ w

    return {
        "splits": splits,
        "top_k_dir": top_k_dir,
        "query_flat": query_flat,
        "query_donor_ids": query_donor_ids,
        "y_true": y_true,
        "ctx_ids": ctx_ids,
        "ctx_targets": targets_map,
        "regs": regs,
        "out_dir": tmp_path / "base",
    }


def _run_negctrl(s, out_dir, negative_control):
    run_base_transport.transport_region(
        splits=s["splits"],
        rosmap_precomputed_dir="ignored",
        rosmap_metadata_csv="ignored",
        top_k_dir=s["top_k_dir"],
        top_k=2000,
        query_flat=s["query_flat"],
        query_donor_ids=s["query_donor_ids"],
        y_true=s["y_true"],
        brackets=["raw"],
        out_dir=out_dir,
        seed=42,
        device="cpu",
        negative_control=negative_control,
    )


def test_negative_control_collapses_transport_but_real_recovers_signal(negctrl_setup):
    s = negctrl_setup
    _run_negctrl(s, s["out_dir"] / "real", negative_control=False)
    ens_real = np.load(
        s["out_dir"] / "real" / "raw" / "ensemble.npz", allow_pickle=True
    )
    assert spearman(ens_real["y_tabpfn"], ens_real["y_true"]) > 0.9

    _run_negctrl(s, s["out_dir"] / "nc", negative_control=True)
    ens_nc = np.load(
        s["out_dir"] / "nc" / "negative_control" / "raw" / "ensemble.npz",
        allow_pickle=True,
    )
    assert abs(spearman(ens_nc["y_tabpfn"], ens_nc["y_true"])) < 0.5


def test_negative_control_shuffles_ctx_labels_real_path_byte_unchanged(negctrl_setup):
    s = negctrl_setup
    true_y = np.array(
        [s["ctx_targets"][sid] for sid in s["ctx_ids"]], dtype=np.float32
    )

    # Real path: every fold's regressor is fit on the UNPERMUTED context labels.
    _run_negctrl(s, s["out_dir"] / "real", negative_control=False)
    real_regs = list(s["regs"])
    assert len(real_regs) == 5
    for reg in real_regs:
        assert np.allclose(reg.fit_y, true_y)

    # Control path: same label multiset, but reordered (permuted) before fit.
    _run_negctrl(s, s["out_dir"] / "nc", negative_control=True)
    ctrl_regs = s["regs"][len(real_regs):]
    assert len(ctrl_regs) == 5
    for reg in ctrl_regs:
        assert np.allclose(np.sort(reg.fit_y), np.sort(true_y))
        assert not np.allclose(reg.fit_y, true_y)
    # Per-fold-independent seeds (seed + fold_idx): the five scrambles are not all
    # identical, even though every fold here shares the same context labels.
    ctrl_fit_ys = [reg.fit_y for reg in ctrl_regs]
    assert any(
        not np.allclose(ctrl_fit_ys[0], fy) for fy in ctrl_fit_ys[1:]
    )


def test_negative_control_is_deterministic(negctrl_setup):
    s = negctrl_setup
    _run_negctrl(s, s["out_dir"] / "nc1", negative_control=True)
    _run_negctrl(s, s["out_dir"] / "nc2", negative_control=True)
    e1 = np.load(
        s["out_dir"] / "nc1" / "negative_control" / "raw" / "ensemble.npz",
        allow_pickle=True,
    )
    e2 = np.load(
        s["out_dir"] / "nc2" / "negative_control" / "raw" / "ensemble.npz",
        allow_pickle=True,
    )
    assert np.array_equal(e1["y_tabpfn"], e2["y_tabpfn"])


# --- Task 3.4: base-arm report assembly (READS separately-produced artifacts) -


def _write_ensemble(path, donor_ids, y_true, pred):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        val_subject_ids=np.array(donor_ids, dtype=object),
        y_true=np.asarray(y_true, dtype=np.float32),
        y_tabpfn=np.asarray(pred, dtype=np.float32),
        sigma_tabpfn=np.full(len(donor_ids), 0.5, dtype=np.float32),
    )


@pytest.fixture
def base_report_setup(tmp_path):
    base_dir = tmp_path / "base"
    rng = np.random.default_rng(0)
    n = 30
    y = rng.normal(size=n)
    donor_ids = [f"D{i}" for i in range(n)]
    for bracket in ("raw", "light"):
        # Real ensemble: pred tracks y on the SAME scale (positive zero-shot R^2).
        pred = y + rng.normal(scale=0.3, size=n)
        _write_ensemble(base_dir / bracket / "ensemble.npz", donor_ids, y, pred)
        # Negative-control ensemble: pred is noise (~0 transport).
        nc_pred = rng.normal(size=n)
        _write_ensemble(
            base_dir / "negative_control" / bracket / "ensemble.npz",
            donor_ids, y, nc_pred,
        )
    # Within-SEA-AD ceiling json fixture (separately produced; the report READS it).
    base_dir.mkdir(parents=True, exist_ok=True)
    wsc = {
        "k": 5,
        "n_donors": n,
        "panel": "rosmap_fold0_top2000 (base-transport panel-consistent)",
        "metrics": {"n": n, "spearman": 0.55, "cv_recal_r2": 0.21},
    }
    (base_dir / "within_seaad_ceiling.json").write_text(json.dumps(wsc))
    return {"base_dir": base_dir, "n": n}


def test_build_base_report_assembles_all_references_spearman_primary(base_report_setup):
    base_dir = base_report_setup["base_dir"]
    report = run_base_transport.build_base_report(
        base_dir=base_dir,
        home_r2=HOME_R2_BASE,
        brackets=["raw", "light"],
        n_perm=1000,
        n_boot=100,
    )

    # written to disk at the canonical location
    rep_path = base_dir / "report.json"
    assert rep_path.exists()
    disk = json.loads(rep_path.read_text())
    assert disk["primary_metric"] == "spearman"

    # top-level: Spearman primary, home constant, NO pass/fail verdict field
    assert report["primary_metric"] == "spearman"
    assert report["home_r2"] == HOME_R2_BASE
    for banned in ("verdict", "pass", "fail", "passed", "significant"):
        assert banned not in report

    for bracket in ("raw", "light"):
        blk = report["brackets"][bracket]
        # (i) the Task-2.4 metric block, Spearman the primary line (first after n)
        assert list(blk["metrics"].keys())[1] == "spearman"
        assert blk["metrics"]["spearman"] > 0.7
        # ceiling only where zero-shot R^2 > 0 (positive here -> finite fraction)
        assert blk["metrics"]["zero_shot_r2"] > 0.0
        # (ii) the soft ceiling (Task 3.1)
        assert blk["ceiling"]["soft"] is True
        assert isinstance(blk["ceiling"]["rationale"], str)
        assert np.isfinite(blk["ceiling"]["fraction"])
        # (iii) permutation-null p-values (Task 3.2); planted signal is significant
        assert blk["permutation_null"]["n_perm"] == 1000
        assert blk["permutation_null"]["spearman_p"] < 0.05
        # (iv) negative-control metrics (Task 3.3 ensemble)
        assert blk["negative_control"] is not None
        assert "spearman" in blk["negative_control"]
        # (v) within-SEA-AD predictability ceiling (Task 3.5), READ from json
        assert blk["within_seaad_ceiling"]["k"] == 5
        assert blk["within_seaad_ceiling"]["n_donors"] == base_report_setup["n"]


def test_build_base_report_ceiling_nan_when_zero_shot_nonpositive(tmp_path):
    # Scale-shifted ensemble: high rank agreement but negative zero-shot R^2, so the
    # ceiling fraction must be NaN (design: ceiling only where zero-shot R^2 > 0).
    base_dir = tmp_path / "base"
    rng = np.random.default_rng(1)
    n = 30
    pred = rng.normal(size=n)
    y = 50.0 + 5.0 * pred  # monotone but a large scale/offset -> zero-shot R^2 < 0
    donor_ids = [f"D{i}" for i in range(n)]
    _write_ensemble(base_dir / "raw" / "ensemble.npz", donor_ids, y, pred)

    report = run_base_transport.build_base_report(
        base_dir=base_dir, home_r2=HOME_R2_BASE, brackets=["raw"],
        n_perm=1000, n_boot=50,
    )
    blk = report["brackets"]["raw"]
    assert blk["metrics"]["zero_shot_r2"] < 0.0
    assert np.isnan(blk["ceiling"]["fraction"])
    # negative-control absent here -> recorded as null, not fabricated
    assert blk["negative_control"] is None
    # within-SEA-AD ceiling json absent -> recorded as null
    assert blk["within_seaad_ceiling"] is None


# --- build_seaad_query: scored-donor (finite-outcome) filter ----------------


def test_build_seaad_query_keeps_only_finite_outcome_donors(tmp_path, monkeypatch):
    # Real .pt stems so glob resolves the donor set; the loader is monkeypatched
    # so the .pt contents are never read.
    pb_dir = tmp_path / "pseudobulk" / "DFC"
    pb_dir.mkdir(parents=True)
    for donor in ("D0", "D1", "D2", "D3"):
        torch.save({"pseudobulk": torch.zeros(1)}, pb_dir / f"{donor}.pt")
    gene_npy = tmp_path / "pseudobulk" / "gene_names.npy"

    class _FakeCohort:
        @classmethod
        def from_config(cls, config_path, *, region, **kw):
            return cls()

    rng = np.random.default_rng(1)
    array = rng.random((4, _N_CT, _N_GENES))

    def fake_resolve(config_path, region, root=None):
        return pb_dir, gene_npy

    def fake_load_matrix(pseudobulk_dir, gene_names_npy, donor_ids):
        return array, list(donor_ids), ["ct"] * _N_CT, ["g"] * _N_GENES

    def fake_align(cohort, name, donor_ids):
        # D1 has a NaN outcome -> must be dropped from the scored query.
        return np.array([0.5, np.nan, 1.2, -0.3])

    monkeypatch.setattr(run_base_transport, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(run_base_transport, "_resolve_seaad_pseudobulk_paths", fake_resolve)
    monkeypatch.setattr(run_base_transport, "load_seaad_pseudobulk_matrix", fake_load_matrix)
    monkeypatch.setattr(run_base_transport, "align_outcome", fake_align)

    query_flat, query_donor_ids, y_true = run_base_transport.build_seaad_query(
        "ignored_config", "DFC", "harmonized_composite"
    )

    assert query_donor_ids == ["D0", "D2", "D3"]  # D1 (NaN) dropped
    assert query_flat.shape == (3, _N_FLAT)
    assert np.allclose(y_true, [0.5, 1.2, -0.3])
    assert np.all(np.isfinite(y_true))


def test_build_seaad_query_raises_when_no_finite_outcome(tmp_path, monkeypatch):
    pb_dir = tmp_path / "pseudobulk" / "DFC"
    pb_dir.mkdir(parents=True)
    for donor in ("D0", "D1"):
        torch.save({"pseudobulk": torch.zeros(1)}, pb_dir / f"{donor}.pt")

    class _FakeCohort:
        @classmethod
        def from_config(cls, config_path, *, region, **kw):
            return cls()

    array = np.zeros((2, _N_CT, _N_GENES))

    monkeypatch.setattr(run_base_transport, "SeaadCohort", _FakeCohort)
    monkeypatch.setattr(
        run_base_transport, "_resolve_seaad_pseudobulk_paths",
        lambda c, r, root=None: (pb_dir, tmp_path / "g.npy"),
    )
    monkeypatch.setattr(
        run_base_transport, "load_seaad_pseudobulk_matrix",
        lambda d, g, ids: (array, list(ids), ["ct"] * _N_CT, ["g"] * _N_GENES),
    )
    monkeypatch.setattr(
        run_base_transport, "align_outcome",
        lambda c, n, ids: np.array([np.nan, np.nan]),
    )

    with pytest.raises(ValueError, match="finite"):
        run_base_transport.build_seaad_query("cfg", "DFC", "harmonized_composite")
