"""Correctness guard for the learning-curve per-fold train-set subsampling.

The learning curve claims to measure R^2 vs training-set size N. The mechanism
must, for each fold, subsample that fold's TRAIN set to exactly N subjects while
leaving the fold's VAL set untouched, deterministically under a fixed seed. An
earlier implementation NaN'd a metadata target column with a mask that was always
empty (every subject is a val subject in some fold), so every N trained on the
full ~412-subject train pool and the curve was flat.

These tests pin the corrected mechanism: ``write_subsampled_splits`` rewrites
each fold's ``train`` list to a seeded size-N subsample and copies ``val`` /
``holdout_test`` / ``train_val_pool`` verbatim. Because every downstream
consumer (XGBoost top-K selection, TabPFN OOF/outer caches, RF cache, the OLS
residual fit, and the model DataModule) reads the fold's train list from this
splits dict, subsampling it once makes the whole pipeline legitimately
N-dependent.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.resdec_mhe.training.subsample_splits import write_subsampled_splits


def _make_base_splits(n_per_fold_train: int = 412, n_per_fold_val: int = 104,
                      n_folds: int = 5) -> dict:
    """Build a 5-fold splits dict where every subject is a val subject once.

    Mirrors the real outputs/splits.json invariant: the union of all folds' val
    lists equals the full cohort, so a global "NaN the non-kept train subjects"
    mask is necessarily empty. IDs are deterministic strings ``s{idx}``.

    The default per-fold train pool (~412, matching the real splits) exceeds the
    largest learning-curve N (400), so every N is a STRICT subset of the pool.
    This keeps the nesting / N-dependence assertions non-vacuous (an earlier
    default of 400 made N=400 equal the full pool, so any subset trivially
    "nested" and the test could not catch a non-nesting subsampler).
    """
    total = n_per_fold_train + n_per_fold_val  # one fold's full cohort view
    all_ids = [f"s{i}" for i in range(total)]
    folds = []
    # Partition the cohort into n_folds val blocks; train = complement.
    block = total // n_folds
    for fi in range(n_folds):
        lo = fi * block
        hi = total if fi == n_folds - 1 else (fi + 1) * block
        val = all_ids[lo:hi]
        train = [s for s in all_ids if s not in set(val)]
        folds.append({"train": train, "val": val})
    return {
        "holdout_test": [f"h{i}" for i in range(10)],
        "train_val_pool": all_ids,
        "folds": folds,
        "metadata": {"note": "synthetic"},
    }


def _write_base(tmp_path: Path) -> Path:
    base = _make_base_splits()
    p = tmp_path / "splits.json"
    p.write_text(json.dumps(base))
    return p


def test_each_fold_train_subsampled_to_N(tmp_path):
    """N=100 yields exactly 100 train subjects per fold, not the full pool."""
    base_path = _write_base(tmp_path)
    base = json.loads(base_path.read_text())
    full_train_sizes = [len(f["train"]) for f in base["folds"]]
    assert all(sz > 100 for sz in full_train_sizes), (
        "precondition: full train pool must exceed N=100 to make the test "
        f"meaningful (got {full_train_sizes})"
    )

    out_path = tmp_path / "splits_N100.json"
    write_subsampled_splits(N=100, seed=42, base_splits_path=base_path,
                            out_splits_path=out_path)

    sub = json.loads(out_path.read_text())
    for fi, fold in enumerate(sub["folds"]):
        assert len(fold["train"]) == 100, (
            f"fold {fi}: expected 100 train subjects, got {len(fold['train'])} "
            "(subsampling is a no-op -- the learning curve would be flat)"
        )
        # Subsample must be drawn from that fold's own train pool.
        assert set(fold["train"]).issubset(set(base["folds"][fi]["train"]))
        assert len(set(fold["train"])) == 100, "subsample drew duplicates"


def test_val_set_unchanged_per_fold(tmp_path):
    """Only train is touched; each fold's val list is byte-for-byte preserved."""
    base_path = _write_base(tmp_path)
    base = json.loads(base_path.read_text())

    out_path = tmp_path / "splits_N100.json"
    write_subsampled_splits(N=100, seed=42, base_splits_path=base_path,
                            out_splits_path=out_path)
    sub = json.loads(out_path.read_text())

    for fi, fold in enumerate(sub["folds"]):
        assert fold["val"] == base["folds"][fi]["val"], (
            f"fold {fi}: val set changed -- per-fold comparison would be unfair"
        )
    # Cohort-level keys are preserved verbatim too.
    assert sub["holdout_test"] == base["holdout_test"]
    assert sub["train_val_pool"] == base["train_val_pool"]


def test_subsample_is_deterministic_under_fixed_seed(tmp_path):
    """Re-running with the same seed gives the identical per-fold train subset."""
    base_path = _write_base(tmp_path)

    out_a = tmp_path / "a.json"
    out_b = tmp_path / "b.json"
    write_subsampled_splits(N=150, seed=42, base_splits_path=base_path,
                            out_splits_path=out_a)
    write_subsampled_splits(N=150, seed=42, base_splits_path=base_path,
                            out_splits_path=out_b)

    a = json.loads(out_a.read_text())
    b = json.loads(out_b.read_text())
    for fi in range(len(a["folds"])):
        assert a["folds"][fi]["train"] == b["folds"][fi]["train"], (
            f"fold {fi}: non-deterministic subsample under fixed seed"
        )


def test_different_seeds_give_different_subsets(tmp_path):
    """Distinct seeds select distinct train subsets (the curve's seed-variation)."""
    base_path = _write_base(tmp_path)

    out_42 = tmp_path / "s42.json"
    out_67 = tmp_path / "s67.json"
    write_subsampled_splits(N=150, seed=42, base_splits_path=base_path,
                            out_splits_path=out_42)
    write_subsampled_splits(N=150, seed=67, base_splits_path=base_path,
                            out_splits_path=out_67)

    a = json.loads(out_42.read_text())
    b = json.loads(out_67.read_text())
    # At least one fold's selected train set differs between seeds.
    any_diff = any(
        a["folds"][fi]["train"] != b["folds"][fi]["train"]
        for fi in range(len(a["folds"]))
    )
    assert any_diff, "two different seeds produced identical subsamples"


def test_N_exceeding_pool_is_capped_not_padded(tmp_path):
    """N larger than the fold's train pool keeps the full pool (min(N, |train|))."""
    base_path = _write_base(tmp_path)
    base = json.loads(base_path.read_text())

    out_path = tmp_path / "big.json"
    write_subsampled_splits(N=100_000, seed=42, base_splits_path=base_path,
                            out_splits_path=out_path)
    sub = json.loads(out_path.read_text())
    for fi, fold in enumerate(sub["folds"]):
        assert set(fold["train"]) == set(base["folds"][fi]["train"]), (
            f"fold {fi}: oversize N must keep the full train pool, not pad"
        )


def test_feature_selection_input_is_N_dependent(tmp_path):
    """The train ids feeding XGBoost top-K selection differ at N=100 vs N=400.

    ``compute_top_k_features`` fits XGBoost on ``fold_split['train']`` verbatim;
    the TabPFN/RF cache builders and the residual OLS fit do the same. If the
    subsampled splits change that train list with N, the selected features (and
    every cache) are legitimately N-dependent. This asserts the load-bearing
    seam directly: N=100's per-fold train set is a strict size-100 subset of
    N=400's per-fold train set.
    """
    base_path = _write_base(tmp_path)

    out_100 = tmp_path / "n100.json"
    out_400 = tmp_path / "n400.json"
    write_subsampled_splits(N=100, seed=42, base_splits_path=base_path,
                            out_splits_path=out_100)
    write_subsampled_splits(N=400, seed=42, base_splits_path=base_path,
                            out_splits_path=out_400)

    s100 = json.loads(out_100.read_text())
    s400 = json.loads(out_400.read_text())
    for fi in range(len(s100["folds"])):
        train100 = set(s100["folds"][fi]["train"])
        train400 = set(s400["folds"][fi]["train"])
        assert len(train100) == 100
        assert len(train400) == min(400, len(json.loads(base_path.read_text())["folds"][fi]["train"]))
        assert train100 != train400, (
            f"fold {fi}: top-K selection input identical at N=100 and N=400 "
            "(N does not reach feature selection)"
        )
        assert train100.issubset(train400), (
            f"fold {fi}: smaller-N train set must nest inside larger-N "
            "(shared RNG stream) for a clean learning curve"
        )


def test_topk_output_differs_between_N100_and_N400(tmp_path, monkeypatch):
    """End-to-end: the XGBoost top-K JSON differs at N=100 vs N=400.

    Runs the real ``compute_top_k_features.main`` (real fold-train extraction,
    real XGBoost fit, real argsort) for one fold under the two subsampled
    splits, with the feature/target loaders mocked to a tiny synthetic dataset
    whose informative columns are subject-specific. Because the subsampled train
    set differs with N, the fitted importances -- and thus the selected feature
    indices -- differ. This is the load-bearing proof that N reaches feature
    selection (and, by the shared ``fold_split['train']`` seam, every cache).
    """
    from scripts.resdec_mhe.tabpfn import compute_top_k_features as ctk

    n_subjects = 500
    n_features = 60
    top_k = 10
    all_ids = [f"s{i}" for i in range(n_subjects)]

    # Synthetic features: each subject's signal lives in a distinct column
    # (col = i % n_features) with a large value; everything else is small noise.
    # The subject's target equals that signal, so XGBoost importance concentrates
    # on whichever signal columns are present in the fitted train subset. A
    # different train subset (different N) -> a different importance ranking.
    rng = np.random.default_rng(0)
    feats: dict[str, np.ndarray] = {}
    tgts: dict[str, float] = {}
    for i, sid in enumerate(all_ids):
        x = rng.normal(0.0, 0.01, size=n_features).astype(np.float32)
        col = i % n_features
        x[col] = 5.0
        feats[sid] = x
        tgts[sid] = 5.0 * (1 + (i % n_features))  # distinct per signal column

    monkeypatch.setattr(ctk, "load_features_by_set",
                        lambda *a, **k: feats)
    monkeypatch.setattr(ctk, "load_targets", lambda *a, **k: tgts)
    # FEATURE_SET_SIZES is read only for a log line; pin it so the synthetic
    # 60-dim set does not trip the lookup.
    monkeypatch.setitem(ctk.FEATURE_SET_SIZES, "A", n_features)

    # Build a single-fold base splits where the cohort is large enough that a
    # 100 vs 400 train subsample genuinely differs.
    val = all_ids[:100]
    train = all_ids[100:]
    base = {
        "holdout_test": [],
        "train_val_pool": all_ids,
        "folds": [{"train": train, "val": val}],
    }
    base_path = tmp_path / "splits.json"
    base_path.write_text(json.dumps(base))

    out_100 = tmp_path / "n100"
    out_400 = tmp_path / "n400"
    sub_100 = tmp_path / "splits_100.json"
    sub_400 = tmp_path / "splits_400.json"
    write_subsampled_splits(N=100, seed=42, base_splits_path=base_path,
                            out_splits_path=sub_100)
    write_subsampled_splits(N=400, seed=42, base_splits_path=base_path,
                            out_splits_path=sub_400)

    def _run(splits_file: Path, out_dir: Path):
        class _Args:
            pass
        a = _Args()
        a.splits_path = str(splits_file)
        a.precomputed_dir = str(tmp_path / "precomputed")  # unused (mocked)
        a.metadata_csv = str(tmp_path / "metadata.csv")    # unused (mocked)
        a.output_dir = str(out_dir)
        a.top_k = top_k
        a.feature_set = "A"
        a.seed = 42
        a.xgb_n_estimators = 40
        a.xgb_max_depth = 4
        a.xgb_learning_rate = 0.1
        ctk.main(a)

    _run(sub_100, out_100)
    _run(sub_400, out_400)

    j100 = json.loads((out_100 / f"top_{top_k}_features_fold0.json").read_text())
    j400 = json.loads((out_400 / f"top_{top_k}_features_fold0.json").read_text())
    assert j100["indices"] != j400["indices"], (
        "top-K selection identical at N=100 and N=400 -- N did not reach "
        "feature selection (the learning curve would be flat)"
    )


def test_subsample_nests_monotonically_across_N(tmp_path):
    """N=100 ⊂ N=200 ⊂ N=300 ⊂ N=400 per fold on a realistic (~412) train pool.

    A clean learning curve adds subjects monotonically: a smaller-N train set
    must be a subset of every larger-N set under the same seed, so each curve
    point differs from the next only by the added subjects. ``np.random.choice``
    with ``replace=False`` does NOT have this property (the first n draws depend
    on n); a single seeded ``permutation`` per fold does. This guards the
    permutation implementation directly, on a pool larger than the largest N so
    no N degenerates to the full pool.
    """
    base_path = _write_base(tmp_path)
    base = json.loads(base_path.read_text())
    pool_sizes = [len(f["train"]) for f in base["folds"]]
    assert all(sz > 400 for sz in pool_sizes), (
        f"precondition: every fold's train pool must exceed max N=400 "
        f"(got {pool_sizes}); otherwise nesting is vacuous"
    )

    subs = {}
    for N in (100, 200, 300, 400):
        out = tmp_path / f"s_{N}.json"
        write_subsampled_splits(N=N, seed=42, base_splits_path=base_path,
                                out_splits_path=out)
        subs[N] = json.loads(out.read_text())

    n_folds = len(base["folds"])
    for fi in range(n_folds):
        sets = {N: set(subs[N]["folds"][fi]["train"]) for N in subs}
        assert len(sets[100]) == 100 and len(sets[400]) == 400
        assert sets[100] < sets[200] < sets[300] < sets[400], (
            f"fold {fi}: subsamples do not nest across N "
            f"(sizes {[len(sets[N]) for N in (100, 200, 300, 400)]}); the "
            "learning curve would not add subjects monotonically"
        )


def test_canonical_anchor_extraction_reads_per_fold_ours_r2():
    """The N=516 anchor R² is pulled from best_vs_tabpfn_summary.json's schema.

    That file has top-level ``per_fold`` = list of {fold, n, ours: {r2, ...}};
    it has NO ``per_fold_composite_r2`` / ``per_fold_r2`` key. The extractor must
    read the per-fold ``ours.r2`` values so the N=516 top point is not silently
    dropped from the curve.
    """
    from scripts.resdec_mhe.training.run_learning_curve import (
        extract_canonical_per_fold_r2,
    )

    # Schema 1 (actual reinfer output): per_fold[*].ours.r2
    data_ours = {
        "per_fold": [
            {"fold": 0, "n": 104, "ours": {"r2": 0.44}},
            {"fold": 1, "n": 103, "ours": {"r2": 0.45}},
        ],
    }
    assert extract_canonical_per_fold_r2(data_ours) == [0.44, 0.45]

    # Schema 2 (legacy explicit list) still honored.
    assert extract_canonical_per_fold_r2(
        {"per_fold_r2": [0.4, 0.5]}
    ) == [0.4, 0.5]
    assert extract_canonical_per_fold_r2(
        {"per_fold_composite_r2": [0.41, 0.51]}
    ) == [0.41, 0.51]

    # No usable key -> empty (caller warns + drops anchor explicitly).
    assert extract_canonical_per_fold_r2({"per_fold": [{"fold": 0}]}) == []
    assert extract_canonical_per_fold_r2({}) == []


def test_variant_train_pins_child_to_visible_gpus(tmp_path, monkeypatch):
    """When the combo is CVD-pinned to one GPU, the child 5-fold driver sees 1.

    run_5fold_parallel.sh derives its GPU count from ``nvidia-smi -L``, which
    IGNORES CUDA_VISIBLE_DEVICES (returns the physical count). Under
    --parallel-combos each combo is launched with CUDA_VISIBLE_DEVICES pinned to
    one physical GPU; without an explicit GPU_LIST the child driver would see 2
    GPUs, take the multi-GPU branch, and re-dispatch its folds across BOTH
    physical GPUs (CVD is absolute in a fresh subprocess) -> collision with the
    other concurrent combo. run_train_5fold must therefore pass GPU_LIST matching
    the number of VISIBLE GPUs (from CUDA_VISIBLE_DEVICES), so a 1-GPU-pinned
    child takes the single-GPU branch and inherits the parent's mask.
    """
    from scripts.resdec_mhe.cogn_residual import (
        run_learning_curve_cogn_residual as lc,
    )

    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["env"] = kwargs.get("env", {})
        class _R:
            returncode = 0
        return _R()

    monkeypatch.setattr(lc.subprocess, "run", _fake_run)

    import io
    log = io.StringIO()

    # Child pinned to physical GPU 1 -> exactly one visible device.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    lc.run_train_5fold(
        config_path=tmp_path / "config.yaml",
        output_dir=tmp_path / "folds",
        seed=42, log_handle=log,
        metadata_dir=tmp_path / "meta",
        precomputed_dir=tmp_path / "pre",
        splits_path=tmp_path / "splits.json",
    )
    env_pinned = captured["env"]
    assert env_pinned.get("GPU_LIST") == "0", (
        "single visible GPU must map to GPU_LIST=0 so the child 5-fold driver "
        "takes the single-GPU branch and does not grab both physical GPUs"
    )

    # Two visible GPUs (serial path) -> the child may use both folds-parallel.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    lc.run_train_5fold(
        config_path=tmp_path / "config.yaml",
        output_dir=tmp_path / "folds",
        seed=42, log_handle=log,
        metadata_dir=tmp_path / "meta",
        precomputed_dir=tmp_path / "pre",
        splits_path=tmp_path / "splits.json",
    )
    assert captured["env"].get("GPU_LIST") == "0,1", (
        "two visible GPUs should let the child run folds across both"
    )
