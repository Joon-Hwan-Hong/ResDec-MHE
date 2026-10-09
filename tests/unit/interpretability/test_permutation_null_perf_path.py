"""Perf training path: fold workers (PERMNULL_FOLD_WORKERS) and failure handling.

Builder order/argv and the single-worker argv are covered in test_permutation_null_base_fidelity.py.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.unit.interpretability.test_permutation_null_base_fidelity import _fixture, _load_script_module


def _folds_of(cmd):
    i = cmd.index("--folds") + 1
    out = []
    while i < len(cmd) and not cmd[i].startswith("--"):
        out.append(int(cmd[i])); i += 1
    return out


def _drive(mod, monkeypatch, tmp_path, workers="1", fail_fold=None):
    cache, cfg = _fixture(tmp_path)
    launched = []

    def write(cmd):
        out = Path(cmd[cmd.index("--output-dir") + 1])
        for f in _folds_of(cmd):
            if f == fail_fold:
                continue
            (out / f"fold{f}").mkdir(parents=True, exist_ok=True)
            np.savez(out / f"fold{f}/val_predictions_final.npz",
                     subject_ids=np.array([f"S{i}" for i in range(6)], dtype=object),
                     predictions=np.zeros(6, dtype=np.float32))

    class P:
        def __init__(self, cmd, stdout=None, stderr=None, env=None):
            self.cmd = [str(c) for c in cmd]
            if self.cmd[3].endswith("train_perf.py"):
                launched.append(self.cmd); write(self.cmd)

        def wait(self):
            return 1 if (fail_fold is not None and self.cmd[3].endswith("train_perf.py")
                         and fail_fold in _folds_of(self.cmd)) else 0

    def run(cmd, stdout=None, stderr=None, env=None, **kw):
        p = P(cmd)
        return subprocess.CompletedProcess(cmd, p.wait())

    monkeypatch.setattr(mod.subprocess, "Popen", P)
    monkeypatch.setattr(mod.subprocess, "run", run)
    monkeypatch.setattr(mod, "_run_step_env", lambda *a, **k: None)
    monkeypatch.setenv("PERMNULL_FOLD_WORKERS", workers)
    res = mod.run_one_perm(perm_seed=3, output_base=tmp_path / "null", base_residual_cache_dir=cache,
                           base_variant_config=cfg, metadata_path=tmp_path / "meta",
                           precomputed_dir=tmp_path / "pre", splits_path=tmp_path / "splits.json",
                           gpus=[0], base_kind="stacked", train_path="perf")
    return launched, res


def test_two_workers_split_the_folds_and_cover_all_five(tmp_path, monkeypatch):
    mod = _load_script_module()
    launched, res = _drive(mod, monkeypatch, tmp_path, workers="2")
    assert [_folds_of(c) for c in launched] == [[0, 2, 4], [1, 3]]
    assert len(res["per_fold_r2_true"]) == 5


def test_a_failed_fold_fails_the_permutation(tmp_path, monkeypatch):
    mod = _load_script_module()
    with pytest.raises(RuntimeError, match="folds without predictions \\[2\\]"):
        _drive(mod, monkeypatch, tmp_path, workers="1", fail_fold=2)
