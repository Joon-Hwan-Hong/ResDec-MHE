"""The cogn-residual permutation null must rebuild the SAME residual base as the observed model.

WHY THIS FILE EXISTS (2026-10-09). Every observed cogn-residual model in Table S6 is trained on the
stacked base, (TabPFN + RF) / 2 with sigma the element-wise max, built by the chain's steps 2-4
(_launch_variant_chain.sh). The permutation null rebuilt ONLY the TabPFN cache per permutation and
pointed the encoder at it, so each null tested a different tabular base than the model it was
compared with. These tests drive ``run_one_perm`` with the subprocess runner replaced by a recorder
and assert which builders run, with which settings, on which target, and which base the encoder
is pointed at. On the old TabPFN-only behaviour they fail: no RF step, no stacking step, and the
per-permutation config names ``tabpfn_cache``.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "scripts/resdec_mhe/cogn_residual/run_permutation_test_cogn_residual.py"
_CHAIN = _ROOT / "scripts/resdec_mhe/cogn_residual/_launch_variant_chain.sh"

# The six Table S6 targets whose nulls are being rerun.
_S6_TARGETS = [
    "gpath_only", "copath_all", "multi_axis",
    "copath_axis_tdp_st4", "panel_cts_mmse30_lv", "panel_slope_cogn_global",
]
# Flags that would change an RF or TabPFN fit away from the builder defaults the observed caches used.
_SETTING_FLAGS = {
    "--n-estimators", "--max-depth", "--seed", "--n-inner-folds", "--top-k", "--top-k-dir",
    "--feature-set", "--model-version", "--zscore", "--ignore-pretraining-limits",
    "--predict-train-without-target", "--predict-val-without-target",
}


def _load_script_module():
    spec = importlib.util.spec_from_file_location("_permtest_base", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fixture(tmp_path: Path, base_dirname: str = "stacked_cache") -> tuple[Path, Path]:
    """A residual cache of 5 folds x 6 subjects and an observed config naming ``base_dirname``."""
    cache = tmp_path / "observed" / "cache"
    cache.mkdir(parents=True)
    sids = np.array([f"S{i}" for i in range(6)], dtype=object)
    for f in range(5):
        np.savez(
            cache / f"residual_target_fold{f}.npz", fold=f, subject_ids=sids,
            target=np.linspace(-1, 1, 6).astype(np.float32), alpha=0.0, beta_gpath=-0.5,
        )
    (cache / "summary.json").write_text(json.dumps({"axes": ["gpath"]}))
    cfg = tmp_path / "observed.yaml"
    base = tmp_path / "observed" / base_dirname
    OmegaConf.save(OmegaConf.create({"data": {
        "residualize_against": {"axes": ["gpath"], "cache_dir": str(cache)},
        "tabpfn_oof_dir": str(base), "tabpfn_outer_dir": str(base),
    }}), cfg)
    return cache, cfg


def _run_recorded(mod, monkeypatch, tmp_path, cache, cfg, base_kind):
    """Run one permutation with every subprocess replaced by a recorder; fake the training output."""
    calls = []

    def fake_run(cmd, log_handle, step_name, env):
        calls.append((step_name, [str(c) for c in cmd], dict(env)))
        if step_name == "train 5 folds":
            out = Path(env["OUTROOT"])
            for f in range(5):
                (out / f"fold{f}").mkdir(parents=True, exist_ok=True)
                np.savez(out / f"fold{f}/val_predictions_final.npz",
                         subject_ids=np.array([f"S{i}" for i in range(6)], dtype=object),
                         predictions=np.zeros(6, dtype=np.float32))

    monkeypatch.setattr(mod, "_run_step_env", fake_run)
    kwargs = dict(
        perm_seed=3, output_base=tmp_path / "null", base_residual_cache_dir=cache,
        base_variant_config=cfg, metadata_path=tmp_path / "meta",
        precomputed_dir=tmp_path / "pre", splits_path=tmp_path / "splits.json", gpus=[0],
    )
    # Passed only where accepted, so the pre-fix script runs to its BEHAVIOUR and fails on what
    # it builds rather than on a signature mismatch.
    if "base_kind" in inspect.signature(mod.run_one_perm).parameters:
        kwargs["base_kind"] = base_kind
    result = mod.run_one_perm(**kwargs)
    return calls, result


def _script_of(cmd: list[str]) -> str:
    return next(Path(c).name for c in cmd if c.endswith(".py"))


def test_the_null_rebuilds_tabpfn_AND_rf_and_stacks_them_on_the_permuted_target(tmp_path, monkeypatch):
    mod = _load_script_module()
    cache, cfg = _fixture(tmp_path)
    calls, result = _run_recorded(mod, monkeypatch, tmp_path, cache, cfg, "stacked")
    perm_dir = tmp_path / "null" / "perm_3"

    builders = [_script_of(c) for name, c, _ in calls if name != "train 5 folds"]
    assert builders == [
        "build_tabpfn_cache_cogn_residual.py",
        "build_rf_cache_cogn_residual.py",
        "build_stacked_cache_cogn_residual.py",
    ], "the null must rebuild the observed stacked base, not TabPFN alone"

    by_name = {name: (c, env) for name, c, env in calls}
    for step in ("build TabPFN cache", "build RF cache"):
        cmd, _ = by_name[step]
        # Fitted on the PERMUTED target, never the observed one.
        assert cmd[cmd.index("--residual-cache-dir") + 1] == str(perm_dir / "residual_cache")
        assert not (_SETTING_FLAGS & set(cmd)), f"{step} overrides a builder default: {cmd}"

    stack_cmd, _ = by_name["build stacked cache"]
    assert stack_cmd[stack_cmd.index("--tabpfn-cache-dir") + 1] == str(perm_dir / "tabpfn_cache")
    assert stack_cmd[stack_cmd.index("--rf-cache-dir") + 1] == str(perm_dir / "rf_cache")

    perm_cfg = OmegaConf.load(perm_dir / "variant_perm.yaml")
    assert Path(perm_cfg.data.tabpfn_oof_dir) == perm_dir / "stacked_cache"
    assert Path(perm_cfg.data.tabpfn_outer_dir) == perm_dir / "stacked_cache"
    assert result["base_kind"] == "stacked"

    # The RF step is capped like the observed chain's step 3 (numerically inert: fixed random_state).
    _, rf_env = by_name["build RF cache"]
    assert rf_env["LOKY_MAX_CPU_COUNT"] == rf_env["OMP_NUM_THREADS"]


def test_the_null_invokes_the_same_builders_as_the_observed_chain_with_no_extra_settings(tmp_path, monkeypatch):
    """Bind the null to the chain that built the observed caches, not to a list in this file."""
    mod = _load_script_module()
    chain = _CHAIN.read_text()
    chain_builders = re.findall(r"cogn_residual/(build_(?:tabpfn|rf|stacked)_cache_cogn_residual\.py)", chain)
    assert chain_builders == [
        "build_tabpfn_cache_cogn_residual.py",
        "build_rf_cache_cogn_residual.py",
        "build_stacked_cache_cogn_residual.py",
    ]
    commands = "\n".join(ln for ln in chain.splitlines() if not ln.lstrip().startswith("#"))
    assert not (_SETTING_FLAGS & set(re.findall(r"--[a-z-]+", commands))), (
        "the observed chain now passes a builder setting; the null must pass the same one"
    )
    cache, cfg = _fixture(tmp_path)
    calls, _ = _run_recorded(mod, monkeypatch, tmp_path, cache, cfg, "stacked")
    null_builders = [_script_of(c) for name, c, _ in calls if name != "train 5 folds"]
    assert null_builders == chain_builders


@pytest.mark.parametrize("target", _S6_TARGETS)
def test_every_table_s6_observed_model_is_read_as_a_stacked_base(target):
    mod = _load_script_module()
    cfg = _ROOT / f"configs/resdec_mhe/cogn_residual/{target}.yaml"
    assert mod._observed_base_kind(cfg) == "stacked"


def test_a_tabpfn_only_observed_model_keeps_a_tabpfn_only_null(tmp_path, monkeypatch):
    """The base follows the observed config: a TabPFN-base arm is nulled on a TabPFN base."""
    mod = _load_script_module()
    cache, cfg = _fixture(tmp_path, "tabpfn_cache")
    assert mod._observed_base_kind(cfg) == "tabpfn"
    calls, _ = _run_recorded(mod, monkeypatch, tmp_path, cache, cfg, "tabpfn")
    assert [_script_of(c) for n, c, _ in calls if n != "train 5 folds"] == [
        "build_tabpfn_cache_cogn_residual.py"]


def test_an_unrecognised_base_directory_is_refused_rather_than_defaulted(tmp_path):
    mod = _load_script_module()
    _, cfg = _fixture(tmp_path, "some_other_cache")
    with pytest.raises(ValueError, match="not one of"):
        mod._observed_base_kind(cfg)


def _write_base(d: Path, y: float, sigma: float, sids) -> None:
    d.mkdir(parents=True, exist_ok=True)
    n = len(sids)
    for f in range(5):
        np.savez(d / f"tabpfn_oof_fold{f}.npz", subject_ids=np.array(sids, dtype=object),
                 y_true=np.zeros(n, np.float32), y_tabpfn_oof=np.full(n, y, np.float32),
                 sigma_tabpfn_oof=np.full(n, sigma, np.float32))
        np.savez(d / f"tabpfn_outer_fold{f}.npz", val_subject_ids=np.array(sids, dtype=object),
                 y_true=np.zeros(n, np.float32), y_tabpfn=np.full(n, y, np.float32),
                 sigma_tabpfn=np.full(n, sigma, np.float32), train_n=n)


def test_the_observed_stacked_cache_must_be_the_mean_of_its_siblings(tmp_path):
    mod = _load_script_module()
    sids = ["A", "B", "C"]
    _write_base(tmp_path / "tabpfn_cache", 1.0, 0.2, sids)
    _write_base(tmp_path / "rf_cache", 3.0, 0.5, list(reversed(sids)))
    _write_base(tmp_path / "stacked_cache", 2.0, 0.5, sids)
    mod._verify_observed_stacked_base(tmp_path / "stacked_cache")

    _write_base(tmp_path / "stacked_cache", 1.0, 0.2, sids)  # a TabPFN-only base under the stacked name
    with pytest.raises(ValueError, match="is not"):
        mod._verify_observed_stacked_base(tmp_path / "stacked_cache")


# ---------------------------------------------------------------- perf training path (2026-10-09)
def _run_recorded_perf(mod, monkeypatch, tmp_path, cache, cfg, splits_env=""):
    """Run one permutation on the perf path with Popen/run/_run_step_env replaced by recorders."""
    events = []

    class FakePopen:
        def __init__(self, cmd, stdout=None, stderr=None, env=None):
            self.cmd = [str(c) for c in cmd]
            events.append(("start", _script_of(self.cmd), self.cmd, dict(env)))

        def wait(self):
            events.append(("end", _script_of(self.cmd)))
            return 0

    def fake_step(cmd, log_handle, step_name, env):
        events.append(("step", _script_of([str(c) for c in cmd]), [str(c) for c in cmd], dict(env)))

    class Res:
        returncode = 0

    def fake_run(cmd, stdout=None, stderr=None, env=None):
        cmd = [str(c) for c in cmd]
        events.append(("fold", _script_of(cmd), cmd, dict(env)))
        out = Path(cmd[cmd.index("--output-dir") + 1])
        i = cmd.index("--folds") + 1
        while i < len(cmd) and not cmd[i].startswith("--"):
            f = int(cmd[i]); i += 1
            (out / f"fold{f}").mkdir(parents=True, exist_ok=True)
            np.savez(out / f"fold{f}/val_predictions_final.npz",
                     subject_ids=np.array([f"S{i}" for i in range(6)], dtype=object),
                     predictions=np.zeros(6, dtype=np.float32))
        return Res()

    monkeypatch.setattr(mod.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    monkeypatch.setattr(mod, "_run_step_env", fake_step)
    if splits_env:
        monkeypatch.setenv("SPLITS_PATH", splits_env)
    else:
        monkeypatch.delenv("SPLITS_PATH", raising=False)
    result = mod.run_one_perm(
        perm_seed=3, output_base=tmp_path / "null", base_residual_cache_dir=cache,
        base_variant_config=cfg, metadata_path=tmp_path / "meta",
        precomputed_dir=tmp_path / "pre", splits_path=tmp_path / "splits.json", gpus=[0],
        base_kind="stacked", train_path="perf",
    )
    return events, result


def test_perf_path_runs_the_same_builders_with_tabpfn_and_rf_concurrent(tmp_path, monkeypatch):
    mod = _load_script_module()
    cache, cfg = _fixture(tmp_path)
    ev_perf, result = _run_recorded_perf(mod, monkeypatch, tmp_path, cache, cfg)
    calls_dep, _ = _run_recorded(mod, monkeypatch, tmp_path / "dep", cache, cfg, "stacked")
    builders_dep = {_script_of(c): c for name, c, _ in calls_dep if name != "train 5 folds"}
    starts = [e for e in ev_perf if e[0] in ("start", "end", "step")]
    # Both independent builders start before either is waited for; stacking runs after both end.
    order = [(e[0], e[1]) for e in starts]
    assert order[:2] == [("start", "build_tabpfn_cache_cogn_residual.py"),
                         ("start", "build_rf_cache_cogn_residual.py")]
    assert order.index(("step", "build_stacked_cache_cogn_residual.py")) > max(
        order.index(("end", "build_tabpfn_cache_cogn_residual.py")),
        order.index(("end", "build_rf_cache_cogn_residual.py")))
    # Same argv as the deployed path, apart from the per-run output directory.
    for e in starts:
        if e[0] in ("start", "step"):
            norm = lambda c: [x.replace(str(tmp_path / "dep"), str(tmp_path)) for x in c]  # noqa: E731
            assert e[2] == norm(builders_dep[e[1]]), e[1]
    assert result["train_path"] == "perf"


def test_perf_path_trains_each_fold_with_train_perf_and_the_driver_arguments(tmp_path, monkeypatch):
    mod = _load_script_module()
    cache, cfg = _fixture(tmp_path)
    monkeypatch.delenv("PERMNULL_FOLD_WORKERS", raising=False)
    ev, _ = _run_recorded_perf(mod, monkeypatch, tmp_path, cache, cfg, splits_env="/x/splits_slope468.json")
    workers = [e for e in ev if e[0] == "fold"]
    assert len(workers) == 1, "one in-process worker trains all five folds"
    cmd = workers[0][2]
    assert workers[0][1] == "train_perf.py"
    assert cmd[:3] == ["uv", "run", "python"]
    i = cmd.index("--folds")
    assert cmd[i + 1:i + 6] == ["0", "1", "2", "3", "4"]
    # run_5fold_parallel.sh's flags, with --folds in place of --fold; the seed is the null's fixed 42.
    flags = [c for c in cmd if c.startswith("--")]
    assert flags == ["--config", "--folds", "--output-dir", "--seed", "--metadata-path",
                     "--precomputed-dir", "--splits-path"]
    assert cmd[cmd.index("--seed") + 1] == "42"
    assert cmd[cmd.index("--splits-path") + 1] == "/x/splits_slope468.json"
    assert cmd[cmd.index("--config") + 1].endswith("variant_perm.yaml")
    assert workers[0][3]["OMP_NUM_THREADS"] == "8"


def test_train_path_env_is_validated(monkeypatch):
    mod = _load_script_module()
    monkeypatch.delenv("PERMNULL_TRAIN_PATH", raising=False)
    assert mod._train_path_from_env() == "deployed"
    monkeypatch.setenv("PERMNULL_TRAIN_PATH", "perf")
    assert mod._train_path_from_env() == "perf"
    monkeypatch.setenv("PERMNULL_TRAIN_PATH", "fast")
    with pytest.raises(ValueError):
        mod._train_path_from_env()
