"""Tests for the ROSMAP fidelity anchor driver (whole-model Phase 1, Task 1.5 / G1).

The driver re-runs each seam'd EXISTING encoder attribution method on ROSMAP
(the ``--cohort rosmap`` default path, made byte-identical to the deployed method
by the Task-1.2 seam), then confirms each method's per-CT P6 score vector
reproduces the CACHED v8 result with Spearman >= 0.99. Any method < 0.99 STOPS
(the G1 gate).

These tests exercise the COMPARE stage, the GATE, the method->cached-file mapping,
and the exact subprocess invocations, WITHOUT invoking the real GPU attribution
scripts (subprocess is mocked or --skip-run is used). No GPU, no heavy run.

The P6 extraction is NOT reimplemented: the driver imports
``_ct_score_from_captum/_attention/_loco`` from ``make_consensus_heatmap_figure``.
The fixtures below use the REAL cached-JSON field names so the extractor wiring is
exercised end to end.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tests.conftest import WORKTREE_ROOT

from scripts.resdec_mhe.whole_model import run_fidelity_anchor as mod


# --------------------------------------------------------------------------- #
# Synthetic JSON fixtures with the REAL cached-JSON field names
# --------------------------------------------------------------------------- #
_CTS = ["CT_A", "CT_B", "CT_C", "CT_D", "CT_E", "CT_F"]
# Strictly-descending distinct scores -> a well-defined per-CT ranking.
_SCORES = {ct: v for ct, v in zip(_CTS, [0.5, 0.4, 0.3, 0.25, 0.1, 0.05])}


def _captum_json(scores: dict[str, float], n_genes: int = 3) -> dict:
    """A captum-style summary. ``_ct_score_from_captum`` = mean over each CT's
    top genes of ``mean_abs_attribution``; all genes share the CT value so the
    per-CT score equals ``scores[ct]``."""
    return {
        "n_subjects": 3,
        "n_cell_types": len(scores),
        "n_genes": 10,
        "top_genes_per_cell_type": {
            ct: [
                {"gene": f"{ct}_G{i}", "mean_abs_attribution": float(val)}
                for i in range(n_genes)
            ]
            for ct, val in scores.items()
        },
    }


def _attention_json(block_scores: dict[str, dict[str, float]]) -> dict:
    """An attention-style summary. Each method sub-block carries
    ``rank_by_mean_importance``; ``_ct_score_from_attention`` reads
    ``mean_importance`` per CT. Also includes the non-method ``cohort`` and
    ``provenance`` blocks the real file carries (the driver must ignore them)."""
    out: dict = {}
    for bk, scores in block_scores.items():
        out[bk] = {
            "rank_by_mean_importance": [
                {"cell_type": ct, "mean_importance": float(val)}
                for ct, val in scores.items()
            ]
        }
    out["cohort"] = {"n_subjects": 3, "n_cell_types": len(next(iter(block_scores.values())))}
    out["provenance"] = {"git_commit": "test"}
    return out


def _loco_json(scores: dict[str, float]) -> dict:
    """A LOCO-style summary. ``_ct_score_from_loco`` = -delta_r2_vs_canonical, so
    to target a score ``s`` we store ``delta = -s``."""
    return {
        "per_cell_type": [
            {"cell_type_index": i, "cell_type": ct, "delta_r2_vs_canonical": -float(val)}
            for i, (ct, val) in enumerate(scores.items())
        ],
        "provenance": {"git_commit": "test"},
    }


def _reverse_scores(scores: dict[str, float]) -> dict[str, float]:
    """Assign the reversed value ranking to the same CT keys (Spearman -> -1)."""
    cts = list(scores.keys())
    vals = list(scores.values())
    return {ct: v for ct, v in zip(cts, reversed(vals))}


def _scale_scores(scores: dict[str, float], factor: float, shift: float) -> dict[str, float]:
    """Affine, order-preserving perturbation (Spearman stays 1.0): mimics the
    GPU/TabPFN rerun magnitude jitter the anchor must be robust to."""
    return {ct: v * factor + shift for ct, v in scores.items()}


def _write_full_tree(root: Path, scores_by_method: dict[str, dict[str, float]]) -> None:
    """Write the full 4-subdir per-method JSON tree under ``root`` (mirrors the
    layout the seam'd scripts write via --out-dir). ``scores_by_method`` maps the
    9 method labels to their per-CT score dicts."""
    ig = root / "captum_ig"
    rob = root / "captum_robustness"
    attn = root / "attention_attribution"
    loco = root / "loco_zero_out"
    for d in (ig, rob, attn, loco):
        d.mkdir(parents=True, exist_ok=True)
    (ig / "composite_attribution_summary.json").write_text(
        json.dumps(_captum_json(scores_by_method["IG"]))
    )
    (rob / "gradientshap_attribution_summary.json").write_text(
        json.dumps(_captum_json(scores_by_method["GradientSHAP"]))
    )
    (rob / "smoothgrad_attribution_summary.json").write_text(
        json.dumps(_captum_json(scores_by_method["SmoothGrad"]))
    )
    (attn / "attention_attribution_summary.json").write_text(
        json.dumps(
            _attention_json(
                {
                    "attnlrp": scores_by_method["AttnLRP"],
                    "gmar": scores_by_method["GMAR"],
                    "gaf_af": scores_by_method["GAF AF"],
                    "gaf_agf": scores_by_method["GAF AGF"],
                    "gaf_gf": scores_by_method["GAF GF"],
                }
            )
        )
    )
    (loco / "loco_per_celltype.json").write_text(
        json.dumps(_loco_json(scores_by_method["LOCO"]))
    )


_ALL_METHOD_LABELS = [
    "IG",
    "GradientSHAP",
    "SmoothGrad",
    "AttnLRP",
    "GMAR",
    "GAF AF",
    "GAF AGF",
    "GAF GF",
    "LOCO",
]


def _all_pass_tree(root: Path) -> None:
    _write_full_tree(root, {m: dict(_SCORES) for m in _ALL_METHOD_LABELS})


# --------------------------------------------------------------------------- #
# spearman_of_aligned — the core compare primitive
# --------------------------------------------------------------------------- #
def test_identical_scores_give_spearman_one():
    rho, n_shared = mod.spearman_of_aligned(dict(_SCORES), dict(_SCORES))
    assert n_shared == len(_SCORES)
    assert rho == pytest.approx(1.0)


def test_order_preserving_perturbation_stays_spearman_one():
    """Magnitude jitter that preserves the per-CT ranking (the expected GPU-rerun
    behavior) keeps Spearman at 1.0 >= 0.99 -> PASS."""
    fresh = _scale_scores(_SCORES, factor=1.03, shift=1e-4)
    rho, n_shared = mod.spearman_of_aligned(fresh, dict(_SCORES))
    assert n_shared == len(_SCORES)
    assert rho == pytest.approx(1.0)
    assert rho >= mod.GATE_THRESHOLD


def test_single_adjacent_swap_large_n_stays_above_threshold():
    """One adjacent-rank swap in a 20-CT vector -> Spearman ~0.9985 >= 0.99, still
    PASS (the anchor tolerates a hair of rank jitter, but not a real re-ordering)."""
    cts = [f"CT_{i:02d}" for i in range(20)]
    cached = {ct: float(20 - i) for i, ct in enumerate(cts)}  # descending
    fresh = dict(cached)
    # swap the values of two adjacent-rank CTs
    fresh[cts[5]], fresh[cts[6]] = cached[cts[6]], cached[cts[5]]
    rho, n_shared = mod.spearman_of_aligned(fresh, cached)
    assert n_shared == 20
    assert 0.99 <= rho < 1.0


def test_reversed_scores_give_low_spearman():
    """A fully reversed per-CT vector -> Spearman -1.0 << 0.99 -> GATE FAIL."""
    fresh = _reverse_scores(_SCORES)
    rho, n_shared = mod.spearman_of_aligned(fresh, dict(_SCORES))
    assert n_shared == len(_SCORES)
    assert rho == pytest.approx(-1.0)
    assert rho < mod.GATE_THRESHOLD


def test_alignment_uses_only_shared_cell_types():
    fresh = {**_SCORES, "EXTRA_CT": 9.9}
    cached = dict(_SCORES)
    rho, n_shared = mod.spearman_of_aligned(fresh, cached)
    assert n_shared == len(_SCORES)  # EXTRA_CT dropped
    assert rho == pytest.approx(1.0)


def test_too_few_shared_cts_is_ill_defined():
    """< 3 shared CTs -> Spearman ill-defined; the primitive returns NaN so the
    gate can flag it (a real method has 31 CTs; this guards the degenerate path)."""
    rho, n_shared = mod.spearman_of_aligned({"A": 1.0, "B": 2.0}, {"A": 1.0, "B": 2.0})
    assert n_shared == 2
    assert math.isnan(rho)


# --------------------------------------------------------------------------- #
# compare_one — file-level extractor wiring (captum / attention block / loco)
# --------------------------------------------------------------------------- #
def test_compare_one_captum_identical(tmp_path):
    fresh = tmp_path / "fresh.json"
    cached = tmp_path / "cached.json"
    fresh.write_text(json.dumps(_captum_json(_SCORES)))
    cached.write_text(json.dumps(_captum_json(_SCORES)))
    rec = mod.compare_one("IG", mod._ct_score_from_captum, fresh, cached)
    assert rec["label"] == "IG"
    assert rec["spearman"] == pytest.approx(1.0)
    assert rec["n_shared"] == len(_SCORES)


def test_compare_one_attention_block_reversed(tmp_path):
    """The attention extractor must index the correct sub-block; a reversed
    fresh block yields Spearman -1.0."""
    fresh = tmp_path / "fresh.json"
    cached = tmp_path / "cached.json"
    cached.write_text(json.dumps(_attention_json({"attnlrp": _SCORES})))
    fresh.write_text(json.dumps(_attention_json({"attnlrp": _reverse_scores(_SCORES)})))
    extract = mod.attention_block_extractor("attnlrp")
    rec = mod.compare_one("AttnLRP", extract, fresh, cached)
    assert rec["spearman"] == pytest.approx(-1.0)


def test_compare_one_loco_identical(tmp_path):
    fresh = tmp_path / "fresh.json"
    cached = tmp_path / "cached.json"
    fresh.write_text(json.dumps(_loco_json(_SCORES)))
    cached.write_text(json.dumps(_loco_json(_SCORES)))
    rec = mod.compare_one("LOCO", mod._ct_score_from_loco, fresh, cached)
    assert rec["spearman"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# resolve_comparison_paths — method -> cached/fresh file mapping (9 methods)
# --------------------------------------------------------------------------- #
_EXPECTED_CACHED_RELPATH = {
    "IG": "captum_ig/composite_attribution_summary.json",
    "GradientSHAP": "captum_robustness/gradientshap_attribution_summary.json",
    "SmoothGrad": "captum_robustness/smoothgrad_attribution_summary.json",
    "AttnLRP": "attention_attribution/attention_attribution_summary.json",
    "GMAR": "attention_attribution/attention_attribution_summary.json",
    "GAF AF": "attention_attribution/attention_attribution_summary.json",
    "GAF AGF": "attention_attribution/attention_attribution_summary.json",
    "GAF GF": "attention_attribution/attention_attribution_summary.json",
    "LOCO": "loco_zero_out/loco_per_celltype.json",
}


def test_comparison_paths_map_to_the_expected_cached_files():
    comps = mod.resolve_comparison_paths("ANCHOR", "CACHED")
    by_label = {c["label"]: c for c in comps}
    assert set(by_label) == set(_EXPECTED_CACHED_RELPATH)
    for label, rel in _EXPECTED_CACHED_RELPATH.items():
        assert by_label[label]["cached_path"] == str(Path("CACHED") / rel)
        assert by_label[label]["fresh_path"] == str(Path("ANCHOR") / rel)


def test_comparison_covers_nine_methods_and_excludes_model_free():
    """Wasserstein + CMI are model-free (not seam'd by Task 1.2) -> EXEMPT from the
    anchor. The anchor covers exactly the 9 seam'd encoder methods."""
    labels = [c["label"] for c in mod.resolve_comparison_paths("A", "C")]
    assert len(labels) == 9
    assert "Wasserstein" not in labels
    assert "CMI" not in labels


# --------------------------------------------------------------------------- #
# build_rerun_commands — the EXACT subprocess invocations (v8 args)
# --------------------------------------------------------------------------- #
def test_rerun_commands_cover_four_jobs():
    cmds = mod.build_rerun_commands("ANCHOR", python_exe="PY")
    names = [name for name, _ in cmds]
    assert names == ["ig", "gradshap", "attention", "loco"]


def test_rerun_ig_command_has_v8_args_and_redirected_out_dir():
    cmds = dict(mod.build_rerun_commands("ANCHOR", python_exe="PY"))
    argv = cmds["ig"]
    assert argv[0] == "PY"
    assert argv[1].endswith("captum_composite_attribution.py")
    # v8 args
    assert _pair(argv, "--n-steps") == "50"
    assert _pair(argv, "--internal-batch-size") == "4"
    assert _pair(argv, "--top-k") == "50"
    assert _pair(argv, "--pred-root") == "outputs/canonical/p5_canonical_seed42"
    assert _pair(argv, "--cohort") == "rosmap"
    # deployed config ships placeholders -> real paths supplied on every job
    assert _pair(argv, "--metadata-path") == "data/metadata_ROSMAP"
    assert _pair(argv, "--precomputed-dir") == "data/precomputed"
    # out-dir redirected into the anchor tree (never clobbers cached v8)
    assert _pair(argv, "--out-dir") == str(Path("ANCHOR") / "captum_ig")


def test_rerun_gradshap_command_has_gs_and_sg_knobs():
    cmds = dict(mod.build_rerun_commands("ANCHOR", python_exe="PY"))
    argv = cmds["gradshap"]
    assert argv[1].endswith("gradient_shap_smoothgrad_attribution.py")
    assert _pair(argv, "--gs-n-samples") == "20"
    assert _pair(argv, "--gs-n-baselines") == "5"
    assert _pair(argv, "--sg-n-samples") == "10"
    assert _pair(argv, "--n-steps") == "50"
    assert _pair(argv, "--cohort") == "rosmap"
    assert _pair(argv, "--metadata-path") == "data/metadata_ROSMAP"
    assert _pair(argv, "--precomputed-dir") == "data/precomputed"
    assert _pair(argv, "--out-dir") == str(Path("ANCHOR") / "captum_robustness")


def test_rerun_attention_command_has_required_roots():
    cmds = dict(mod.build_rerun_commands("ANCHOR", python_exe="PY"))
    argv = cmds["attention"]
    assert argv[1].endswith("run_attention_attribution.py")
    assert _pair(argv, "--pred-root") == "outputs/canonical/p5_canonical_seed42"
    assert _pair(argv, "--top-k") == "10"
    assert _pair(argv, "--cohort") == "rosmap"
    assert _pair(argv, "--metadata-path") == "data/metadata_ROSMAP"
    assert _pair(argv, "--precomputed-dir") == "data/precomputed"
    assert _pair(argv, "--out-dir") == str(Path("ANCHOR") / "attention_attribution")


def test_rerun_loco_command_has_v8_args():
    cmds = dict(mod.build_rerun_commands("ANCHOR", python_exe="PY"))
    argv = cmds["loco"]
    assert argv[1].endswith("run_loco_zero_out.py")
    assert _pair(argv, "--n-cell-types") == "31"
    assert _pair(argv, "--canonical-dir") == "outputs/canonical/p5_canonical_seed42"
    assert _pair(argv, "--tabpfn-dir") == "data/canonical"
    assert _pair(argv, "--cohort") == "rosmap"
    assert _pair(argv, "--metadata-path") == "data/metadata_ROSMAP"
    assert _pair(argv, "--precomputed-dir") == "data/precomputed"
    assert _pair(argv, "--out-dir") == str(Path("ANCHOR") / "loco_zero_out")


def _pair(argv: list[str], flag: str) -> str:
    """Return the value following ``flag`` in a flat argv list."""
    i = argv.index(flag)
    return argv[i + 1]


def test_rerun_jobs_select_subset():
    cmds = mod.build_rerun_commands("ANCHOR", python_exe="PY", jobs=["loco"])
    assert [name for name, _ in cmds] == ["loco"]


def test_every_job_supplies_real_metadata_and_precomputed_paths():
    """The deployed config ships placeholder metadata_path/precomputed_dir, so ALL four
    re-run commands MUST pass the real ROSMAP paths or they crash at _fold_loader."""
    for _name, argv in mod.build_rerun_commands("ANCHOR", python_exe="PY"):
        assert _pair(argv, "--metadata-path") == "data/metadata_ROSMAP"
        assert _pair(argv, "--precomputed-dir") == "data/precomputed"


def test_rosmap_data_paths_are_overridable():
    cmds = dict(
        mod.build_rerun_commands(
            "ANCHOR", python_exe="PY",
            metadata_path="alt/meta", precomputed_dir="alt/pre",
        )
    )
    for job in ("ig", "gradshap", "attention", "loco"):
        assert _pair(cmds[job], "--metadata-path") == "alt/meta"
        assert _pair(cmds[job], "--precomputed-dir") == "alt/pre"


# --------------------------------------------------------------------------- #
# run_compare_stage + gate
# --------------------------------------------------------------------------- #
def test_compare_stage_all_pass(tmp_path):
    cached = tmp_path / "cached"
    anchor = tmp_path / "anchor"
    _all_pass_tree(cached)
    # fresh = order-preserving jitter of cached
    _write_full_tree(
        anchor,
        {m: _scale_scores(_SCORES, 1.01, 1e-5) for m in _ALL_METHOD_LABELS},
    )
    report = mod.run_compare_stage(anchor, cached)
    assert report["all_pass"] is True
    assert report["n_methods"] == 9
    assert report["n_fail"] == 0
    assert all(m["pass"] for m in report["methods"])
    assert all(m["n_shared"] == len(_SCORES) for m in report["methods"])


def test_compare_stage_one_method_fails(tmp_path):
    cached = tmp_path / "cached"
    anchor = tmp_path / "anchor"
    _all_pass_tree(cached)
    fresh = {m: dict(_SCORES) for m in _ALL_METHOD_LABELS}
    fresh["GMAR"] = _reverse_scores(_SCORES)  # break exactly one method
    _write_full_tree(anchor, fresh)
    report = mod.run_compare_stage(anchor, cached)
    assert report["all_pass"] is False
    assert report["n_fail"] == 1
    failed = [m for m in report["methods"] if not m["pass"]]
    assert [m["label"] for m in failed] == ["GMAR"]
    assert failed[0]["spearman"] < mod.GATE_THRESHOLD


def test_evaluate_gate_pass_and_fail():
    passing = {"methods": [{"label": "IG", "pass": True}, {"label": "GMAR", "pass": True}]}
    failing = {"methods": [{"label": "IG", "pass": True}, {"label": "GMAR", "pass": False}]}
    assert mod.evaluate_gate(passing) is True
    assert mod.evaluate_gate(failing) is False


# --------------------------------------------------------------------------- #
# main() — skip-run (no subprocess) + gate exit codes
# --------------------------------------------------------------------------- #
def test_main_skip_run_does_not_invoke_subprocess(tmp_path, monkeypatch):
    cached = tmp_path / "cached"
    anchor = tmp_path / "anchor"
    _all_pass_tree(cached)
    _all_pass_tree(anchor)  # fresh present (as if a prior run wrote them)

    def _boom(*a, **k):  # pragma: no cover - must NOT be called
        raise AssertionError("subprocess.run must not be called on --skip-run")

    monkeypatch.setattr(mod.subprocess, "run", _boom)
    rc = mod.main(
        [
            "--skip-run",
            "--anchor-root", str(anchor),
            "--cached-root", str(cached),
            "--report-path", str(tmp_path / "report.json"),
        ]
    )
    assert rc == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["all_pass"] is True


def test_main_skip_run_gate_fail_returns_nonzero(tmp_path, monkeypatch):
    cached = tmp_path / "cached"
    anchor = tmp_path / "anchor"
    _all_pass_tree(cached)
    fresh = {m: dict(_SCORES) for m in _ALL_METHOD_LABELS}
    fresh["IG"] = _reverse_scores(_SCORES)
    _write_full_tree(anchor, fresh)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    rc = mod.main(
        [
            "--skip-run",
            "--anchor-root", str(anchor),
            "--cached-root", str(cached),
            "--report-path", str(tmp_path / "report.json"),
        ]
    )
    assert rc != 0


def test_main_full_run_invokes_subprocess_once_per_job(tmp_path, monkeypatch):
    cached = tmp_path / "cached"
    anchor = tmp_path / "anchor"
    _all_pass_tree(cached)
    _all_pass_tree(anchor)  # pretend the (mocked) scripts already wrote fresh outputs

    calls = []

    class _Res:
        returncode = 0

    def _fake_run(argv, **kwargs):
        calls.append(argv)
        return _Res()

    monkeypatch.setattr(mod.subprocess, "run", _fake_run)
    rc = mod.main(
        [
            "--anchor-root", str(anchor),
            "--cached-root", str(cached),
            "--report-path", str(tmp_path / "report.json"),
        ]
    )
    assert rc == 0
    assert len(calls) == 4  # one subprocess per re-run job


def test_main_dry_run_prints_commands_without_running(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        mod.subprocess, "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no run on --dry-run")),
    )
    rc = mod.main(["--dry-run", "--anchor-root", str(tmp_path / "anchor")])
    assert rc == 0
    out = capsys.readouterr().out
    assert "captum_composite_attribution.py" in out
    assert "gradient_shap_smoothgrad_attribution.py" in out
    assert "run_attention_attribution.py" in out
    assert "run_loco_zero_out.py" in out
