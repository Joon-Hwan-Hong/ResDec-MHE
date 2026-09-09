"""The write-side and read-side guards on the two gradient-trio attribution producers.

Four defects, all of which produce a WRONG artifact rather than a missing one:

  * **Writing into the deployed tree.** Both producers default ``--out-dir`` to a direct
    child of ``outputs/canonical/interpretability/`` (``captum_ig`` and
    ``captum_robustness``), which holds the deployed v8 npzs and summaries that
    ``run_fidelity_anchor`` (the G1 gate), the two supplementary-table builders, the S3
    interpretability panel and the consensus builder all read. The pilot invokes these
    producers 99 times, and one missing ``--out-dir`` overwrites published artifacts.
  * **Clobbering a previous run.** A retry must write to a NEW suffixed directory.
    Without a guard the producers ``mkdir(exist_ok=True)`` and then
    ``np.savez`` / ``write_text`` unconditionally, so a rerun silently replaces whatever
    the previous attempt left, and a consumer that already read the old file cannot tell.
  * **Correlating one arm, or one region, against another.** ``--ig-npz-path`` defaults
    to the DEPLOYED observed IG npz and is never redirected by the ``_shuffle_<kind>``
    derivation, so on a floor arm the file exists, the ``(C, G)`` shape check passes, and
    the reported ``spearman_rho_over_celltype_x_gene_means`` becomes a
    floor-GS-versus-observed-IG correlation stamped ``ig_loaded: true``. REGION fails the
    same way and is checked the same way: two SEA-AD regions share the npz schema, the
    ``(C, G)`` shape and the fold-ensemble stamps, so only the sibling summary's ``region``
    separates them. Both are the exact analogue of the COHORT guard beside them in
    ``_load_ig_attribution``.
  * **Naming an axis entry the caller did not name.** Both summary builders index a
    cell-type and a gene name list by an index taken from the attribution's own shape. A
    per-lookup fallback to ``ct_{i}`` / ``gene_{i}`` absorbs a short list into a top-K
    entry that reads as a real one, so the length is checked once up front instead.

Nothing here touches the real ``outputs/canonical/interpretability/`` tree. The deployed
layout is MIRRORED under ``tmp_path`` and the producers are run with that mirror as their
working directory, which is also what lets a test exercise the argparse DEFAULTS rather
than a hand-built path that only resembles them.

They are GPU-free: ``attribute_one_fold`` is replaced wholesale by a fixture returning
per-fold arrays, so ``main``'s write path is what runs.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest

from scripts.resdec_mhe.interpretability import (
    captum_composite_attribution as ig_mod,
)
from scripts.resdec_mhe.interpretability import (
    gradient_shap_smoothgrad_attribution as gs_mod,
)
from tests.support.driver_args import args_for
from src.analysis.whole_model.fold_ensemble import PER_FOLD_ATTRIBUTIONS_FILENAME
from src.analysis.whole_model.inputs import (
    CANONICAL_INTERPRETABILITY_DIR,
    INPUT_SHUFFLE_NONE,
    shuffle_arm_dir_name,
)
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from tests.conftest import WORKTREE_ROOT as _WORKTREE_ROOT

_N_CT, _N_GENES = 2, 3
_GENE_NAMES = [f"g{i}" for i in range(_N_GENES)]
_ROSMAP_DONORS = ["dA", "dB"]

_IG_OUTPUTS = ("composite_attributions.npz", "composite_attribution_summary.json")
_GS_OUTPUTS = (
    "gradientshap_attributions.npz",
    "gradientshap_attribution_summary.json",
    "smoothgrad_attributions.npz",
    "smoothgrad_attribution_summary.json",
)


# --------------------------------------------------------------------------- #
# fakes + args
# --------------------------------------------------------------------------- #
def _fold_arrays(fold: int, keys: tuple[str, ...]) -> dict:
    """One fold's dict in the schema ``attribute_one_fold`` returns."""
    n = len(_ROSMAP_DONORS)
    out: dict[str, np.ndarray] = {
        "subject_ids": np.array(_ROSMAP_DONORS, dtype=object),
        "fold": np.full(n, fold, dtype=np.int32),
        "predictions_residual": np.full(n, float(fold), dtype=np.float32),
    }
    for key_index, key in enumerate(keys):
        arr = np.empty((n, _N_CT, _N_GENES), dtype=np.float32)
        for i in range(n):
            arr[i] = float(fold + i + 10 * key_index) + np.arange(
                _N_CT * _N_GENES, dtype=np.float32
            ).reshape(_N_CT, _N_GENES)
        out[key] = arr
    return out


def _install_fakes(monkeypatch, module, cwd) -> None:
    """Replace the attribution itself, and run ``main`` from ``cwd``.

    ``cwd`` is the point: both producers resolve their RELATIVE argparse defaults
    against the working directory, so a deployed-layout mirror there is what makes a
    defaults-only invocation reach the guard.
    """
    keys = ("attributions",) if module is ig_mod else ("gradientshap", "smoothgrad")
    monkeypatch.setattr(
        module, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None, timing=None: _fold_arrays(
            int(fold), keys,
        ),
    )
    monkeypatch.setattr(
        module, "_load_gene_names",
        lambda precomputed_dir, n_genes: (_GENE_NAMES, True),
    )
    if module is gs_mod:
        monkeypatch.setattr(module, "git_sha", lambda root: "deadbeef")
    monkeypatch.chdir(cwd)


def _mirror(tmp_path):
    """A repo-shaped working directory: the deployed tree's PARENT, plus configs.

    ``main`` loads ``configs/default.yaml`` and the phase YAML by relative path, so the
    mirror links the real config tree rather than reproducing it. Nothing under
    ``outputs/`` is linked, so no test can reach the real artifacts.
    """
    root = tmp_path / "repo"
    (root / CANONICAL_INTERPRETABILITY_DIR).mkdir(parents=True)
    (root / "configs").symlink_to(_WORKTREE_ROOT / "configs")
    return root


def _ig_args(out_dir, **overrides) -> argparse.Namespace:
    base = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "pred_root": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "out_dir": str(out_dir),
        "n_steps": 2,
        "internal_batch_size": 1,
        "top_k": 5,
        "metadata_path": None,
        "precomputed_dir": None,
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": INPUT_SHUFFLE_NONE,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    # DERIVED from the IG producer's parser. The one dest the dict omits is
    # ``seaad_encoder_chunk``, which that producer reads on ``--cohort seaad`` only, and
    # every construction of this fixture is rosmap, so the derived value is never read.
    return args_for(ig_mod, **base)


def _gs_args(out_dir, **overrides) -> argparse.Namespace:
    base = {
        "config": "configs/resdec_mhe/canonical.yaml",
        "pred_root": "outputs/canonical/p5_canonical_seed42",
        "splits_path": "outputs/splits.json",
        "out_dir": str(out_dir),
        "n_steps": 2,
        "internal_batch_size": 1,
        "top_k": 5,
        "gs_n_samples": 2,
        "gs_n_baselines": 1,
        "gs_stdevs": 0.1,
        "gs_batched_samples": False,
        "sg_n_samples": 2,
        "sg_stdevs": 0.1,
        "sg_nt_batch_size": 0,
        "ig_npz_path": "",
        "baseline_seed": 42,
        "smoke": False,
        "smoke_max_min": 10.0,
        "metadata_path": None,
        "precomputed_dir": None,
        "attribution_batch_size": 1,
        "cohort": "rosmap",
        "region": None,
        "input_shuffle": INPUT_SHUFFLE_NONE,
        "allow_overwrite": False,
        "allow_canonical_overwrite": False,
    }
    base.update(overrides)
    # DERIVED from the GradientSHAP/SmoothGrad producer's parser, which the dict already
    # covers dest for dest. Kept so the next flag added to that CLI arrives here at its
    # deployed default rather than being absent.
    return args_for(gs_mod, **base)


_PRODUCERS = [
    pytest.param(ig_mod, "captum_ig", _IG_OUTPUTS, id="ig"),
    pytest.param(gs_mod, "captum_robustness", _GS_OUTPUTS, id="gs"),
]


def _args_for(module, out_dir, **overrides) -> argparse.Namespace:
    return (_ig_args if module is ig_mod else _gs_args)(out_dir, **overrides)


# --------------------------------------------------------------------------- #
# 1. the deployed tree is refused, and the DEFAULTS are what reach it
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_the_argparse_default_out_dir_is_the_deployed_tree(
    module, deployed_name, outputs
):
    """The premise. If this ever stops holding, the guards below stop meaning anything."""
    default = module.build_parser().parse_args([]).out_dir
    assert default == f"{CANONICAL_INTERPRETABILITY_DIR}/{deployed_name}"


@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_a_defaults_only_run_refuses_the_deployed_tree(
    monkeypatch, tmp_path, module, deployed_name, outputs
):
    """The defect: one missing --out-dir among 99 invocations lands on the published npz.

    Run through ``build_parser().parse_args([])`` rather than a hand-built namespace, so
    the test binds to the DEFAULT an operator would actually get.
    """
    root = _mirror(tmp_path)
    _install_fakes(monkeypatch, module, root)
    args = module.build_parser().parse_args([])

    with pytest.raises(ValueError, match="--allow-canonical-overwrite") as excinfo:
        module.main(args)

    assert deployed_name in str(excinfo.value)
    deployed = root / CANONICAL_INTERPRETABILITY_DIR / deployed_name
    assert not deployed.exists(), "the guard must refuse BEFORE mkdir"


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_a_shuffle_arm_derived_from_the_deployed_tree_is_refused(
    monkeypatch, tmp_path, module, deployed_name, outputs, kind
):
    """The second hazard the one rule covers: the arm is a SIBLING, so a floor run at
    defaults would drop ``captum_ig_shuffle_gene_axis`` beside the published artifacts.

    The guard is applied to the FINAL write directory, after the derivation, which is
    the only place that can see it.
    """
    root = _mirror(tmp_path)
    _install_fakes(monkeypatch, module, root)
    args = module.build_parser().parse_args(["--input-shuffle", kind])

    with pytest.raises(ValueError, match="--allow-canonical-overwrite") as excinfo:
        module.main(args)

    arm_name = shuffle_arm_dir_name(deployed_name, kind)
    assert arm_name in str(excinfo.value)
    assert not (root / CANONICAL_INTERPRETABILITY_DIR / arm_name).exists()


@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_the_flag_permits_the_deployed_tree(
    monkeypatch, tmp_path, module, deployed_name, outputs
):
    """Regenerating the canonical artifacts stays possible, it just must be intentional.

    This is also what pins that the guard, and not some unrelated failure, is what stops
    the run above: with the flag the identical invocation writes every output file.
    """
    root = _mirror(tmp_path)
    _install_fakes(monkeypatch, module, root)
    args = module.build_parser().parse_args(["--allow-canonical-overwrite"])

    assert module.main(args) == 0

    deployed = root / CANONICAL_INTERPRETABILITY_DIR / deployed_name
    for name in outputs:
        assert (deployed / name).is_file(), name


@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_the_pilots_own_root_under_the_canonical_tree_is_not_refused(
    monkeypatch, tmp_path, module, deployed_name, outputs
):
    """The guard fires on DIRECT children only; the pilot writes three levels deeper,
    so it is unaffected."""
    root = _mirror(tmp_path)
    _install_fakes(monkeypatch, module, root)
    pilot = (
        f"{CANONICAL_INTERPRETABILITY_DIR}/whole_model/gradient_trio/rosmap/"
        f"{deployed_name}"
    )
    args = module.build_parser().parse_args(["--out-dir", pilot])

    assert module.main(args) == 0

    for name in outputs:
        assert (root / pilot / name).is_file(), name


# --------------------------------------------------------------------------- #
# 2. a rerun must not clobber
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_a_second_run_of_the_same_arm_is_refused(
    monkeypatch, tmp_path, module, deployed_name, outputs
):
    """A retry writes to a NEW suffixed directory."""
    _install_fakes(monkeypatch, module, _WORKTREE_ROOT)
    out_dir = tmp_path / deployed_name

    assert module.main(_args_for(module, out_dir)) == 0
    with pytest.raises(FileExistsError, match="--allow-overwrite") as excinfo:
        module.main(_args_for(module, out_dir))

    assert str(out_dir / outputs[0]) in str(excinfo.value)


@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_every_one_of_this_producers_artifacts_blocks_a_rerun(
    monkeypatch, tmp_path, module, deployed_name, outputs
):
    """A half-written previous attempt is exactly the case that must not be resumed in
    place, so any ONE of the artifacts is enough to refuse."""
    _install_fakes(monkeypatch, module, _WORKTREE_ROOT)
    for name in outputs:
        out_dir = tmp_path / f"{deployed_name}_{name}"
        out_dir.mkdir()
        (out_dir / name).write_text("{}")
        with pytest.raises(FileExistsError) as excinfo:
            module.main(_args_for(module, out_dir))
        assert str(out_dir / name) in str(excinfo.value)


@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_the_per_fold_stack_blocks_a_rerun(
    monkeypatch, tmp_path, module, deployed_name, outputs
):
    """The per-fold sidecar is written BEFORE the primary npz, so it is the artifact a
    crash is most likely to leave alone in the directory.

    It also costs the most to reproduce: it is the whole per-(fold, donor) stack, which
    a run holds in memory exactly once and which every other artifact in the directory
    is a reduction of. So it is listed among the names that refuse a rerun rather than
    left to the primary npz's presence to cover.
    """
    _install_fakes(monkeypatch, module, _WORKTREE_ROOT)
    out_dir = tmp_path / deployed_name
    out_dir.mkdir()
    (out_dir / PER_FOLD_ATTRIBUTIONS_FILENAME).write_bytes(b"")

    with pytest.raises(FileExistsError) as excinfo:
        module.main(_args_for(module, out_dir))

    assert str(out_dir / PER_FOLD_ATTRIBUTIONS_FILENAME) in str(excinfo.value)


@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_allow_overwrite_permits_a_rerun_in_place(
    monkeypatch, tmp_path, module, deployed_name, outputs
):
    _install_fakes(monkeypatch, module, _WORKTREE_ROOT)
    out_dir = tmp_path / deployed_name

    assert module.main(_args_for(module, out_dir)) == 0
    assert module.main(_args_for(module, out_dir, allow_overwrite=True)) == 0


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
@pytest.mark.parametrize(("module", "deployed_name", "outputs"), _PRODUCERS)
def test_a_floor_arm_is_not_blocked_by_the_observed_arms_artifacts(
    monkeypatch, tmp_path, module, deployed_name, outputs, kind
):
    """The clobber guard reads the RESOLVED arm directory, so the three arms of one root
    remain runnable in any order. A guard applied to the un-derived --out-dir would make
    the second arm unrunnable."""
    _install_fakes(monkeypatch, module, _WORKTREE_ROOT)
    out_dir = tmp_path / deployed_name

    assert module.main(_args_for(module, out_dir)) == 0
    assert module.main(_args_for(module, out_dir, input_shuffle=kind)) == 0

    arm = tmp_path / shuffle_arm_dir_name(deployed_name, kind)
    for name in outputs:
        assert (arm / name).is_file(), name


# --------------------------------------------------------------------------- #
# 3. the IG comparison npz must come from the SAME arm
# --------------------------------------------------------------------------- #
def _write_ig_artifact(
    out_dir,
    *,
    input_shuffle: str | None,
    stamp: bool = True,
    region: str | None = None,
    fold_ensembled: bool = False,
):
    """An IG npz plus the sibling summary the arm guard reads, as ``main`` writes them.

    ``region`` and ``fold_ensembled`` reproduce what ``stamp_provenance`` /
    ``stamp_fold_ensemble`` put on a SEA-AD artifact, which is what lets a test hand the
    guard a npz from another region.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / "composite_attributions.npz"
    # The SAME roster the faked run attributes, because a same-arm IG artifact carries it and
    # the loader refuses a roster mismatch as an arm mismatch.
    n = len(_ROSMAP_DONORS)
    arrays: dict = {
        "subject_ids": np.array(_ROSMAP_DONORS, dtype=object),
        "attributions": np.zeros((n, _N_CT, _N_GENES), dtype=np.float32),
        "predictions_residual": np.zeros(n, dtype=np.float32),
        "fold": np.zeros(n, dtype=np.int32),
    }
    if fold_ensembled:
        arrays["n_folds_ensembled"] = np.array(5)
        arrays["folds_ensembled"] = np.arange(5)
    np.savez(npz, **arrays)
    summary: dict = {"n_subjects": n, "region": region}
    if stamp:
        summary["input_shuffle"] = input_shuffle
    (out_dir / "composite_attribution_summary.json").write_text(json.dumps(summary))
    return npz


def test_an_ig_npz_from_the_same_arm_is_accepted(tmp_path):
    npz = _write_ig_artifact(tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE)

    arr = gs_mod._load_ig_attribution(
        npz, require_fold_ensembled=False, require_input_shuffle=INPUT_SHUFFLE_NONE,
        require_region=None,
    )

    assert arr is not None
    assert arr.shape == (len(_ROSMAP_DONORS), _N_CT, _N_GENES)


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_floor_arm_refuses_the_observed_ig_npz(tmp_path, kind):
    """The wrong NUMBER, not a missing one: the shapes match across arms, so without
    this the rho is floor-GS against observed-IG and is stamped ``ig_loaded: true``."""
    npz = _write_ig_artifact(tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE)

    with pytest.raises(ValueError, match="input_shuffle") as excinfo:
        gs_mod._load_ig_attribution(
            npz, require_fold_ensembled=False, require_input_shuffle=kind,
            require_region=None,
        )

    assert str(npz) in str(excinfo.value)


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_the_observed_arm_refuses_a_floor_ig_npz(tmp_path, kind):
    """The mirror image, so the guard is not a one-directional accident."""
    npz = _write_ig_artifact(
        tmp_path / shuffle_arm_dir_name("captum_ig", kind), input_shuffle=kind,
    )

    with pytest.raises(ValueError, match="input_shuffle"):
        gs_mod._load_ig_attribution(
            npz, require_fold_ensembled=False,
            require_input_shuffle=INPUT_SHUFFLE_NONE, require_region=None,
        )


def test_an_unstamped_summary_is_refused_rather_than_assumed_observed(tmp_path):
    """A summary carrying no ``input_shuffle`` has no identifiable arm, so the
    arm-identity guard refuses it. The guard must not be softened to admit one."""
    npz = _write_ig_artifact(tmp_path / "captum_ig", input_shuffle=None, stamp=False)

    with pytest.raises(ValueError, match="input_shuffle"):
        gs_mod._load_ig_attribution(
            npz, require_fold_ensembled=False,
            require_input_shuffle=INPUT_SHUFFLE_NONE, require_region=None,
        )


def test_a_missing_sibling_summary_is_fatal(tmp_path):
    """A missing or mis-pathed input is FATAL, never skipped. A npz with no summary
    beside it cannot have its arm identified at all."""
    out_dir = tmp_path / "captum_ig"
    npz = _write_ig_artifact(out_dir, input_shuffle=INPUT_SHUFFLE_NONE)
    (out_dir / "composite_attribution_summary.json").unlink()

    with pytest.raises(FileNotFoundError) as excinfo:
        gs_mod._load_ig_attribution(
            npz, require_fold_ensembled=False,
            require_input_shuffle=INPUT_SHUFFLE_NONE, require_region=None,
        )

    assert "composite_attribution_summary.json" in str(excinfo.value)


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_floor_run_pointed_at_the_observed_ig_raises_from_main(
    monkeypatch, tmp_path, kind
):
    """The end-to-end path: --ig-npz-path is NOT redirected by the arm derivation, so a
    floor run at the default picks up the observed IG unless the guard stops it."""
    _install_fakes(monkeypatch, gs_mod, _WORKTREE_ROOT)
    ig_npz = _write_ig_artifact(
        tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE,
    )

    with pytest.raises(ValueError, match="input_shuffle"):
        gs_mod.main(_args_for(
            gs_mod, tmp_path / "captum_robustness",
            input_shuffle=kind, ig_npz_path=str(ig_npz),
        ))


def test_a_mismatched_ig_arm_is_refused_before_any_fold_is_attributed(
    monkeypatch, tmp_path
):
    """The arm guard is PRE-FLIGHT, so a mismatch costs a startup and not a whole run.

    Everything the guard reads is on disk before the run begins, while the comparison
    axis it protects is only assembled after every fold has been attributed and both
    npzs written. Left at that point the refusal arrives after the full GPU cost, on
    every job of a grid, so the ORDER is the property under test here and the raise
    itself is covered above. The counter is what makes that specific: an empty output
    directory alone would also be consistent with a refusal that merely happened to
    write nothing.
    """
    _install_fakes(monkeypatch, gs_mod, _WORKTREE_ROOT)
    attributed: list[int] = []
    monkeypatch.setattr(
        gs_mod, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None, timing=None: (
            attributed.append(int(fold)) or _fold_arrays(
                int(fold), ("gradientshap", "smoothgrad"),
            )
        ),
    )
    ig_npz = _write_ig_artifact(
        tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE,
    )
    out_dir = tmp_path / "captum_robustness"

    with pytest.raises(ValueError, match="input_shuffle"):
        gs_mod.main(_args_for(
            gs_mod, out_dir, input_shuffle="gene_axis", ig_npz_path=str(ig_npz),
        ))

    assert attributed == []
    arm_dir = tmp_path / shuffle_arm_dir_name("captum_robustness", "gene_axis")
    assert not arm_dir.exists()


def test_an_ig_npz_from_the_same_region_is_accepted(tmp_path):
    npz = _write_ig_artifact(
        tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE,
        region="MTG", fold_ensembled=True,
    )

    arr = gs_mod._load_ig_attribution(
        npz, require_fold_ensembled=True,
        require_input_shuffle=INPUT_SHUFFLE_NONE, require_region="MTG",
    )

    assert arr is not None


def test_an_ig_npz_from_another_region_is_refused(tmp_path):
    """The wrong NUMBER, not a missing one, exactly as for cohort and arm.

    A cross-REGION npz passes every other check: it carries ``n_folds_ensembled``, it
    carries the same ``input_shuffle``, and the ``(C, G)`` shape check matches across
    regions. So the rho is MTG GradientSHAP against DFC IG, stamped ``ig_loaded: true``.
    """
    npz = _write_ig_artifact(
        tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE,
        region="DFC", fold_ensembled=True,
    )

    with pytest.raises(ValueError, match="region") as excinfo:
        gs_mod._load_ig_attribution(
            npz, require_fold_ensembled=True,
            require_input_shuffle=INPUT_SHUFFLE_NONE, require_region="MTG",
        )

    assert str(npz) in str(excinfo.value)


def test_an_ig_summary_with_no_region_is_refused_on_a_seaad_run(tmp_path):
    """A summary carrying no region has no identifiable region, so it cannot be scored
    against a region run. The ROSMAP artifacts are exactly this case, which is why the
    rosmap side requires ``None`` rather than skipping the check."""
    npz = _write_ig_artifact(
        tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE, fold_ensembled=True,
    )

    with pytest.raises(ValueError, match="region"):
        gs_mod._load_ig_attribution(
            npz, require_fold_ensembled=True,
            require_input_shuffle=INPUT_SHUFFLE_NONE, require_region="MTG",
        )


def test_a_rosmap_run_refuses_an_ig_npz_stamped_with_a_region(tmp_path):
    """The mirror image, so the guard is not one-directional."""
    npz = _write_ig_artifact(
        tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE, region="MTG",
    )

    with pytest.raises(ValueError, match="region"):
        gs_mod._load_ig_attribution(
            npz, require_fold_ensembled=False,
            require_input_shuffle=INPUT_SHUFFLE_NONE, require_region=None,
        )


def test_a_cross_region_ig_is_refused_before_any_fold_is_attributed(
    monkeypatch, tmp_path
):
    """End-to-end, and PRE-FLIGHT: the region guard runs with the cohort and arm ones."""
    _install_fakes(monkeypatch, gs_mod, _WORKTREE_ROOT)
    attributed: list[int] = []
    monkeypatch.setattr(
        gs_mod, "attribute_one_fold",
        lambda args, fold, device, seaad_cache=None, timing=None: (
            attributed.append(int(fold)) or _fold_arrays(
                int(fold), ("gradientshap", "smoothgrad"),
            )
        ),
    )
    ig_npz = _write_ig_artifact(
        tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE,
        region="DFC", fold_ensembled=True,
    )

    with pytest.raises(ValueError, match="region"):
        gs_mod.main(_args_for(
            gs_mod, tmp_path / "captum_robustness", cohort="seaad", region="MTG",
            ig_npz_path=str(ig_npz),
        ))

    assert attributed == []


def test_every_artifact_stamps_the_sampling_arm(monkeypatch, tmp_path):
    """Both summaries and the comparison record WHICH sampling path produced them.

    Every knob here has two runnable arms that produce different numbers, and the npz
    schema is identical across all of them, so an artifact without these keys cannot be
    placed on a path. A grid writes one output tree per job, and nothing else in the
    tree carries the sampling path.
    """
    _install_fakes(monkeypatch, gs_mod, _WORKTREE_ROOT)
    out_dir = tmp_path / "captum_robustness"

    assert gs_mod.main(_args_for(
        gs_mod, out_dir, sg_nt_batch_size=1, internal_batch_size=1,
        gs_batched_samples=True,
    )) == 0

    expected = {
        "gs_batched_samples": True,
        "sg_nt_batch_size": 1,
        "internal_batch_size": 1,
    }
    for name in ("gradientshap_attribution_summary.json",
                 "smoothgrad_attribution_summary.json",
                 "attribution_methods_comparison.json"):
        stamped = json.loads((out_dir / name).read_text())
        assert {k: stamped[k] for k in expected} == expected, name


def test_the_sampling_arm_stamps_follow_the_run(monkeypatch, tmp_path):
    """The stamps are read off the run, not hardcoded to the defaults.

    Without this the test above would pass for a producer that stamped three constants,
    which is exactly the failure mode that would make a grid's artifacts unplaceable
    while looking fully provenanced.
    """
    _install_fakes(monkeypatch, gs_mod, _WORKTREE_ROOT)
    out_dir = tmp_path / "captum_robustness"

    assert gs_mod.main(_args_for(
        gs_mod, out_dir, sg_nt_batch_size=0, internal_batch_size=4,
    )) == 0

    stamped = json.loads(
        (out_dir / "smoothgrad_attribution_summary.json").read_text()
    )
    assert stamped["gs_batched_samples"] is False
    assert stamped["sg_nt_batch_size"] == 0
    assert stamped["internal_batch_size"] == 4


def test_the_comparison_json_stamps_the_arm(monkeypatch, tmp_path):
    """``attribution_methods_comparison.json`` stamps the structural-floor arm, which
    the cohort, region and fold_ensembled stamps beside it cannot identify."""
    _install_fakes(monkeypatch, gs_mod, _WORKTREE_ROOT)
    ig_npz = _write_ig_artifact(
        tmp_path / shuffle_arm_dir_name("captum_ig", "gene_axis"),
        input_shuffle="gene_axis",
    )
    out_dir = tmp_path / "captum_robustness"

    assert gs_mod.main(_args_for(
        gs_mod, out_dir, input_shuffle="gene_axis", ig_npz_path=str(ig_npz),
    )) == 0

    arm_dir = tmp_path / shuffle_arm_dir_name("captum_robustness", "gene_axis")
    comparison = json.loads(
        (arm_dir / "attribution_methods_comparison.json").read_text()
    )
    assert comparison["input_shuffle"] == "gene_axis"
    assert comparison["ig_loaded"] is True
    assert "integrated_gradients" in comparison["spearman_rho_over_celltype_x_gene_means"]


def test_the_observed_comparison_json_stamps_none(monkeypatch, tmp_path):
    _install_fakes(monkeypatch, gs_mod, _WORKTREE_ROOT)
    ig_npz = _write_ig_artifact(
        tmp_path / "captum_ig", input_shuffle=INPUT_SHUFFLE_NONE,
    )
    out_dir = tmp_path / "captum_robustness"

    assert gs_mod.main(_args_for(gs_mod, out_dir, ig_npz_path=str(ig_npz))) == 0

    comparison = json.loads(
        (out_dir / "attribution_methods_comparison.json").read_text()
    )
    assert comparison["input_shuffle"] == INPUT_SHUFFLE_NONE
    assert comparison["ig_loaded"] is True


# --------------------------------------------------------------------------- #
# 4. the summary name lists must cover the attribution axes
# --------------------------------------------------------------------------- #
def test_summarize_refuses_name_lists_shorter_than_the_axes():
    """A short name list produced a placeholder name inside an otherwise complete and
    plausible top-K list, which is a wrong summary rather than a missing one."""
    attr = np.zeros((1, _N_CT, _N_GENES), dtype=np.float32)

    with pytest.raises(ValueError, match="one name per axis entry"):
        ig_mod.summarize(
            None, ["only_one_ct"], _GENE_NAMES, top_k=2, attr=attr,
        )
    with pytest.raises(ValueError, match="one name per axis entry"):
        ig_mod.summarize(
            None, [f"ct{i}" for i in range(_N_CT)], _GENE_NAMES[:1], top_k=2, attr=attr,
        )


def test_build_comparison_refuses_name_lists_shorter_than_the_axes():
    arrays = {"gradientshap": np.zeros((1, _N_CT, _N_GENES), dtype=np.float32)}

    with pytest.raises(ValueError, match="one name per axis entry"):
        gs_mod._build_comparison(arrays, ["only_one_ct"], _GENE_NAMES, top_k=2)
    with pytest.raises(ValueError, match="one name per axis entry"):
        gs_mod._build_comparison(
            arrays, [f"ct{i}" for i in range(_N_CT)], _GENE_NAMES[:1], top_k=2,
        )
