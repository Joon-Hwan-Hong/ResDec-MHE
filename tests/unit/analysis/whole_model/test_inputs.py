"""Tests for the shared whole-model artifact schema, and for the roster ORDERS it feeds.

The set of SEA-AD regions is single-sourced in ``src/analysis/whole_model/inputs.py``.
The ORDER is deliberately NOT single-sourced: two drivers have already written committed
json in two different orders, and each file's region blocks are laid out in its own
driver's order. Until now that constraint lived only in a comment, so a reorder would
ship green and silently permute a committed matrix's rows and columns. These tests pin
each literal against the artifact it governs, read back from disk.

``stamp_provenance`` is covered here too, beside the symbol: it writes the cohort-
symmetric run stamps that say which ARM an artifact came from, which is artifact schema
rather than fold ensembling.

So are the three symbols the two attribution PRODUCERS and the CPU-only consumer all
need but may not take from one another (neither side may import the other, so this
module is the only legal shared home): the arm-directory naming convention, the
seed-rule stamp text, and the predicate that refuses a write into
the deployed ``outputs/canonical/interpretability/`` attribution tree.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from scripts.resdec_mhe.resilience_ops import run_base_transport
from scripts.resdec_mhe.whole_model import (
    run_donor_attention_transport,
    run_gradient_trio_transport,
    run_transport_concordance,
)
from src.analysis.whole_model.fold_ensemble import ABSFIRST_ESTIMAND, PRIMARY_ESTIMAND
from src.analysis.whole_model.inputs import (
    CANONICAL_INTERPRETABILITY_DIR,
    DEPLOYED_ATTRIBUTION_DIRS,
    INPUT_SHUFFLE_NONE,
    SEAAD_REGIONS,
    SHUFFLE_SEED_RULE,
    CorruptInputError,
    is_canonical_interpretability_child,
    refuse_canonical_interpretability_write,
    refuse_existing_outputs,
    shuffle_arm_dir_name,
    stamp_provenance,
)

_WORKTREE_ROOT = Path(__file__).resolve().parents[4]
_TRANSPORT_CONCORDANCE_JSON = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/transport_concordance"
    / "transport_concordance.json"
)
_DONOR_ATTENTION_JSON = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/whole_model/donor_attention_transport"
    / "donor_attention_transport.json"
)


def test_the_roster_is_the_ten_seaad_regions():
    assert len(SEAAD_REGIONS) == 10
    assert len(set(SEAAD_REGIONS)) == 10


@pytest.mark.parametrize(
    "module",
    [run_transport_concordance, run_donor_attention_transport, run_gradient_trio_transport],
)
def test_every_driver_scores_the_same_region_SET(module):
    """Membership is single-sourced even where the order deliberately is not."""
    assert set(module.REGIONS) == set(SEAAD_REGIONS)


def test_base_transport_uses_the_shared_roster():
    assert run_base_transport.SEAAD_REGIONS is SEAAD_REGIONS


# --------------------------------------------------------------------------- #
# the two committed orders
# --------------------------------------------------------------------------- #
def _first_region_matrix_regions(payload: dict) -> list[str]:
    for bracket_block in payload["results"].values():
        for gran_block in bracket_block.values():
            for block in gran_block.values():
                return block["region_matrix"]["regions"]
    raise AssertionError("no region_matrix in the committed transport_concordance.json")


@pytest.mark.skipif(
    not _TRANSPORT_CONCORDANCE_JSON.is_file(),
    reason="committed transport_concordance.json not present in this checkout",
)
def test_shared_roster_order_matches_the_committed_region_matrix():
    committed = _first_region_matrix_regions(
        json.loads(_TRANSPORT_CONCORDANCE_JSON.read_text())
    )
    assert list(SEAAD_REGIONS) == committed, (
        "SEAAD_REGIONS is the row/column order of the committed region_matrix in "
        f"{_TRANSPORT_CONCORDANCE_JSON}. Reordering it silently permutes that matrix's "
        "rows and columns against their labels in every already-published artifact. "
        "Add regions at the end or re-emit the artifact; do not resort this tuple."
    )


@pytest.mark.skipif(
    not _DONOR_ATTENTION_JSON.is_file(),
    reason="committed donor_attention_transport.json not present in this checkout",
)
def test_donor_attention_order_is_alphabetical_as_its_committed_json_is():
    committed = json.loads(_DONOR_ATTENTION_JSON.read_text())["regions"]
    assert run_donor_attention_transport.REGIONS == tuple(sorted(SEAAD_REGIONS))
    assert list(run_donor_attention_transport.REGIONS) == committed, (
        "run_donor_attention_transport.REGIONS is the block order of the committed "
        f"{_DONOR_ATTENTION_JSON}, which is ALPHABETICAL and deliberately differs from "
        "SEAAD_REGIONS. It is derived by sorting so the SET stays single-sourced while "
        "the ORDER stays pinned to that artifact."
    )


def test_corrupt_input_error_is_a_runtime_error():
    """Callers catch it as a read failure, not as a programming error."""
    assert issubclass(CorruptInputError, RuntimeError)
    assert not issubclass(CorruptInputError, ValueError)


# --------------------------------------------------------------------------- #
# the cohort-symmetric run stamps
# --------------------------------------------------------------------------- #
def test_stamp_provenance_seaad_keeps_region():
    summary: dict = {}
    stamp_provenance(summary, cohort="seaad", region="MTG", smoke=False,
                     estimand=PRIMARY_ESTIMAND, input_shuffle=INPUT_SHUFFLE_NONE)
    assert summary == {
        "cohort": "seaad",
        "region": "MTG",
        "input_shuffle": "none",
        "shuffle_seed_rule": None,
        "smoke": False,
        "estimand": "signed_mean_then_abs",
    }


def test_stamp_provenance_nulls_region_off_seaad():
    """--region is accepted but documented as ignored on rosmap, so a stray flag
    must not stamp a region onto an artifact that has none."""
    summary: dict = {}
    stamp_provenance(summary, cohort="rosmap", region="MTG", smoke=True,
                     estimand=ABSFIRST_ESTIMAND, input_shuffle=INPUT_SHUFFLE_NONE)
    assert summary["region"] is None
    assert summary["cohort"] == "rosmap"
    assert summary["smoke"] is True
    assert summary["estimand"] == "abs_first"


def test_stamp_provenance_writes_shuffle_keys_on_an_observed_arm():
    """The floor keys are stamped on EVERY run, so a producer's floor arm changes a
    value rather than introducing a key a consumer's guard must tolerate."""
    summary: dict = {}
    stamp_provenance(summary, cohort="seaad", region="DFC", smoke=False,
                     estimand=PRIMARY_ESTIMAND, input_shuffle=INPUT_SHUFFLE_NONE)
    assert summary["input_shuffle"] == INPUT_SHUFFLE_NONE == "none"
    assert summary["shuffle_seed_rule"] is None


def test_stamp_provenance_refuses_to_default_the_arm_identity():
    """An omitted arm must be a TypeError, never a summary that reads ``"none"``.

    A default here would make a producer that forgot the kwarg stamp its FLOOR summary
    as the observed arm, and every content-based arm guard downstream would agree with
    it. The seed rule keeps its default because it is derived from the arm rather than
    chosen.
    """
    with pytest.raises(TypeError, match="input_shuffle"):
        stamp_provenance({}, cohort="seaad", region="DFC", smoke=False,
                         estimand=PRIMARY_ESTIMAND)


def test_stamp_provenance_records_a_floor_arm():
    """A floor summary must be identifiable from CONTENT, not only from its path."""
    summary: dict = {}
    stamp_provenance(
        summary, cohort="rosmap", region=None, smoke=False,
        estimand=PRIMARY_ESTIMAND, input_shuffle="gene_axis",
        shuffle_seed_rule="np.random.default_rng(fold_index) per shuffle (P-floor)",
    )
    assert summary["input_shuffle"] == "gene_axis"
    assert summary["shuffle_seed_rule"] == (
        "np.random.default_rng(fold_index) per shuffle (P-floor)"
    )


# --------------------------------------------------------------------------- #
# the arm-directory naming convention
# --------------------------------------------------------------------------- #
def test_shuffle_arm_dir_name_suffixes_the_kind():
    """A SIBLING directory name, never a nested path, never a filename suffix.
    Stated as a literal here rather than reusing the f-string under
    test, which would agree with whatever the implementation happened to produce."""
    assert shuffle_arm_dir_name("captum_ig", "gene_axis") == "captum_ig_shuffle_gene_axis"
    assert shuffle_arm_dir_name("captum_robustness", "marginal_matched") == (
        "captum_robustness_shuffle_marginal_matched"
    )
    assert "/" not in shuffle_arm_dir_name("captum_ig", "gene_axis")


# --------------------------------------------------------------------------- #
# the seed-rule stamp text
# --------------------------------------------------------------------------- #
def test_shuffle_seed_rule_is_the_contract_literal():
    """Three production writers stamp this string, so it is pinned against a literal
    here rather than against the constant under test."""
    assert SHUFFLE_SEED_RULE == "np.random.default_rng(fold_index) per shuffle (P-floor)"


# --------------------------------------------------------------------------- #
# the deployed-tree predicate
# --------------------------------------------------------------------------- #
def test_the_two_deployed_attribution_dirs_are_named_under_the_canonical_parent():
    assert CANONICAL_INTERPRETABILITY_DIR == "outputs/canonical/interpretability"
    assert DEPLOYED_ATTRIBUTION_DIRS == (
        "outputs/canonical/interpretability/captum_ig",
        "outputs/canonical/interpretability/captum_robustness",
    )


@pytest.mark.parametrize("name", ["captum_ig", "captum_robustness"])
def test_the_deployed_dirs_are_direct_children(tmp_path, name):
    """The two dirs holding the deployed v8 npzs and summaries."""
    root = tmp_path / "outputs/canonical/interpretability"
    assert is_canonical_interpretability_child(root / name)


@pytest.mark.parametrize("kind", ["gene_axis", "marginal_matched"])
def test_a_stray_shuffle_arm_beside_them_is_a_direct_child_too(tmp_path, kind):
    """One rule covers both hazards: an arm derived from a deployed --out-dir lands
    beside the artifacts it must not go near."""
    root = tmp_path / "outputs/canonical/interpretability"
    assert is_canonical_interpretability_child(
        root / shuffle_arm_dir_name("captum_ig", kind)
    )


def test_the_pilots_own_root_is_not_a_direct_child(tmp_path):
    """The pilot writes three levels deeper, so it is unaffected by the guard."""
    pilot = (
        tmp_path
        / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap/captum_ig"
    )
    assert not is_canonical_interpretability_child(pilot)


def test_the_fidelity_anchor_root_is_not_a_direct_child(tmp_path):
    """``run_fidelity_anchor`` re-runs both producers into
    ``outputs/canonical/interpretability/_fidelity_anchor/<subdir>``. That is a
    GRANDchild, so the G1 gate keeps working without the flag."""
    anchor = tmp_path / "outputs/canonical/interpretability/_fidelity_anchor/captum_ig"
    assert not is_canonical_interpretability_child(anchor)


def test_an_unrelated_tree_is_not_a_direct_child(tmp_path):
    """The cogn-residual variant pipelines write
    ``outputs/canonical/cogn_residual/<variant>/interpretability/captum_ig``."""
    variant = (
        tmp_path
        / "outputs/canonical/cogn_residual/multi_axis/interpretability/captum_ig"
    )
    assert not is_canonical_interpretability_child(variant)


def test_a_relative_out_dir_resolves_against_the_cwd(tmp_path, monkeypatch):
    """The producers are run from the repo root and their defaults are RELATIVE, so a
    predicate that only understood absolute paths would never fire in production."""
    (tmp_path / "outputs/canonical/interpretability").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert is_canonical_interpretability_child(Path("outputs/canonical/interpretability/captum_ig"))
    assert not is_canonical_interpretability_child(Path("outputs/somewhere/else"))


def test_a_short_path_is_not_a_direct_child():
    """``parts[-3:]`` on a path with fewer than three components must not index-error."""
    assert not is_canonical_interpretability_child(Path("/"))
    assert not is_canonical_interpretability_child(Path("captum_ig"))


def test_refuse_canonical_write_names_the_path_and_the_flag(tmp_path):
    target = tmp_path / "outputs/canonical/interpretability/captum_ig"
    with pytest.raises(ValueError, match="--allow-canonical-overwrite") as excinfo:
        refuse_canonical_interpretability_write(
            target, allow_canonical_overwrite=False,
        )
    assert str(target) in str(excinfo.value)


def test_refuse_canonical_write_lets_the_flag_through(tmp_path):
    """Regenerating the deployed artifacts is legitimate, it just must be intentional."""
    target = tmp_path / "outputs/canonical/interpretability/captum_ig"
    refuse_canonical_interpretability_write(target, allow_canonical_overwrite=True)


def test_refuse_canonical_write_passes_an_unrelated_dir(tmp_path):
    refuse_canonical_interpretability_write(
        tmp_path / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap/captum_ig",
        allow_canonical_overwrite=False,
    )


# --------------------------------------------------------------------------- #
# the clobber guard
# --------------------------------------------------------------------------- #
_OUTPUTS = ("composite_attributions.npz", "composite_attribution_summary.json")


def test_refuse_existing_outputs_passes_an_empty_directory(tmp_path):
    refuse_existing_outputs(tmp_path, _OUTPUTS, allow_overwrite=False)


def test_refuse_existing_outputs_passes_a_directory_that_does_not_exist(tmp_path):
    refuse_existing_outputs(tmp_path / "fresh", _OUTPUTS, allow_overwrite=False)


@pytest.mark.parametrize("existing", _OUTPUTS)
def test_refuse_existing_outputs_names_the_offending_path(tmp_path, existing):
    """A retry writes to a NEW suffixed directory, and every raise names the PATH
    because up to 99 candidate files share one message."""
    (tmp_path / existing).write_text("{}")
    with pytest.raises(FileExistsError, match="--allow-overwrite") as excinfo:
        refuse_existing_outputs(tmp_path, _OUTPUTS, allow_overwrite=False)
    assert str(tmp_path / existing) in str(excinfo.value)


def test_refuse_existing_outputs_lets_the_flag_through(tmp_path):
    for name in _OUTPUTS:
        (tmp_path / name).write_text("{}")
    refuse_existing_outputs(tmp_path, _OUTPUTS, allow_overwrite=True)


def test_refuse_existing_outputs_ignores_an_unlisted_neighbour(tmp_path):
    """Only this producer's own artifacts block it; a sibling method's do not."""
    (tmp_path / "top_pairs_table.csv").write_text("a,b\n")
    refuse_existing_outputs(tmp_path, _OUTPUTS, allow_overwrite=False)


# --------------------------------------------------------------------------- #
# the dependency rule
# --------------------------------------------------------------------------- #
_BANNED_IMPORT_ROOTS = {
    "numpy",
    "torch",
    "captum",
    # A dynamic ``importlib.import_module("torch")`` is invisible to an
    # Import/ImportFrom walk, so the machinery that would enable it is banned too.
    "importlib",
}


def test_inputs_stays_free_of_numpy_torch_and_captum():
    """The CPU-only consumer imports this module to get the schema without paying for
    a producer's dependencies, and an added import breaks it non-obviously.

    Parsed rather than substring-scanned: a scan for ``"import numpy"`` passes
    ``from numpy import ndarray``, which is the same dependency.
    """
    source_path = (
        Path(__file__).resolve().parents[4]
        / "src/analysis/whole_model/inputs.py"
    )
    roots: set[str] = set()
    for node in ast.walk(ast.parse(source_path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".")[0])

    assert not (roots & _BANNED_IMPORT_ROOTS), (
        f"{source_path} imports {sorted(roots & _BANNED_IMPORT_ROOTS)}"
    )
    # The walk must actually have found the imports it is filtering.
    assert "pathlib" in roots
