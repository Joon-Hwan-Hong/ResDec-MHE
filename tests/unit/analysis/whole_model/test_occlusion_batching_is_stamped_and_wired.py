"""The occlusion driver must PASS its chunk size, not merely record it.

A provenance stamp that reports a setting the run did not use is worse than no stamp: a
reader comparing two artifacts would trust a distinction that does not exist, and the
0.033 per cent magnitude difference the stamp exists to make visible is invisible in a
printed table by construction.

The failure mode is specific and easy to reach. `run_occlusion.py` grew a
`--predict-chunk-size` flag and a `base_predict_batching` provenance block in the same
edit. Wiring the flag into the provenance and forgetting one of the three
`base_ct_deltas` call sites would produce an artifact stamped "chunk 8" whose base arm ran
at chunk 1, and nothing at runtime would notice, because both settings return a valid
`[N, 31]` array.

These are AST checks on the driver source, which is the right instrument here: the defect
is a missing ARGUMENT at a call site, and per this project's own rule an AST test sees
presence and order but never liveness, so a separate end-to-end run
(`.scratchpad/tabpfn_batch/verify_production_seam.py`) exercises the values themselves.
"""

from __future__ import annotations

import ast

import pytest

from tests.conftest import WORKTREE_ROOT

_DRIVER = WORKTREE_ROOT / "scripts/resdec_mhe/whole_model/run_occlusion.py"


@pytest.fixture(scope="module")
def tree() -> ast.Module:
    return ast.parse(_DRIVER.read_text())


def _calls(tree: ast.Module, name: str) -> list[ast.Call]:
    return [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == name
    ]


def test_every_base_ct_deltas_call_site_receives_the_chunk_size(tree) -> None:
    """FAILS ON: adding the flag and the stamp but missing a call site.

    Not `any`, not a count: EVERY site, because the base arm's folds are concatenated
    and one site left at the default would silently mix two batchings inside one artifact
    that carries a single stamp.
    """
    calls = _calls(tree, "base_ct_deltas")
    assert calls, "no base_ct_deltas call sites found; this guard would pass vacuously"
    missing = [
        c.lineno for c in calls
        if "predict_chunk_size" not in {k.arg for k in c.keywords}
    ]
    assert not missing, (
        f"base_ct_deltas called without predict_chunk_size at line(s) {missing}. The "
        "artifact stamps a single chunk size for the whole base arm, so a site left at "
        "the default makes that stamp false for part of the run."
    )


def test_the_chunk_size_comes_from_the_cli_flag_and_not_a_literal(tree) -> None:
    """FAILS ON: passing a hardcoded value that the flag cannot change.

    A literal would satisfy the test above while making `--predict-chunk-size` inert,
    which is the decorative-seam failure one level up from the seam itself.
    """
    for call in _calls(tree, "base_ct_deltas"):
        kw = {k.arg: k.value for k in call.keywords}
        node = kw["predict_chunk_size"]
        assert isinstance(node, ast.Attribute) and node.attr == "predict_chunk_size", (
            f"line {call.lineno}: predict_chunk_size must be args.predict_chunk_size, "
            f"got {ast.dump(node)[:80]}"
        )


def test_the_driver_declares_the_flag_with_the_deployed_default(tree) -> None:
    """FAILS ON: shipping a default other than 1, which would move recorded numbers."""
    decls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "add_argument"
        and n.args
        and isinstance(n.args[0], ast.Constant)
        and n.args[0].value == "--predict-chunk-size"
    ]
    assert len(decls) == 1, "expected exactly one --predict-chunk-size declaration"
    default = {k.arg: k.value for k in decls[0].keywords}.get("default")
    assert isinstance(default, ast.Constant) and default.value == 1, (
        "the flag's default must be 1, the deployed behaviour. Any other default "
        "silently changes every recorded magnitude on the next run."
    )


def test_the_artifact_stamps_the_batching_block(tree) -> None:
    """FAILS ON: passing the chunk size but never recording it.

    The inverse of the first test, and the reason the stamp exists at all: an artifact
    produced at a non-default chunk size must be distinguishable from a deployed one.
    """
    stamped = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", "") == "occlusion_batching_provenance"
    ]
    assert stamped, (
        "run_occlusion.py never calls occlusion_batching_provenance, so its artifacts "
        "do not record how the base arm batched its predicts"
    )
    for call in stamped:
        assert call.args, "occlusion_batching_provenance called with no argument"
        node = call.args[0]
        assert isinstance(node, ast.Attribute) and node.attr == "predict_chunk_size", (
            "the stamp must record the SAME value the run used, read from "
            f"args.predict_chunk_size; got {ast.dump(node)[:80]}"
        )


def test_the_stamp_names_its_path_explicitly(tree) -> None:
    """FAILS ON: relying on the default path for a value that differs by 5 orders of magnitude.

    This driver drives `base_ct_deltas`. The per-gene producer's drift at the same chunk
    size is about 2858 per cent against this path's 0.005, so which table the artifact
    records is not a detail. The default happens to be correct here, and a default that
    happens to be correct is the kind that breaks silently when it changes.
    """
    stamped = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", "") == "occlusion_batching_provenance"
    ]
    assert stamped, "no stamp call found"
    for call in stamped:
        kw = {k.arg: k.value for k in call.keywords}
        assert "path" in kw, (
            "occlusion_batching_provenance called without an explicit path; the default "
            "is per_cell_type and this driver relies on it silently"
        )
        assert isinstance(kw["path"], ast.Constant) and kw["path"].value == "per_cell_type", (
            f"expected path='per_cell_type', got {ast.dump(kw['path'])[:60]}"
        )


_PER_GENE_DRIVER = WORKTREE_ROOT / "scripts/resdec_mhe/whole_model/run_per_gene_faithfulness.py"


@pytest.fixture(scope="module")
def per_gene_tree() -> ast.Module:
    return ast.parse(_PER_GENE_DRIVER.read_text())


class TestThePerGeneDriverIsWiredAndStampsItsOwnPath:
    """The per-gene driver has the same seam and a DIFFERENT drift profile.

    Its magnitudes do not survive chunking at any size (1135 to 2858 per cent against
    mean|delta|) while its ranking does. Stamping it with the per-cell-type table would
    report 0.005 per cent, five orders of magnitude too small, on the path that carries
    the compute and is therefore the most likely to be chunked.
    """

    def test_every_base_per_gene_deltas_call_site_receives_the_chunk_size(
        self, per_gene_tree
    ) -> None:
        calls = _calls(per_gene_tree, "base_per_gene_deltas")
        assert len(calls) == 5, f"expected 5 call sites, found {len(calls)}"
        missing = [
            c.lineno for c in calls
            if "predict_chunk_size" not in {k.arg for k in c.keywords}
        ]
        assert not missing, (
            f"base_per_gene_deltas called without predict_chunk_size at line(s) {missing}. "
            "The artifact stamps ONE chunk size for the whole base arm, so a site left at "
            "the default makes that stamp false for part of the run."
        )

    def test_the_chunk_size_comes_from_the_flag(self, per_gene_tree) -> None:
        for call in _calls(per_gene_tree, "base_per_gene_deltas"):
            node = {k.arg: k.value for k in call.keywords}["predict_chunk_size"]
            assert isinstance(node, ast.Attribute) and node.attr == "predict_chunk_size", (
                f"line {call.lineno}: must be args.predict_chunk_size"
            )

    def test_the_flag_is_declared_at_the_deployed_default(self, per_gene_tree) -> None:
        decls = [
            n for n in ast.walk(per_gene_tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "add_argument"
            and n.args
            and isinstance(n.args[0], ast.Constant)
            and n.args[0].value == "--predict-chunk-size"
        ]
        assert len(decls) == 1, "expected exactly one --predict-chunk-size declaration"
        default = {k.arg: k.value for k in decls[0].keywords}.get("default")
        assert isinstance(default, ast.Constant) and default.value == 1

    def test_it_stamps_the_PER_GENE_path_explicitly(self, per_gene_tree) -> None:
        """FAILS ON: stamping this driver with the per-cell-type table.

        This is the whole reason `path` exists. A default here would be per_cell_type and
        would understate this run's drift by five orders of magnitude.
        """
        stamped = [
            n for n in ast.walk(per_gene_tree)
            if isinstance(n, ast.Call)
            and getattr(n.func, "id", "") == "occlusion_batching_provenance"
        ]
        assert stamped, "the per-gene driver never stamps how it batched"
        for call in stamped:
            kw = {k.arg: k.value for k in call.keywords}
            assert "path" in kw, "stamped without an explicit path"
            assert isinstance(kw["path"], ast.Constant) and kw["path"].value == "per_gene", (
                f"expected path='per_gene', got {ast.dump(kw['path'])[:60]}"
            )
            assert call.args and isinstance(call.args[0], ast.Attribute) \
                and call.args[0].attr == "predict_chunk_size", (
                "the stamp must record the value the run used"
            )
