"""The CCC attribution producer's structural-floor arm and its ablation switch.

Two seams are pinned here, and each exists because the alternative fails SILENTLY.

A shuffle arm must land in a SIBLING directory resolved BEFORE the write guards. If the
guards ran on the un-derived ``--out-dir`` the overwrite check would clear the wrong
directory, and if the arm nested under the observed dir a consumer walking the observed
root would read floor artifacts as observed ones.

The ablation switch must be EXPLICIT. ``_run_composite_inference`` composes the TabPFN
base term only ``if effective_map``, so a cohort whose subject ids miss that map would,
under a lenient reading, fall through to an encoder-only R2. That would report a
composite delta on one cohort and an encoder-only delta on the other under a single
column name, which is a silent estimand substitution rather than a missing feature.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pytest

from scripts.resdec_mhe.interpretability import ccc_composite_attribution as ccc
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS


def _parsed(argv: list[str]) -> argparse.Namespace:
    return ccc.build_parser().parse_args(argv)


def test_the_producer_exposes_every_pinned_shuffle_kind_and_defaults_to_observed():
    """The choices come from ``SHUFFLE_KINDS`` rather than a private list, so a kind
    added to the shared floor module cannot be silently unavailable here."""
    args = _parsed([])
    assert args.input_shuffle == ccc.INPUT_SHUFFLE_NONE
    assert args.skip_ablation is False
    action = next(
        a for a in ccc.build_parser()._actions if a.dest == "input_shuffle"
    )
    assert set(action.choices) == {ccc.INPUT_SHUFFLE_NONE, *SHUFFLE_KINDS}


@pytest.mark.parametrize("kind", SHUFFLE_KINDS)
def test_a_shuffle_arm_is_a_sibling_directory_never_nested(kind: str):
    """A nested arm would sit INSIDE the observed root, so a consumer enumerating that
    root would read floor artifacts as observed ones."""
    observed = Path("outputs/canonical/interpretability/whole_model/ccc/rosmap")
    arm = ccc.shuffle_arm_out_dir(observed, kind)
    assert arm.parent == observed.parent, "the arm is not a sibling of the observed dir"
    assert arm.name == f"{observed.name}_shuffle_{kind}"
    assert observed not in arm.parents, "the arm nests under the observed dir"


def test_the_observed_arm_resolves_to_the_out_dir_unchanged():
    """The observed arm must not be renamed, or every deployed consumer path moves."""
    observed = Path("outputs/canonical/interpretability/whole_model/ccc/rosmap")
    assert ccc.shuffle_arm_out_dir(observed, ccc.INPUT_SHUFFLE_NONE) == observed


def test_the_arm_is_stamped_so_a_reader_need_not_know_the_invocation():
    """A floor artifact is structurally identical to an observed one. Without the stamp
    the two are indistinguishable on disk, and a mis-filed arm would be read as a
    result."""
    for kind in SHUFFLE_KINDS:
        stamps = ccc.shuffle_stamps(kind)
        assert stamps["input_shuffle"] == kind
        assert stamps["shuffle_seed_rule"], (
            "the seed rule must be recorded; a floor whose seeding is unknown cannot "
            "be reproduced or compared against another arm"
        )
    assert ccc.shuffle_stamps(ccc.INPUT_SHUFFLE_NONE)["input_shuffle"] == (
        ccc.INPUT_SHUFFLE_NONE
    )


def test_the_ablation_is_never_skipped_by_default():
    """The switch exists so that a cohort lacking a matching TabPFN outer cache FAILS
    rather than quietly reporting an encoder-only delta beside composite deltas from
    the other cohort. Defaulting it on would restore exactly that hazard."""
    assert _parsed([]).skip_ablation is False
    assert _parsed(["--skip-ablation"]).skip_ablation is True


def test_the_shuffle_seam_is_shared_with_the_sibling_producers():
    """These helpers are IMPORTED, not redefined. A private copy here is how the
    gradient-trio, attention-family and CCC arms would come to disagree about where a
    floor lands or how it is seeded, which no test would otherwise catch."""
    source = Path(ccc.__file__).read_text()
    assert "from scripts.resdec_mhe.interpretability.captum_composite_attribution" in (
        source
    )
    for helper in (
        "apply_input_shuffle", "rosmap_val_loader",
        "shuffle_arm_out_dir", "shuffle_stamps",
    ):
        assert f"def {helper}" not in source, (
            f"{helper} is redefined in the CCC producer; it must come from the shared "
            "module so every producer's floor arms land and seed identically"
        )


def _main_body() -> ast.FunctionDef:
    tree = ast.parse(Path(ccc.__file__).read_text())
    return next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "main"
    )


def test_main_derives_the_arm_directory_BEFORE_the_write_guards():
    """The two checks above pin the HELPERS in isolation, which is not the property
    that matters: both stayed green when ``main`` was mutated to keep the un-derived
    ``--out-dir``. A helper is only load-bearing where it is CALLED, so the order is
    asserted in ``main`` itself.

    WHAT THIS CANNOT DO: it reads structure rather than executing ``main``, so it
    verifies that the derivation precedes the guards, not that the guards then behave
    correctly on the derived path. Those guards carry their own tests.
    """
    body = _main_body()
    derive_line = None
    guard_lines: list[int] = []
    for node in ast.walk(body):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Name) and fn.id == "shuffle_arm_out_dir":
                derive_line = node.lineno
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in (
                "refuse_canonical_interpretability_write", "refuse_existing_outputs",
            ):
                guard_lines.append(node.lineno)
                passed = [a.id for a in node.args if isinstance(a, ast.Name)]
                assert "out_dir" in passed, (
                    f"{node.func.id} is not handed out_dir, so it can check a "
                    "different path than the one written to"
                )
    assert derive_line is not None, (
        "main() no longer derives the arm directory; a shuffle run would write its "
        "floor artifacts straight into the observed directory"
    )
    assert guard_lines, "main() no longer calls the write guards"
    assert derive_line < min(guard_lines), (
        f"the arm is derived at line {derive_line}, AFTER a write guard at "
        f"{min(guard_lines)}; the overwrite check would then clear the observed "
        "directory rather than the arm's"
    )


def test_main_stamps_the_arm_into_the_emitted_provenance():
    """Also not covered by the helper test above: ``shuffle_stamps`` returning the
    right mapping is useless if ``main`` never unpacks it. A floor artifact is
    structurally identical to an observed one, so an unstamped arm on disk is
    indistinguishable from a result."""
    body = _main_body()
    unpacked = [
        value for node in ast.walk(body) if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if key is None  # ``**mapping`` inside a dict literal
    ]
    assert any(
        isinstance(v, ast.Call) and isinstance(v.func, ast.Name)
        and v.func.id == "shuffle_stamps"
        for v in unpacked
    ), (
        "main() no longer unpacks shuffle_stamps into the emitted payload, so a "
        "floor artifact would carry no record of which arm produced it"
    )


def test_the_seaad_roster_is_split_through_the_shared_chunk_helper():
    """The encoder's peak scales with the CHUNK, not with the roster, so a producer
    that passes one whole-roster chunk exhausts the card on the largest regions. That
    is not a property of those regions: the lever exists in the shared module and its
    siblings already use it.

    Pinned structurally because exercising it needs a real region on a GPU. What this
    catches is a revert to the hardcoded single chunk, which is how the producer got
    here.
    """
    source = Path(ccc.__file__).read_text()
    assert "donor_chunks=[seaad_region_roster(" not in source, (
        "the SEA-AD roster is passed as ONE whole-roster chunk; split it through "
        "split_donor_chunks so peak memory follows the chunk size"
    )
    tree = ast.parse(source)
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        and n.func.id == "split_donor_chunks"
    ]
    assert calls, "split_donor_chunks is never called"
    assert any(
        isinstance(a, ast.Call) and isinstance(a.func, ast.Name)
        and a.func.id == "seaad_encoder_chunk_size"
        for c in calls for a in c.args
    ), (
        "split_donor_chunks is not given seaad_encoder_chunk_size(args), so the CLI "
        "flag cannot reach the split and the chunking is not configurable"
    )


def test_the_encoder_chunk_is_stamped_on_the_seaad_branch():
    """Chunking REASSOCIATES the encoder's arithmetic, since each chunk pads to its own
    roster. Two artifacts produced at different chunk sizes are therefore not expected
    to agree bit for bit, and without the stamp a reader cannot tell which chunking
    produced the numbers they are comparing."""
    # A substring scan CANNOT test this: the argparse help text names
    # ``encoder_chunk_size`` too, so deleting the stamp itself leaves the string in
    # the file and the check green. Verified by mutation, which is how that was
    # caught. The payload key is what matters, so the payload is what is read.
    body = _main_body()
    stamped = [
        key.value for node in ast.walk(body) if isinstance(node, ast.Dict)
        for key in node.keys
        if isinstance(key, ast.Constant) and key.value == "encoder_chunk_size"
    ]
    assert stamped, (
        "no emitted payload carries an 'encoder_chunk_size' key, so a REASSOCIATING "
        "parameter is invisible in the output and two artifacts produced at different "
        "chunk sizes cannot be told apart"
    )
    assert _parsed([]).seaad_encoder_chunk is None, (
        "the default must be the un-chunked whole-roster path, so wiring the lever "
        "changes no existing result until it is asked for"
    )
