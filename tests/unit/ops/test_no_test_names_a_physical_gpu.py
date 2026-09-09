"""No test may name a physical GPU, and a declared card must be respected.

THE DEFECT THIS PINS, AND IT COST A TRAINING ARM. `test_run_coverage_stratified_loco.py` passed
``--device cuda:1`` to a subprocess. That aims at one physical card whatever else is running on it,
and `CUDA_VISIBLE_DEVICES` cannot stop it because the index is inside the script's own argument. On
2026-09-09 a run of that test landed on a card holding a five-fold training arm that needed 39 GiB
of the card's 47, and the arm died with an out-of-memory naming a 12.57 GiB neighbour.

The remedy is not a promise to run the suite at a quieter time, because the next person has made no
such promise. It is `reserve_free_gpu`, which honours an existing pin, otherwise picks a card that
is neither running a compute process nor declared by a long run, and SKIPS when none is free.

These tests keep it that way.
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

from tests.conftest import WORKTREE_ROOT, reserve_free_gpu

_TESTS = WORKTREE_ROOT / "tests"
# ONLY cuda:1 AND ABOVE, and the narrowness is the point. `cuda:0` is what a correctly pinned
# process uses, because after CUDA_VISIBLE_DEVICES there is exactly one visible device and it is
# device 0. An index of 1 or more can only be reaching PAST a pin at a second physical card, which
# is the defect that killed a training arm. A rule that also banned cuda:0 would flag the safe
# form and teach people to route around the guard.
_LITERAL = re.compile(r"cuda:[1-9]")

# Files that mention a cuda index in SYNTHETIC data rather than to place real work: fake regressor
# device lists and namespace stubs that never touch a driver. Each is listed with what it does, so
# adding to this set is a deliberate act rather than a way past the guard.
_SYNTHETIC_ONLY = {
    "tests/unit/analysis/whole_model/test_base_sae.py":
        "device strings inside _FakeFittedRegressor, which allocates nothing",
    "tests/unit/analysis/whole_model/test_donor_attention.py":
        "a devices_ list on a SimpleNamespace stub, which allocates nothing",
}


def _code_lines_with_a_cuda_index(path: Path) -> list[str]:
    """Lines naming a cuda index, excluding comments and docstrings.

    A comment explaining the rule is not a violation of it, so the scan reads the parsed source
    rather than the raw text: this file itself, and the fixed call site, both discuss ``cuda:1``.
    """
    src = path.read_text()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None and node.body:
                first = node.body[0]
                docstrings.update(range(first.lineno, (first.end_lineno or first.lineno) + 1))
    out = []
    for i, line in enumerate(src.splitlines(), start=1):
        if i in docstrings:
            continue
        code = line.split("#", 1)[0]
        if _LITERAL.search(code):
            out.append(f"{path.relative_to(WORKTREE_ROOT)}:{i}: {line.strip()}")
    return out


def test_no_test_places_real_work_on_a_named_physical_card():
    offenders: list[str] = []
    for path in sorted(_TESTS.rglob("test_*.py")):
        rel = str(path.relative_to(WORKTREE_ROOT))
        if rel in _SYNTHETIC_ONLY:
            continue
        offenders.extend(_code_lines_with_a_cuda_index(path))
    assert not offenders, (
        "these tests name a physical GPU, which reaches past CUDA_VISIBLE_DEVICES and can land on "
        "a card someone else is using. Use tests.conftest.reserve_free_gpu instead:\n  "
        + "\n  ".join(offenders)
    )


def test_the_allowlisted_files_still_only_use_synthetic_devices():
    """An allowlist that is never re-checked becomes a hole. Each entry must still be synthetic."""
    for rel, why in _SYNTHETIC_ONLY.items():
        path = WORKTREE_ROOT / rel
        assert path.is_file(), f"{rel} is allowlisted but does not exist; drop the entry ({why})"
        hits = _code_lines_with_a_cuda_index(path)
        assert hits, f"{rel} no longer names a cuda index at all; drop it from the allowlist"
        for h in hits:
            assert ("Fake" in h or "SimpleNamespace" in h or "devices_" in h
                    or "_single_hook_target" in h), (
                f"{rel} now names a cuda index outside a synthetic stub, so the allowlist entry "
                f"({why}) no longer covers it: {h}"
            )


def test_an_explicit_pin_is_honoured_rather_than_second_guessed(monkeypatch):
    """A caller that has already chosen a card keeps it, and addresses cuda:0 after the pin."""
    pytest.importorskip("torch")
    import torch
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    got = reserve_free_gpu()
    assert got["child_env"] == {"CUDA_VISIBLE_DEVICES": "1"}
    assert got["child_device"] == "cuda:0"
    assert got["in_process_device"] == "cuda:0"


def test_a_declared_card_is_treated_as_busy_even_when_the_driver_says_it_is_idle(monkeypatch, tmp_path):
    """The between-folds hole, which a gauge alone cannot see.

    A five-fold run is five processes in a chain. Between one fold exiting and the next allocating,
    the card reports no compute process and a few tens of MiB. That reading is true and not
    predictive; it was observed at 15:12:05 on 2026-09-09, in the second one fold ended and the
    next began. A reservation naming a LIVE pid closes it.
    """
    from scripts.audit import gpu_reservation as res
    monkeypatch.setattr(res, "RESERVATION_DIR", tmp_path)

    res.hold(0, "a live run", pid=os.getpid())
    assert 0 in res.held_cards()

    # A reservation whose owner is gone is stale, ignored, and cleaned up, so a crashed run cannot
    # hold a card for ever.
    res.hold(1, "a dead run", pid=999_999_999)
    held = res.held_cards()
    assert 1 not in held
    assert not (tmp_path / "card1.json").exists()

    assert res.release(0) is True
    assert res.held_cards() == {}
