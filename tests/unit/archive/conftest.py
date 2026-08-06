"""Enforce the archive policy stated in ``README.md``, including under explicit paths.

THE GAP THIS CLOSES. ``README.md`` in this directory states the rule: *do not run these tests*. It is
enforced by ``--ignore=tests/unit/archive`` in ``pytest.ini``'s ``addopts``. That works for a bare
``pytest`` run and FAILS the moment a path is named on the command line, because an ``--ignore`` in
``addopts`` does not override explicitly requested paths. The project's own Tier-2 testing guidance is to
name the test files covering the modules you edited, so the recommended workflow defeats the documented
policy.

WHAT THAT COST (2026-08-06). A targeted run that listed 48 files by path pulled this directory in and
reported 54 failures. They were read first as evidence that a package refactor had broken something, then
as machine-load flakes. Both wrong: the error types were ``ModuleNotFoundError`` for
``src.models.components.cell_type_selector`` and friends, modules deleted in past redesigns, which is
exactly what an archive of pre-redesign tests is EXPECTED to contain. The tests were doing their job; the
enforcement was not.

WHY A CONFTEST RATHER THAN ``norecursedirs``. ``norecursedirs`` governs directory RECURSION, so an
explicitly named file inside this directory is still collected. A conftest in the directory it governs is
consulted however collection reached it, and it lives beside the README that states the rule, so the two
cannot drift apart.

THE ESCAPE HATCH IS DELIBERATE. ``README.md`` documents a restore procedure for resurrecting a test during
a regression hunt. ``--run-archived`` lets that happen in place without first moving files, and it is
opt-in, so it can only be reached on purpose.
"""

from __future__ import annotations

import pathlib

import pytest

_OPT = "--run-archived"

_REASON = (
    "archived pre-redesign test: excluded by tests/unit/archive/README.md policy. "
    f"Pass {_OPT} to run these deliberately."
)


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the opt-in flag that the README's restore procedure relies on."""
    parser.addoption(
        _OPT,
        action="store_true",
        default=False,
        help=(
            "Run the archived pre-redesign tests under tests/unit/archive/. They target code paths "
            "the canonical ResDec-MHE pipeline does not exercise and many reference deleted modules, "
            "so they are expected to fail. Off by default."
        ),
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Deselect everything under this directory unless the opt-in flag is given.

    DESELECT rather than skip: a skip still reports a result per test and would add about 1153 entries
    to every run's summary, which buries the signal the run was started for. Deselected items are
    counted once and stay out of the way.
    """
    # `getoption` with an explicit default rather than a bare lookup. `pytest_addoption` above only runs
    # when this file is an INITIAL conftest, which happens when a path under this directory is named on
    # the command line (the case that matters). If pytest instead reaches this conftest during collection
    # of a parent directory, the option was never registered and a bare `getoption` would raise
    # `ValueError: no option named 'run-archived'`, turning a policy guard into a crash. Defaulting to
    # False means the archive stays excluded in exactly that case, which is the safe direction.
    if config.getoption(_OPT, default=False):
        return
    here = str(pathlib.Path(__file__).parent.resolve())
    keep, drop = [], []
    for item in items:
        (drop if str(pathlib.Path(str(item.fspath)).resolve()).startswith(here) else keep).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
