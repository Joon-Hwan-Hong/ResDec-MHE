"""``import src.data`` must not drag in the model stack.

THE DEFECT THIS NAMES (measured 2026-08-06). ``src/data/__init__.py`` re-exported
``CognitiveResilienceDataModule`` eagerly, so importing ANYTHING under ``src.data`` first
imported the Lightning datamodule and its whole closure:

    import src        ->    1 module
    import src.data   -> 6020 modules, including torch, pandas, scipy, sklearn,
                          matplotlib and PIL

A feature loader has no need of a plotting stack. 205 modules in this repo import
something from ``src.data.*``, and ``tests/conftest.py`` imports ``src.data.constants``, so
every pytest session paid it at collection. The re-export had ZERO consumers: all fifteen
real users write ``from src.data.datamodule import CognitiveResilienceDataModule``, and
nothing accessed it as a package attribute.

WHY A MODULE COUNT AND NOT A TIMING. This box is shared, and its load moved between 4.5
and 75.8 within minutes while these numbers were being taken, so no wall-clock figure
measured here is attributable to the code. The module count is load-independent and is the
only honest instrument for this claim. It is also the one that fails loudly when someone
adds a convenience import back.

WHAT THIS DOES NOT CLAIM: that it fixes the ``--help`` subprocess test in #445. That
script imports the TabPFN helpers directly and remains heavy; this removes one contributor,
not the whole cost.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

# Generous: the point is to catch a re-export of the model stack, not to police a module
# or two of drift. `src.data` sat at 2 right after the removal.
_MAX_MODULES = 40

_HEAVY = ("torch", "matplotlib", "sklearn", "PIL", "lightning", "pytorch_lightning")


def _import_cost(module: str) -> tuple[int, set[str]]:
    """Import ``module`` in a FRESH interpreter and report what it pulled in.

    A subprocess is required: within this process the whole stack is already imported by
    the test session itself, so `sys.modules` would show nothing and the check would pass
    vacuously no matter how heavy the package became.
    """
    code = textwrap.dedent(
        f"""
        import json, sys
        before = set(sys.modules)
        import {module}
        new = set(sys.modules) - before
        print(json.dumps({{"n": len(new), "tops": sorted({{m.split('.')[0] for m in new}})}}))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=900
    )
    assert out.returncode == 0, f"importing {module} failed:\n{out.stderr[-2000:]}"
    import json

    payload = json.loads(out.stdout.strip().splitlines()[-1])
    return payload["n"], set(payload["tops"])


# Packages whose eager re-exports were removed, with what they cost before.
#
# ALL FIVE, one rule: a package does not re-export its submodules. `src.analysis` and
# `src.visualization` were briefly planned to get a lazy PEP 562 `__getattr__` instead, on the
# grounds that they had "8 and 28 real consumers". That was a count of distinct NAMES, not files.
# An AST scan over 761 files gives 3 files and 2 files, and 2 of those 5 need no edit at all
# because they import SUBMODULES (`conditional_mi`, `resdec_ccc_importance`), which resolve by
# submodule fallback with an empty __init__. The real migration was three files under
# `scripts/analysis/`, so the shim's one advantage (touching no consumer) was not worth a second
# mechanism plus a 71-entry name->module map that can drift out of sync with the code.
#
# The `was` figures for analysis/visualization are recorded as None: the cost was established by
# the AST consumer scan and the module counts below, not by a before/after measurement on a loaded
# box, and inventing a number here would be a figure with no referent.
_LIGHT_PACKAGES = {
    "src.data": 6020,
    "src.models": 1257,
    "src.utils": 3672,
    "src.analysis": None,
    "src.visualization": None,
}


import pytest  # noqa: E402


@pytest.mark.parametrize("package,was", sorted(_LIGHT_PACKAGES.items()))
def test_a_stripped_package_does_not_pull_the_model_stack(package: str, was: int) -> None:
    """FAILS ON: a convenience re-export creeping back into any of them.

    These files are short and inviting, and one `from src.X.y import Z` line costs every
    consumer the whole closure.
    """
    n, tops = _import_cost(package)
    offenders = sorted(set(_HEAVY) & tops)
    assert not offenders, (
        f"`import {package}` now pulls {offenders}, so its __init__ imports the model "
        f"stack again. Import submodules directly; it brought in {n} modules."
    )
    before = f"; it was {was} before the eager re-export was removed" if was else ""
    assert n <= _MAX_MODULES, (
        f"`import {package}` pulled {n} modules (limit {_MAX_MODULES}){before}."
    )


def test_importing_the_data_package_does_not_pull_the_model_stack() -> None:
    """FAILS ON: a convenience re-export in ``src/data/__init__.py``.

    This is the exact regression: the file is short and inviting, and one
    ``from src.data.datamodule import ...`` line there costs every consumer the closure.
    """
    n, tops = _import_cost("src.data")
    offenders = sorted(set(_HEAVY) & tops)
    assert not offenders, (
        f"`import src.data` now pulls {offenders}, which means something in "
        "src/data/__init__.py imports the model stack again. Import submodules directly; "
        f"the package brought in {n} modules."
    )
    assert n <= _MAX_MODULES, (
        f"`import src.data` pulled {n} modules (limit {_MAX_MODULES}). It was 6020 before "
        "the eager re-export was removed and 2 after."
    )


def test_the_datamodule_is_still_importable_by_its_real_path() -> None:
    """The removal must not break the fifteen call sites that actually use it."""
    from src.data.datamodule import CognitiveResilienceDataModule

    assert CognitiveResilienceDataModule.__name__ == "CognitiveResilienceDataModule"


def test_the_check_can_see_a_heavy_package_at_all() -> None:
    """The guard must not pass vacuously.

    A subprocess module count is exactly the kind of check that silently measures nothing
    if the harness is wrong, so this asserts the instrument registers a package known to
    be heavier than the threshold.

    The witness is `pandas` (about 509 modules against a 40-module limit) rather than
    `src.data.datamodule` (about 7693). Proving non-vacuity needs a package heavy ENOUGH,
    not the heaviest available, and importing the whole model stack here made this file
    one of the slowest in the suite while several xdist workers did it at once. The
    property asserted is identical; only the witness is cheaper.
    """
    n, tops = _import_cost("pandas")
    assert n > _MAX_MODULES, (
        "the import-cost probe reported a light footprint for pandas, so it is not "
        f"measuring what it claims ({n} modules, tops={sorted(tops)[:8]})"
    )
