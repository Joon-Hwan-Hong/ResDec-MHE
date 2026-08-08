"""Build a driver's test ``args`` from ITS OWN parser, instead of hand-copying the dest list.

THE DEFECT THIS REMOVES. 31 test files construct an ``argparse.Namespace`` by hand to drive a
producer. Each one is a SECOND DEFINITION of that driver's argument list, and it goes stale the
moment a dest is added. The failure surfaces as ``AttributeError`` at RUNTIME, inside whatever
unrelated test happens to reach the new code path, with nothing pointing back at the parser change
that caused it.

That has now happened SIX times. D203 recorded three, D272 the fifth and added
``test_args_fixture_carries_every_parser_destination`` to stop the next one, and on 2026-08-06
adding ``--predict-chunk-size`` to two drivers broke ten tests in files nobody had edited. The
guard did not stop it because the guard lives in ONE file: it protected 1 of the 31 fixtures. A
guard whose scope does not match its defect's scope is a note, not prevention.

WHY A DERIVATION RATHER THAN A WIDER GUARD. A guard over 31 copies still leaves 31 copies. Deriving
the Namespace from ``build_parser().parse_args([])`` means a new dest is picked up by every fixture
automatically and a fixture CANNOT reference a dest the parser does not declare. One definition, no
copies, nothing to keep in sync.

USAGE::

    from tests.support.driver_args import args_for
    import scripts.resdec_mhe.whole_model.run_occlusion as mod

    args = args_for(mod, cohort="rosmap", out_dir=tmp_path)

PRECONDITION. The driver must expose a parser-BUILDER that returns the parser, separately from
``main()``. Measured 2026-08-07: 23 of 89 drivers under ``scripts/resdec_mhe`` do. Every driver
implicated in the 2026-08-06 break is among those 23, so conversion starts with zero refactoring;
the remaining 66 need ``build_parser()`` extracted from ``main()`` first, which is its own task and
must not be smuggled into a test change.

A SECOND PRECONDITION, and it is a different bucket from the one above. Having a builder is not
enough: the parser must also accept the argv it is given. A driver with a REQUIRED argument
(``run_distributional_resilience`` takes a ``subcommand`` positional) makes ``parse_args([])`` raise
``SystemExit(2)``. Those drivers need no refactoring either, only ``_argv`` carrying the mandatory
arguments. Check both before calling a fixture a zero-refactor conversion; assuming the first
implies the second broke four tests once.
"""

from __future__ import annotations

import argparse
from typing import Any

_BUILDER_NAMES = ("build_parser", "_build_parser", "_build_argparser", "make_parser")


def _find_builder(module: Any):
    """Return the module's parser-builder, or raise with the reason it cannot be used."""
    for name in _BUILDER_NAMES:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    raise AttributeError(
        f"{module.__name__} exposes no parser-builder among {_BUILDER_NAMES}. It most likely "
        "builds its parser inline in main(). Extract a build_parser() that RETURNS the parser "
        "before deriving fixtures from it; do not hand-copy the dest list, which is the defect "
        "this helper exists to remove."
    )


def args_for(
    module: Any, *, _argv: list[str] | None = None, **overrides: Any
) -> argparse.Namespace:
    """Every dest the driver declares, at its real defaults, with ``overrides`` applied.

    Two properties matter, and both are the point:

    1. A dest added to the parser appears here WITHOUT touching any test.
    2. An override naming a dest the parser does not declare raises immediately, rather than
       silently setting an attribute nothing reads. A typo'd override is otherwise invisible:
       the test passes while exercising a default it meant to change.

    ``parse_args`` is given an explicit argv rather than reading ``sys.argv``, so the driver's own
    required-argument rules apply to what the caller states rather than to pytest's command line.

    ``_argv`` SUPPLIES THE DRIVER'S REQUIRED ARGUMENTS, and nothing else. A driver whose parser has
    a required positional (``run_distributional_resilience`` takes a ``subcommand``) cannot be
    parsed from an empty argv: ``parse_args([])`` raises ``SystemExit(2)``. Passing
    ``_argv=["wasserstein"]`` satisfies that one requirement while every optional dest still comes
    from the parser's own defaults.

    **This does not reintroduce the defect.** The defect is a test file restating a driver's whole
    DEST LIST, which goes stale silently when a dest is added. ``_argv`` states only the arguments
    the driver itself declares as mandatory, and if that set changes the parser raises here rather
    than handing back a Namespace missing a dest. It is named with a leading underscore so it
    cannot collide with a real dest of the same name.
    """
    parser = _find_builder(module)()
    args = parser.parse_args(list(_argv or []))
    for key, value in overrides.items():
        if not hasattr(args, key):
            declared = ", ".join(sorted(vars(args)))
            raise AttributeError(
                f"{module.__name__}'s parser declares no dest {key!r}. Declared: {declared}"
            )
        setattr(args, key, value)
    return args
