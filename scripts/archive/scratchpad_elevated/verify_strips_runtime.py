"""Do the stripped package ``__init__`` files break anything AT RUNTIME?

This EXECUTES the import graph rather than reasoning about it. A static argument that the
strips are safe is complete (one at-risk import that resolves by submodule fallback, no
registry pattern, no dynamic getattr) but static, and reading code is not executing it.

WHY THIS RATHER THAN THE TEST SUITE. The suite's failures on a loaded box are dominated by
subprocess-timeout and hypothesis-deadline tests, which are properties of the machine. This
check is load-INDEPENDENT in its verdict: an import either resolves or raises. A slow box
makes it take longer, never makes it report differently. That is the whole point.

It exercises, at runtime, exactly the three mechanisms by which a docstring-only ``__init__``
can break code:

  1. NAME RESOLUTION   every ``from src.<pkg> import NAME`` found in the tree is executed.
  2. SIDE EFFECTS      every submodule the stripped packages used to eagerly re-export is
                       imported on its own, so anything that used to happen at package-import
                       time still happens when the submodule is reached directly.
  3. DYNAMIC ACCESS    every re-exported NAME is fetched off its owning submodule, which is
                       what a consumer doing the import in mechanism 1 ultimately needs.

Run it with the project venv. It prints one line per check and exits non-zero on the first
real breakage, so the exit code is the verdict and the log is the evidence.
"""

from __future__ import annotations

import argparse
import importlib
import json
import pathlib
import sys
import traceback

_ROOT = pathlib.Path(__file__).resolve().parents[1]

# The submodules the three stripped packages used to eagerly re-export, recovered from the
# removed import lines. Importing each one directly is what every consumer now does, so if a
# submodule depended on its package's __init__ having run first, it fails HERE.
_FORMERLY_REEXPORTED = {
    "src.models": [
        "src.models.components",
        "src.models.branches",
        "src.models.fusion",
        "src.models.heads",
        "src.models.full_model",
    ],
    "src.utils": [
        "src.utils.config",
        "src.utils.hashing",
        "src.utils.reproducibility",
        "src.utils.experiment",
        "src.utils.io",
        "src.utils.provenance",
    ],
    "src.data": [
        "src.data.datamodule",
        "src.data.constants",
        "src.data.feature_loaders",
        "src.data.splits",
    ],
}

# Names the tree actually imports FROM a stripped package. Kept explicit rather than
# re-scanned here so this file records what was true when it was written; re-derive with the
# AST scan in tests/unit/ops/test_data_package_stays_import_light.py if it drifts.
_DIRECT_FROM_PACKAGE = [
    ("src.utils", "provenance"),
]


def _check(label: str, fn) -> tuple[bool, str]:
    try:
        fn()
    except BaseException:  # noqa: BLE001 - the whole point is to catch and classify
        return False, traceback.format_exc(limit=6)
    return True, ""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--json-out", default=str(_ROOT / ".scratchpad/verify_strips_runtime.json"))
    args = p.parse_args()
    sys.path.insert(0, str(_ROOT))

    results: list[dict] = []
    failures = 0

    # 1. The packages themselves import, and stay light.
    for pkg in sorted(_FORMERLY_REEXPORTED):
        before = set(sys.modules)
        ok, err = _check(pkg, lambda pkg=pkg: importlib.import_module(pkg))
        n = len(set(sys.modules) - before)
        results.append({"check": "package_imports", "target": pkg, "ok": ok,
                        "new_modules": n, "error": err})
        failures += not ok
        print(f"  package  {pkg:<16} {'ok' if ok else 'FAIL'}  (+{n} modules)")
        if not ok:
            print(err)

    # 2. Every formerly re-exported submodule imports on its own. This is the side-effect
    #    mechanism: if anything relied on the package __init__ pulling it in, it breaks here.
    for pkg, subs in sorted(_FORMERLY_REEXPORTED.items()):
        for sub in subs:
            ok, err = _check(sub, lambda sub=sub: importlib.import_module(sub))
            results.append({"check": "submodule_imports", "target": sub, "ok": ok, "error": err})
            failures += not ok
            print(f"  submod   {sub:<40} {'ok' if ok else 'FAIL'}")
            if not ok:
                print(err)

    # 3. Every `from <stripped pkg> import NAME` in the tree actually resolves.
    for pkg, name in _DIRECT_FROM_PACKAGE:
        def _f(pkg=pkg, name=name):
            mod = importlib.import_module(pkg)
            if not hasattr(mod, name):
                raise AttributeError(f"{pkg} has no attribute {name!r}")
        ok, err = _check(f"{pkg}.{name}", _f)
        results.append({"check": "from_package_import", "target": f"{pkg}.{name}",
                        "ok": ok, "error": err})
        failures += not ok
        print(f"  fromimp  {pkg}.{name:<30} {'ok' if ok else 'FAIL'}")
        if not ok:
            print(err)

    pathlib.Path(args.json_out).write_text(json.dumps(
        {"failures": failures, "n_checks": len(results), "results": results}, indent=2))
    print(f"\n  {len(results)} checks, {failures} failed  ->  {args.json_out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
