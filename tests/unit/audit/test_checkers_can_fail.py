"""Every claim check must be capable of FAILING. A check that cannot fail is worse than none.

WHY THIS EXISTS, named as the defect it guards. The first version of
`scripts/audit/verify_headline_claims.py` contained a row that read a real artifact, multiplied it by
zero, and added the constant it was supposed to be checking. It printed a pass. I wrote a check that
could not fail inside a script whose only purpose is failing when a number is wrong, and I caught it by
re-reading rather than by any guard.

**TWO GUARDS, AND A PROBE PROVED NEITHER IS SUFFICIENT ALONE.**

`test_every_claim_is_capable_of_failing` perturbs each EXPECTED value past tolerance and re-runs the
getter. It catches a getter wired to return whatever is expected. **It does NOT catch the cheat that
motivated this file**: that getter returned the correct CONSTANT, so a mutated expectation still
differs from it and the check looks live. Running the probe was the only reason I know that.

`test_no_claim_getter_ignores_its_artifact` scans the source for the shape a disguised constant takes,
a read multiplied by zero with the literal added. That IS what catches the original cheat.

**Neither verifies the getter reads the RIGHT artifact**, and read-counting would not help either,
because the cheat performed a genuine read before discarding it. The property fully guarded here is
narrow: no claim is wired to its expectation, and no getter launders a constant through a zeroed read.
A getter that reads the wrong file and happens to agree would still pass, and I have no guard for that.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/audit/verify_headline_claims.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("verify_headline_claims", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_no_claim_is_wired_to_its_own_expectation(mod):
    """Perturb each expectation past tolerance; a getter that tracks the expectation is caught here.

    This does NOT catch a getter returning the correct constant. See the module docstring.
    """
    insensitive = []
    for hl, claim, want, tol, get in mod.CLAIMS:
        got = float(get())
        # a value the artifact cannot plausibly hold, well outside any tolerance
        mutated = want + max(10 * (tol or 1e-3), abs(want) + 1.0)
        if abs(got - mutated) <= (tol or 0):
            insensitive.append((hl, claim))
    assert not insensitive, (
        f"claims whose check passes against a deliberately wrong expectation, i.e. it is not "
        f"reading the artifact: {insensitive}")


def test_no_claim_getter_ignores_its_artifact(mod):
    """A getter returning a CONSTANT is the cheat's signature.

    The original defect multiplied a real read by zero and added the literal, so the getter's value did
    not depend on the file. Reading the source for that shape catches it where a numeric check cannot.
    """
    src = SCRIPT.read_text()
    assert "* 0" not in src and "*0 " not in src, (
        "a getter multiplies a read by zero, which is how a constant is disguised as a measurement")


def test_the_claim_table_is_not_empty_and_covers_all_three_headlines(mod):
    heads = {c[0] for c in mod.CLAIMS}
    assert heads == {"H1", "H2", "H3"}, f"headlines covered: {heads}"
    assert len(mod.CLAIMS) >= 15


def test_a_deliberately_broken_getter_is_caught_by_the_runner(mod, monkeypatch, tmp_path):
    """End to end: swap one claim for a wrong expectation and confirm main() reports a failure.

    The report is redirected to tmp. Writing a deliberately FAILING report to the canonical path
    raced the reader in test_provenance_index_complete.py under `-n 8`, in both directions, and
    left a false artifact behind if the process died mid-test.
    """
    import json
    import sys
    out = tmp_path / "headline_claims_verification.json"
    monkeypatch.setattr(mod, "OUT", out)
    good = list(mod.CLAIMS)
    hl, claim, want, tol, get = good[0]
    try:
        mod.CLAIMS[0] = (hl, claim + " [MUTATED]", want + 1.0, tol, get)
        argv = sys.argv
        sys.argv = ["verify_headline_claims.py"]
        try:
            mod.main()
        finally:
            sys.argv = argv
        rep = json.loads(out.read_text())
        assert rep["n_failed"] >= 1, "a mutated expectation did not produce a reported failure"
    finally:
        mod.CLAIMS[:] = good
