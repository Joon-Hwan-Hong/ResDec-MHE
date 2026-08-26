"""Every provenance row must keep all four requirements, and every comparable value must reproduce.

This is a REGRESSION guard, not a discovery tool. The sweep that produced it found four rows naming
the wrong artifact, six prose placeholders where a path belongs, five producers named by bare filename,
four rows with no EXP id, and a headline probability that reproduced from nothing. All of those are
fixed; this fails if any comes back.

**The assertions are ZERO-VALUED, not count-valued.** Asserting "103 rows" would fail the moment a row
is added, which trains the next person to edit the number rather than fix the row.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/audit/verify_provenance_index.py"


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    spec = importlib.util.spec_from_file_location("verify_provenance_index", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import json
    import sys
    argv = sys.argv
    try:
        sys.argv = ["verify_provenance_index.py"]
        mod.main()
    finally:
        sys.argv = argv
    return json.loads((ROOT / "outputs/canonical/provenance_index_verification.json").read_text())


def test_no_value_fails_to_reproduce(report):
    bad = [r["claim"] for r in report["rows"] if r["status"] == "not_found"]
    assert not bad, f"values not found in their named artifact: {bad}"


def test_every_row_carries_all_four_requirements(report):
    bad = [r["claim"] for r in report["rows"] if not r.get("structurally_complete")]
    assert not bad, f"rows missing an artifact, producer, registered EXP id or doc section: {bad}"


def test_every_comparable_row_carries_all_four_including_its_value(report):
    scored = [r for r in report["rows"] if r["status"] in ("reproduced", "not_found")]
    bad = [r["claim"] for r in scored if not r.get("has_all_four")]
    assert not bad, f"comparable rows short of all four: {bad}"


def test_the_report_actually_parsed_rows(report):
    """A zero-row parse would pass every assertion above, which is the shape of a green run that
    checked nothing."""
    assert report["stats"]["total_rows"] > 50
    assert report["stats"]["reproduced"] > 20


def test_every_headline_claim_reproduces_from_an_artifact(monkeypatch, tmp_path):
    """The check you would run before writing: each number V1 claims, against a file.

    Distinct from the provenance and agreement checks. Those ask whether the INDEX is sound and
    whether the DOCUMENTS agree. This takes the three headline sentences and verifies each number.
    """
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location(
        "verify_headline_claims", ROOT / "scripts/audit/verify_headline_claims.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "headline_claims_verification.json"
    monkeypatch.setattr(mod, "OUT", out)
    argv = sys.argv
    try:
        sys.argv = ["verify_headline_claims.py"]
        mod.main()
    finally:
        sys.argv = argv
    import json as _json
    rep = _json.loads(out.read_text())
    bad = [c["claim"] for c in rep["claims"] if not c["ok"]]
    assert not bad, f"headline claims that do not reproduce: {bad}"
    # a zero-claim run would pass the assertion above without checking anything
    assert len(rep["claims"]) >= 15


# --------------------------------------------------------------------------------------------
# Three regressions from the 2026-08-25 widening. Each one PASSED the suite before it was written.
# --------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("verify_provenance_index", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_declared_absent_does_not_swallow_a_live_number(mod):
    """The retraction wording appears INSIDE a parenthetical beside a number that must reproduce.

    Matching it against the raw cell skipped the whole row, taking the live headline with it.
    """
    live = "5/5, rank-1 in 3/5; chance P **0.00370** exact (was 0.00364, which reproduced from nothing)"
    cleaned = mod.re.sub(r"\((?:was|previously)[^)]*\)", " ", live, flags=mod.re.IGNORECASE)
    assert not mod.DECLARED_ABSENT.search(cleaned), "escape hatch fires on a row with a live number"
    assert mod.DECLARED_ABSENT.search("the 0.0217 carried by four documents; matches no artifact")


def test_matches_returns_the_field_it_found(mod):
    """A bare yes/no cannot distinguish the right field from a coincidence in an unrelated one."""
    pool = mod.flatten({"covariates_only": {"r": -0.07077358, "p": 0.4688}}, [])
    assert ("covariates_only.r", -0.07077358) in pool
    assert mod.matches("-0.0708", pool) == ["covariates_only.r"]
    assert mod.matches("+0.1789", pool) == []


def test_continuation_rows_are_value_checked_not_only_structure_checked(report):
    """A row naming no artifact inherits the one above it. Both halves must read the same file.

    The structural half used the carried path while the value half used the row's own empty one, so
    32 rows passed structure and were never compared against any artifact at all.
    """
    unchecked = [r["claim"] for r in report["rows"] if r["status"] == "no_json"]
    assert not unchecked, f"rows resolved an artifact for structure but not for their value: {unchecked}"


def test_the_checker_covers_what_the_V1_CLAIM_TEXT_asserts(monkeypatch, tmp_path):
    """The checker verified this project's DOCUMENTS and never V1's own claim sentence.

    That gap let a false universal ("22 baselines at Wilcoxon p<=0.0625 per seed", untrue for two of
    them) and an unlabelled estimator sit in the headline while three checkers ran green. Each
    substring below is a number the claim text asserts; losing one silently reopens the gap.
    """
    import importlib.util
    import json as _json
    import sys
    spec = importlib.util.spec_from_file_location(
        "verify_headline_claims", ROOT / "scripts/audit/verify_headline_claims.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path / "report.json")
    argv = sys.argv
    try:
        sys.argv = ["verify_headline_claims.py"]
        mod.main()
    finally:
        sys.argv = argv
    claims = " | ".join(c["claim"] for c in
                        _json.loads((tmp_path / "report.json").read_text())["claims"])
    for needed in ("22 baselines", "0.0625", "Stouffer", "SEA-AD transport", "n=77",
                   "nested deployable", "planted control"):
        assert needed in claims, f"V1 asserts {needed!r} and the checker no longer covers it"


def test_the_corrected_v1_claim_text_does_not_carry_the_retired_forms():
    """A correction can inherit the defect it corrects, so the corrected text is guarded too.

    Both retired forms are specific strings, not loose numbers: `0.0036` as H2's chance probability
    (the retired 0.00364, which reproduced from no artifact) and the universal `p<=0.0625 per seed`
    (false for the two XGBoost variants).
    """
    doc = (ROOT / "docs/results/2026-08-25-v1-claims-corrected.md").read_text()
    # The block is WRAPPED prose. Testing literals against it made the guard fail when a number
    # moved across a line break, which is a formatting change and not a content one.
    block = " ".join(doc.split("```")[1].split())
    assert "chance P 0.00370" in block, "the corrected chance probability is missing"
    assert "chance P 0.0036 " not in block and "chance P 0.0036\n" not in block
    # The corrected text FORBIDS the universal by quoting it, so a bare substring test flags the
    # prohibition as if it were the claim. Every occurrence must sit inside a "Do NOT write" clause.
    import re as _re
    for m in _re.finditer(r"p<=0\.0625 per seed", block):
        window = block[max(0, m.start() - 90):m.start()]
        assert "Do NOT write" in window or "do not write" in window, (
            "the false universal is ASSERTED, not forbidden, near: "
            + block[max(0, m.start() - 90):m.end() + 10])
    assert "1.56e-05" in block and "0.00160" in block, "the combined result must carry the claim"
    assert "101 of 110" in block and "0.09375" in block, "the per-seed split must be stated"
    for retired in ("0.00364", "+0.0361 advantage", "0.399"):
        assert retired not in block, f"retired figure {retired!r} reappeared"
    # The planted control has THREE Splatter arms and the two that worked are the quotable ones.
    # Quoting only those makes a non-monotonic control read as a dose-response, which is what the
    # artifact's own `bounds` field warns against and what the first version of this document did.
    assert "rank 3 of 16" in block and "1.4" in block, "the a0.2 anomaly must be stated"
    assert "Astrocyte" in block, "the abundant-cell-type failure must be stated"
    assert "NOT monotonic in alpha" in block
    # H2 is a RESIDUAL-arm statement and the arms are anti-correlated on the like-for-like roster,
    # so an arm-free "LOCO importance" invites a reviewer to compute the other one and disagree.
    assert "RESIDUAL-ARM" in block, "H2 must name which LOCO arm it rests on"
    assert "-0.5500" in block, "the arm disagreement must carry its number"


def test_the_tolerance_rule_does_not_swallow_measured_values(mod):
    """"to X" means a TOLERANCE after a reproduction verb and a VALUE everywhere else.

    The unqualified rule exempted "increment GROWS to +0.2055", so a measurement was never compared
    against the artifact that holds it. Both senses must survive.
    """
    import re
    def clean(v):
        return mod.re.sub(
            r"(reproduc\w+|match\w+|agree\w+|within|identical)([^|]{0,40}?)\bto\s+[-+]?\d*\.\d+",
            r"\1\2 ", v, flags=re.IGNORECASE)
    assert "0.2055" in clean("increment GROWS to +0.2055"), "a measured value was exempted"
    assert "0.01" not in clean("reproduces 4 published to 0.01"), "a tolerance is being demanded"
