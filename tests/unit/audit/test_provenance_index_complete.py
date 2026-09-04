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
    import re as _re

    path = ROOT / "docs/results/2026-08-25-v1-claims-corrected.md"
    # Scope is the WHOLE document. It was one fenced block while V1's claims were one quotable
    # paragraph. The seven-arm rewrite spread the same claims across seven sections and a
    # verification table, and a guard reading only the first fence passes while every bound it
    # exists to protect moves out of its range.
    #
    # Whitespace is flattened because the prose is WRAPPED: testing a literal against the raw text
    # fails when a number moves across a line break, which is a formatting change and not a
    # content one. Each assertion pairs a protected NUMBER with one word of its context, so
    # rewording is free and dropping the number is not.
    doc = " ".join(path.read_text().split())

    # --- arm 1, the baseline sweep ---------------------------------------------------------
    assert "1.56e-05" in doc and "0.00160" in doc, "the Stouffer-combined range must carry the claim"
    assert "101 of 110" in doc and "0.09375" in doc, "the per-seed split must be stated"
    # The corrected text FORBIDS the universal by quoting it, so a bare substring test flags the
    # prohibition as if it were the claim. Every occurrence must sit inside a "Do NOT write" clause.
    for m in _re.finditer(r"p<=0\.0625 per seed", doc):
        window = doc[max(0, m.start() - 95):m.start()]
        assert "Do NOT write" in window or "do not write" in window, (
            "the false universal is ASSERTED, not forbidden, near: "
            + doc[max(0, m.start() - 95):m.end() + 10])
    # A margin over TabPFN is a tie against a detectable difference of 0.0760.
    assert "+0.0026" in doc and "0.80" in doc, "the TabPFN tie must carry both of its numbers"

    # --- arm 2, the planted control --------------------------------------------------------
    # It has THREE Splatter arms and the two that worked are the quotable ones. Quoting only
    # those makes a non-monotonic control read as a dose-response, which is what the artifact's
    # own `bounds` field warns against and what the first version of this document did.
    assert "rank 3 of 16" in doc and "1.4" in doc, "the a0.2 anomaly must be stated"
    assert "Astrocyte" in doc, "the abundant-cell-type failure must be stated"
    assert "NOT monotonic in alpha" in doc

    # --- arm 3, the identity and every bound that travels with it --------------------------
    assert "0.00370" in doc, "the corrected chance figure is missing"
    # Document-wide presence of the label is too weak: the figure appears in the prose and again
    # in the verification table, so stripping the label from ONE of them left the guard green in
    # a mutation sweep. Require the label beside EVERY occurrence, and forbid the p-value form.
    for m in _re.finditer(r"0\.00370", doc):
        near = doc[max(0, m.start() - 80):m.end() + 80]
        assert "lower bound" in near, (
            "0.00370 is written without its bound label, so it reads as a p value, near: " + near)
    assert not _re.search(r"\bp\s*[=<>]?\s*0\.00370\b", doc), (
        "0.00370 is written as a p value; the five orderings share donors, so it bounds surprise")
    assert "327" in doc and "6.25" in doc, "the identity's donor stratum and its chance rate"
    assert "weighted mix" in doc, "the pooled 437-donor figure must be labelled a mix of strata"
    assert "no refitting" in doc, "our LOCO is zero-out ablation at inference and must say so"
    assert "-0.1080" in doc, "the ORDERING does not transport, and that number must stay"
    assert "-0.0292" in doc, "the purity rescue is R2-field-only; quote the rank field beside it"
    # The two LOCO arms are anti-correlated, so an arm-free "LOCO importance" invites a reviewer
    # to compute the other one and disagree.
    assert "residual-arm" in doc.lower(), "the claim must name which LOCO arm it rests on"
    assert "-0.5500" in doc, "the arm disagreement must carry its number"

    # --- forms retired by measurement ------------------------------------------------------
    # Bounded so a longer number that merely starts with these digits is not a false alarm.
    for retired in ("0.00364", "0.399"):
        assert not _re.search(rf"(?<![\d.]){_re.escape(retired)}(?!\d)", doc), (
            f"retired figure {retired!r} reappeared")
    for retired in ("+0.0361 advantage", "chance P 0.0036 "):
        assert retired not in doc, f"retired figure {retired!r} reappeared"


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
