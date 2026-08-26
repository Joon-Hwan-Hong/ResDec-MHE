"""The registry index must enumerate BOTH header levels, and must refuse rather than under-report.

Each test names a specific wrong implementation and fails on it.

1. **Matching `^## ` alone.** MASTER-INFO holds entries at `## EXP-NNN` and `### EXP-NNN` and its
   own instructions say both are canonical. The first version of the generator matched `^##\\s+`,
   which cannot match `### `, and dropped 75 of 318 entries. The dropped set was not random: it is
   where the later corrections were written, so the index answered EXP-171 with its original eight
   hits and never surfaced EXP-179 recording that those hits were tied at the permutation floor.
   A short index looks exactly like a complete one, so the generator counts the source itself and
   aborts on a mismatch.
2. **Treating a bare `EXP-NNN` as a unique key.** Addenda and multi-part entries reuse an id
   deliberately. An index that lists a first entry without its continuations reproduces the failure
   in (1) one level down.
3. **Slicing a text window before matching ids.** Cutting `EXP-042` mid-number leaves `EXP-0`, which
   parses as a phantom experiment zero.
4. **Letting an amendment point backwards.** An entry cannot correct one that was not yet written,
   and two entries that discuss each other otherwise each claim to amend the other.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/audit/build_experiment_index.py"


@pytest.fixture(scope="module")
def bei():
    spec = importlib.util.spec_from_file_location("build_experiment_index", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_head_matches_both_header_levels(bei):
    assert bei.HEAD.match("## EXP-001-canonical-resdec-mhe-5fold-seed42")
    assert bei.HEAD.match("### EXP-179: EXP-171's eight hits were TIED AT THE PERMUTATION FLOOR")


def test_parse_finds_every_registry_header(bei):
    text = (ROOT / "docs/MASTER-INFO.md").read_text(errors="replace")
    # The one `^#{2,3} EXP-` line that is not an entry is the template's `EXP-NNN-<short-name>`,
    # which the digit anchor excludes.
    expected = len(re.findall(r"(?m)^#{2,3} EXP-\d", text))
    assert len(bei.parse(text)) == expected


def test_level_2_only_regex_would_under_report(bei):
    """The defect in (1), reinstated: it must be detectable, not silent."""
    text = (ROOT / "docs/MASTER-INFO.md").read_text(errors="replace")
    good = bei.HEAD
    try:
        bei.HEAD = re.compile(r"^(##)\s+(EXP-[0-9][0-9A-Za-z_-]*)(.*)$")
        n_defective = len(bei.parse(text))
    finally:
        bei.HEAD = good
    assert n_defective < len(bei.parse(text))


REGISTRY = """## EXP-900-original-claim
body line one
body line two

## EXP-901: RETRACTION of EXP-900 -- the claim does not hold
body line one
body line two

## EXP-902: the margin SURVIVES the baseline correction at one fifth its size
body line one
body line two

## EXP-900 addendum: a later finding under the same id
body line one
body line two
"""


def test_reused_id_is_flagged_as_a_continuation(bei):
    entries = bei.parse(REGISTRY)
    bei.amendment_edges(entries)
    flags = {(e["key"], e["line"]): e["is_continuation"] for e in entries}
    assert list(flags.values()) == [False, False, False, True]


def test_cross_reference_links_the_retracted_entry(bei):
    edges, _ = bei.amendment_edges(bei.parse(REGISTRY))
    assert "EXP-901" in edges[900]


def test_a_correction_word_with_no_id_beside_it_creates_no_link(bei):
    """`SURVIVES the baseline correction` names no experiment and must not link one."""
    edges, _ = bei.amendment_edges(bei.parse(REGISTRY))
    assert 902 not in edges


def test_window_slicing_does_not_invent_experiment_zero(bei):
    """The defect in (3): ids are matched whole, so no truncated `EXP-0` can appear."""
    entries = bei.parse((ROOT / "docs/MASTER-INFO.md").read_text(errors="replace"))
    edges, _ = bei.amendment_edges(entries)
    stems = {e["stem"] for e in entries}
    assert not set(edges) - stems


def test_no_amendment_points_backwards(bei):
    """The defect in (4): an entry cannot amend one registered after it."""
    entries = bei.parse((ROOT / "docs/MASTER-INFO.md").read_text(errors="replace"))
    edges, _ = bei.amendment_edges(entries)
    first = {}
    for e in entries:
        first.setdefault(e["stem"], e["line"])
    by_key = {}
    for e in entries:
        by_key.setdefault(e["key"], e["line"])
    for base, amenders in edges.items():
        for a in amenders:
            if by_key[a] != first[base]:
                assert by_key[a] > first[base], f"{a} amends EXP-{base:03d} but precedes it"


def test_every_link_carries_the_text_that_triggered_it(bei):
    """A stamp the reader cannot check is a stamp taken on the detector's word."""
    entries = bei.parse((ROOT / "docs/MASTER-INFO.md").read_text(errors="replace"))
    edges, evidence = bei.amendment_edges(entries)
    for base, amenders in edges.items():
        for a in amenders:
            if not a.startswith(f"EXP-{base:03d}"):
                assert (base, a) in evidence


def test_slug_style_headers_keep_a_readable_title(bei):
    assert bei.title_of("EXP-001-canonical-resdec-mhe-5fold-seed42", "") == \
        "canonical resdec mhe 5fold seed42"
    assert bei.title_of("EXP-179", ": the hits were tied") == "the hits were tied"


AMENDMENT_DIRECTION = """## EXP-800-original
body one
body two

## EXP-801: RETRACTS EXP-800's central claim
body one
body two

## EXP-802: a later note
This restates EXP-801's own correction of the earlier reading.
body two

## EXP-803: something else
**Related:** EXP-800, EXP-801 (both superseded snapshots of the same tree)
body two
"""


def test_amendment_direction_and_false_positives(bei):
    """Direction is set by whether the id PRECEDES the verb, not by an apostrophe.

    Keying on the possessive alone dropped two real edges (EXP-218 and EXP-239, both phrased
    'RETRACTS EXP-NNN's ...'), while ignoring direction entirely made three correctors look corrected.
    A `Related:` line names neighbours and must not become a retraction.
    """
    edges, _ = bei.amendment_edges(bei.parse(AMENDMENT_DIRECTION))
    assert "EXP-801" in edges.get(800, []), "id AFTER the verb is the OBJECT and must be linked"
    assert 801 not in edges or not [a for a in edges[801] if a.startswith("EXP-802")], \
        "id BEFORE the verb is the AGENT and must not be linked as corrected"
    assert not [a for a in edges.get(800, []) if a.startswith("EXP-803")], \
        "a Related: line must not create an amendment edge"


LABELLED_TRUE_EDGES = {148: "EXP-152", 150: "EXP-151", 165: "EXP-166", 200: "EXP-207",
                       218: "EXP-220", 239: "EXP-240", 171: "EXP-179", 272: "EXP-274",
                       106: "EXP-121", 4: "EXP-006", 15: "EXP-035"}
LABELLED_FALSE_EDGES = {88: "EXP-093", 281: "EXP-283", 244: "EXP-284"}


def test_recall_on_the_labelled_amendment_set(bei):
    """Both directions, because fixing one has twice broken the other.

    The direction fix ('id before the verb is the agent') dropped EXP-218 and EXP-239. The
    Related-line suppression then dropped EXP-004 and EXP-015, whose supersessions sit inside the
    id's own parenthetical on a `Related experiments:` line. Neither regression was visible without a
    labelled set held in one place, so it lives here.
    """
    import json
    idx = json.loads((ROOT / "outputs/canonical/experiment_index.json").read_text())
    edges = {int(k): v for k, v in idx["amendment_edges"].items()}
    missed = [f"EXP-{b:03d} <- {w}" for b, w in LABELLED_TRUE_EDGES.items()
              if not any(a.startswith(w) for a in edges.get(b, []))]
    assert not missed, f"true amendment edges lost: {missed}"


def test_the_known_false_edges_stay_suppressed(bei):
    """A neighbour list, a possessive agent, and a 'retracted BY' all name the CORRECTOR."""
    import json
    idx = json.loads((ROOT / "outputs/canonical/experiment_index.json").read_text())
    edges = {int(k): v for k, v in idx["amendment_edges"].items()}
    returned = [f"EXP-{b:03d} <- {w}" for b, w in LABELLED_FALSE_EDGES.items()
                if any(a.startswith(w) for a in edges.get(b, []))]
    assert not returned, f"false amendment edges returned: {returned}"
