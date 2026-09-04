"""What in the Methods section makes a claim about the code, and what checks it.

WHY THIS EXISTS. `CURRENT.md` carried "~68 UNVERIFIED TIER-2/3 ITEMS from the Methods-versus-code
audit, in that agent's report" for several sessions. The report is not on disk, not under `docs/`,
not under `.scratchpad/`, not under `outputs/`, and not in either session transcript; the only
occurrences of the number are that line and later restatements of it. So 68 was a remembered figure
with nothing behind it, and the fix for a number with no source is not a sentence saying so. It is a
producer that derives the number, which is this file.

WHAT THE EXISTING GATES ALREADY COVER. `checks.check_numbers` runs inside every `save()` and holds
every prose number to `number_ledger.json`, which reproduces 469 values from named artifacts. Number
provenance is therefore NOT the uncovered surface, and an audit that counted numbers would be
counting something already checked.

WHAT NOTHING COVERS, and it is where EXP-320's six real defects came from. A Methods sentence can
assert a PROCEDURE: that the target is fitted once, that gradients are clipped, that a filter blocks
on cell type. Every one of those is true or false of the code, none carries a number the ledger can
hold, and no gate reads them. EXP-320 found six such sentences false by hand. This enumerates the
surface those six came out of, so the next pass has a list instead of a memory.

THE THREE CLASSES, and a sentence can be in more than one:

  * NUMERIC. Carries a numeral. The ledger already holds these, and the artifact records which of
    its numerals are ledger-certified so a gap in the gate shows up here rather than silently.
  * IDENTIFIED. Names something the repository either has or does not: a snake_case or CamelCase
    symbol, a dotted module path, a file name, or a tool with a version. Each is resolved against a
    concatenation of every tracked `.py`, `.yaml`, `.yml`, `.toml` and `.cfg` under `src/`,
    `scripts/` and `configs/`. An identifier that resolves is a claim a reader can follow; one that
    does not is a lead.
  * PROCEDURAL ONLY. Carries a procedural verb and neither a numeral nor a resolvable identifier.
    Nothing in this repository checks these, by construction, and the count of them is the number
    that replaces 68.

THE CLASSIFIER IS DELIBERATELY GENEROUS toward "checked". A sentence is only counted as uncovered
when it carries no numeral and no resolvable identifier, so the reported figure is a LOWER BOUND on
the unchecked surface rather than an inflated one.

RUN: .venv/bin/python -u scripts/audit/methods_code_claim_surface.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

DOCX = ROOT / "docs/manuscript/manuscript.docx"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"
OUT = ROOT / "outputs/canonical/methods_code_claim_surface.json"
CODE_DIRS = ("src", "scripts", "configs")
CODE_SUFFIXES = (".py", ".yaml", ".yml", ".toml", ".cfg")

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_URL = re.compile(r"\b(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:org|com|edu|gov|net|io|aws)\b")
_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CAMEL = re.compile(r"\b(?:[A-Z][a-z0-9]+){2,}\b")
_DOTTED = re.compile(r"\b[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)+\b")
_FILE = re.compile(r"\b[\w./-]+\.(?:py|yaml|yml|json|npz|npy|csv|h5ad|pt|docx)\b")
_TOOL_VERSION = re.compile(r"\b([A-Za-z][\w-]{2,})[ -]v?(\d+\.\d+(?:\.\d+)?)\b")
# A sentence that asserts something was DONE to the data is the class the gates do not read.
_PROCEDURAL = re.compile(
    r"\b(?:appl\w+|fitted?|fits|comput\w+|calculat\w+|normalis\w+|normaliz\w+|filter\w+|"
    r"exclud\w+|includ\w+|select\w+|split|splits?|train\w+|test\w+|evaluat\w+|weight\w+|"
    r"scal\w+|shuffl\w+|permut\w+|residualis\w+|residualiz\w+|adjust\w+|correct\w+|"
    r"aggregat\w+|averag\w+|pooled?|clip\w+|threshold\w+|rank\w+|match\w+|assign\w+|"
    r"restrict\w+|held|holds?|retain\w+|drop\w+|remov\w+)\b", re.I)


def methods_paragraphs(listing) -> list:
    """Everything between the Methods heading and the next Heading1."""
    start = next(p.index for p in listing
                 if p.style == "Heading1" and p.text.strip().lower() == "methods")
    after = [p for p in listing if p.index > start]
    end = next((p.index for p in after if p.style == "Heading1"), 10 ** 9)
    return [p for p in listing if start < p.index < end]


def code_blob() -> str:
    """Every tracked source file under src/, scripts/ and configs/, concatenated once."""
    parts = []
    for d in CODE_DIRS:
        for f in sorted((ROOT / d).rglob("*")):
            if f.is_file() and f.suffix in CODE_SUFFIXES and "/archive/" not in str(f):
                try:
                    parts.append(f.read_text(errors="replace"))
                except OSError:
                    continue
                parts.append("\n" + f.name + "\n")
    return "\n".join(parts)


def identifiers(sentence: str) -> list[str]:
    """Tokens that name something the repository either has or does not.

    URLs are stripped first: a repository address splits into `portal.brain` and `map.org` under a
    dotted-path pattern, and those read as four unresolvable symbols that are really two links.
    """
    s = _URL.sub(" ", sentence)
    found = set()
    for rx in (_SNAKE, _CAMEL, _DOTTED, _FILE):
        found.update(rx.findall(s))
    found.update(m.group(1) for m in _TOOL_VERSION.finditer(s))
    return sorted(t for t in found if len(t) > 3 and not t.endswith("."))


def main() -> None:
    import docx_lib as L
    # The gate's OWN extraction, never a second one. Mine read "TabPFN-2.6" as the number -2.6 and
    # "TabPFN-3" as -3, and reported both as missing from a ledger that was never asked to hold
    # them. `_masked` blanks citations, years, versions and labels before any number is read.
    from checks import _NUMBER, _masked, _norm

    listing = L.Docx(DOCX).listing()
    paras = methods_paragraphs(listing)
    ledger = set(json.loads(LEDGER.read_text()))
    ledger = {_norm(str(k)) for k in ledger}
    blob = code_blob()
    print(f"Methods spans {len(paras)} paragraphs; code index is {len(blob)/1e6:.1f} MB "
          f"over {', '.join(CODE_DIRS)}")

    rows, section = [], None
    for p in paras:
        if p.style.startswith("Heading"):
            section = p.text.strip()
            continue
        if not p.prose.strip():
            continue
        for s in _SENT.split(p.prose.strip()):
            s = s.strip()
            if len(s) < 25:
                continue
            nums = [_norm(m.group(0)) for m in _NUMBER.finditer(_masked(s))]
            uncertified = [t for t in nums if t not in ledger]
            ids = identifiers(s)
            resolved = [t for t in ids if t in blob]
            rows.append({"section": section, "para": p.index, "sentence": s,
                         "numerals": nums, "numerals_not_in_the_ledger": uncertified,
                         "identifiers": ids, "identifiers_that_resolve": resolved,
                         "procedural": bool(_PROCEDURAL.search(s)),
                         "checked_by_something": bool(nums) or bool(resolved)})

    numeric = [r for r in rows if r["numerals"]]
    identified = [r for r in rows if r["identifiers_that_resolve"]]
    unresolved = [r for r in rows if r["identifiers"] and not r["identifiers_that_resolve"]]
    uncovered = [r for r in rows if r["procedural"] and not r["checked_by_something"]]
    print(f"\n  Methods sentences                                  {len(rows)}")
    print(f"  carrying a numeral, which the ledger holds         {len(numeric)}")
    print(f"  naming an identifier that resolves in the tree     {len(identified)}")
    print(f"  naming an identifier that does NOT resolve         {len(unresolved)}")
    print(f"  PROCEDURAL with neither, so nothing checks them    {len(uncovered)}")
    print(f"\n  a lower bound, because a sentence counts as checked on ANY numeral or ANY "
          f"resolving identifier")

    by_section: dict[str, int] = {}
    for r in uncovered:
        by_section[r["section"] or "(no heading)"] = by_section.get(r["section"] or "", 0) + 1
    print("\n  uncovered procedural sentences by Methods subsection:")
    for k, v in sorted(by_section.items(), key=lambda kv: -kv[1]):
        print(f"    {v:3d}  {k}")

    stray = sorted({t for r in unresolved for t in r["identifiers"]
                    if t not in blob})
    print(f"\n  identifiers named in the Methods that appear nowhere under "
          f"{'/, '.join(CODE_DIRS)}/: {len(stray)}")
    for t in stray[:15]:
        print(f"    {t}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Which Methods sentences make a claim about the code, and which of those any "
                    "gate in this repository actually checks.",
        "why": "the '~68 unverified tier-2/3 items' carried in CURRENT.md had no source on disk or "
               "in either session transcript; a number with no source is replaced by a producer, "
               "not by a sentence",
        "already_covered_elsewhere": "checks.check_numbers runs inside every save() and holds every "
                                     "prose number to number_ledger.json, 469 values from named "
                                     "artifacts, so number provenance is not the uncovered surface",
        "counts": {
            "methods_sentences": len(rows),
            "carrying_a_numeral": len(numeric),
            "naming_an_identifier_that_resolves": len(identified),
            "naming_an_identifier_that_does_not_resolve": len(unresolved),
            "procedural_and_unchecked": len(uncovered),
        },
        "the_count_is_a_lower_bound": "a sentence counts as checked on ANY numeral or ANY resolving "
                                      "identifier, so the unchecked figure understates the surface",
        "uncovered_by_subsection": by_section,
        "identifiers_that_resolve_nowhere": stray,
        "procedural_and_unchecked": [
            {"section": r["section"], "para": r["para"], "sentence": r["sentence"]}
            for r in uncovered],
        "sentences_with_an_unresolved_identifier": [
            {"section": r["section"], "para": r["para"], "sentence": r["sentence"],
             "identifiers": r["identifiers"]} for r in unresolved],
        "numerals_not_in_the_ledger": [
            {"section": r["section"], "para": r["para"],
             "numerals": r["numerals_not_in_the_ledger"], "sentence": r["sentence"]}
            for r in rows if r["numerals_not_in_the_ledger"]],
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
