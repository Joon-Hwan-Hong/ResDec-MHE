"""Put the four corrupted citation fields back, moving no prose.

WHAT WAS WRONG. A Word citation is a field: an instruction and a cached result that Word
regenerates whenever a reader updates fields. `docx_lib.replace_span` wrote an edit's
replacement into the FIRST `w:t` the match touched, whichever element owned that node, so an
edit whose span began inside a citation's rendering pulled the new prose INTO the field, and an
edit whose span covered a whole citation moved its rendering out into the preceding run and left
the field empty. Measured on 2026-09-09, four of sixty-two fields in the master:

    paragraph   8   oneill2024   6 words past its rendering
    paragraph   8   liu2025      empty, its brackets orphaned in an ordinary run
    paragraph  73   kitani2024   78 words past its rendering, two whole sentences
    paragraph 112   love2014     8 words past its rendering

None of it shows in the extracted text, which is why every text-level check, the package
validator and the structural review all passed. It shows the moment anyone updates fields in
Word: the 78 words vanish, and the orphaned brackets are rendered a second time.

The cause is fixed at `docx_lib.replace_span`, which now narrows every write to the characters
that differ and refuses outright if any of them fall inside a field result. `checks.CIT-4`,
wired into `review` so that both `Docx.save` and the standalone `docx_guard` hook carry it,
refuses a document holding a field in either broken shape. This script repairs the four that are
already broken, which neither of those can do.

WHERE THE RENDERINGS COME FROM, AND THIS IS THE POINT. They are not reconstructed from the tag
and they are not guessed. `manuscript.pre-antemortem-20260909-114741.bak.docx` is the last
backup whose fields are all intact, verified at 0 of 62 by `analysis/manuscript-edit-rehearsal/
citation_field_overrun.py`, and every rendering here is read out of it by tag. The repair then
refuses unless the damaged result BEGINS with the rendering the backup carries, so a field whose
text disagrees with the backup stops the run instead of being overwritten.

TWO POST-CONDITIONS, both enforced rather than reported. Per paragraph, the extracted text is
character-identical before and after, asserted inside `Docx.repair_field_result`. Over the whole
document, the body text is compared character by character here, and the run stops before saving
if a single character moved.

RUN --dry-run first.
RUN: .venv/bin/python scripts/audit/repair_citation_field_results.py [--dry-run]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from checks import check_field_results  # noqa: E402
from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
CLEAN = ROOT / "docs/manuscript/manuscript.pre-antemortem-20260909-114741.bak.docx"


def renderings(path: Path) -> dict[str, str]:
    """Tag to cached result, from a document whose fields are all intact."""
    source = Docx(path)
    out = {}
    for _index, tag, text in source.citation_field_results():
        out.setdefault(tag, text)
    broken = check_field_results(source.citation_field_results())
    if broken:
        raise SystemExit(f"{path.name} is not a clean source: {len(broken)} field(s) already "
                         f"damaged there, so its renderings cannot be trusted")
    return out


def main(args) -> None:
    doc = Docx(DOC)
    damaged = [(i, tag, text) for i, tag, text in doc.citation_field_results()
               if check_field_results([(i, tag, text)])]
    print(f"  {len(doc.citation_field_results())} citation field(s), {len(damaged)} damaged")
    if not damaged:
        print("  nothing to repair")
        return

    known = renderings(CLEAN)
    print(f"  renderings read from {CLEAN.name}, {len(known)} tag(s), all intact there\n")

    bad = False
    for index, tag, text in damaged:
        want = known.get(tag)
        state = "EMPTY" if not text.strip() else f"{len(text)} chars"
        print(f"  [{index:4d}] {tag}")
        print(f"        now   {state}: {text[:88]!r}")
        print(f"        want  {want!r}")
        if want is None:
            print("        REFUSED: that tag carries no intact rendering in the clean backup")
            bad = True
        elif text.strip() and not text.startswith(want):
            print("        REFUSED: the damaged result does not begin with the clean rendering")
            bad = True
    if bad:
        raise SystemExit("\nnothing repaired")

    before_body = _text_of_every_paragraph(doc)
    for index, tag, _text_now in damaged:
        print(f"  [{index:4d}] {tag}: {doc.repair_field_result(index, tag, known[tag])}")

    after_body = _text_of_every_paragraph(doc)
    same = before_body == after_body
    print(f"\n  body text character-identical before and after: {same}")
    if not same:
        first = next(k for k, (a, b) in enumerate(zip(before_body, after_body)) if a != b)
        raise SystemExit(f"  the repair moved prose at paragraph {first}; nothing written")

    left = check_field_results(doc.citation_field_results())
    print(f"  fields still damaged in memory: {len(left)}")
    if left:
        for f in left:
            print(f"    {f}")
        raise SystemExit("\nnothing written")

    if args.dry_run:
        print("\n  dry run only, no document touched")
        return
    doc.save()
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


def _text_of_every_paragraph(doc) -> list[str]:
    return [_text(p) for p in doc.paras]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    main(ap.parse_args())
