#!/usr/bin/env python
"""One-time bulk import of a drafted section into the .docx master.

WHY A SEPARATE TOOL. `docx_edit.py` replaces a span inside a paragraph that already exists,
which is the right shape for every revision and the wrong shape for going from an empty
template to a full draft. Thirty-four scoped find-and-replace calls to insert thirty-four new
paragraphs is not a safer version of one insertion; it is the same insertion with thirty-four
chances to land in the wrong place.

So this runs ONCE per section, and everything after it goes through `docx_edit.py`. It is not
a build step and it does not make the Markdown a master: the staging file is deleted once its
paragraphs are in the document.

THE CHECKS ARE THE SAME ONES. Style and numbers are run over the whole body being inserted,
and a single refusal aborts before anything is written. The template's own placeholder text
carries numbers that trace to nothing, so the scaffold is excluded from the number check by
being removed in the same pass rather than by being exempted.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omml                                                           # noqa: E402
from checks import (REFUSE, check_math_numbers, check_numbers,        # noqa: E402
                    check_style)
from docx_lib import CHECKED_STYLES, Docx, EditRefused, W                              # noqa: E402

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
_STAGING_LABEL = re.compile(r"^R\d+\.\s*")
_EMPHASIS = re.compile(r"\*\*[^*]+\*\*|(?<![*\w])\*[^*\s][^*]*\*(?![*\w])|__[^_]+__")


def blocks(md: str, start_after: str) -> list[tuple[str, str]]:
    """(style, text) for each block of the staging file, after its header."""
    body = md.split(start_after, 1)[1] if start_after in md else md
    out = []
    for raw in re.split(r"\n\s*\n", body):
        b = raw.strip()
        if not b:
            continue
        if b.startswith(("`", "[")):
            # REFUSE rather than skip. A bracketed staging note used to be dropped silently,
            # and because one such note sat on the first line of a paragraph the whole
            # paragraph went with it: the section keeping R5's headline result imported
            # without the result, under a heading that still claimed it.
            raise ValueError(
                "the staging file carries a block that is a note rather than manuscript prose, "
                f"and importing would drop it silently:\n    {b[:160]}\n"
                "Remove the note, or move it out of the block it is attached to.")
        if b.startswith("> "):
            # A display equation. `BlockText` is the document's indented-block style, and
            # `CHECKED_STYLES` includes it, so every constant inside an equation still has to
            # trace to the ledger. PAR-1 and YAS-2 read `BodyText` only, which is what keeps a
            # one-line equation from being refused as a one-sentence paragraph.
            out.append(("equation", " ".join(b[2:].split())))
            continue
        if b.startswith("## "):
            # The staging file numbers its sections R1 to R7 so paragraphs can be referred to
            # while drafting. Those labels are scaffolding and do not belong in the manuscript.
            out.append(("Heading2", _STAGING_LABEL.sub("", b[3:].strip())))
        elif b.startswith("# "):
            out.append(("Heading1", b[2:].strip()))
        elif b.startswith("**") and b.endswith("**"):
            continue                                   # staging emphasis, not manuscript prose
        else:
            text = " ".join(b.split())
            # Emphasis in a .docx is a RUN PROPERTY, and `apply_typography` is what sets it.
            # Markdown asterisks therefore have no meaning here and land in the document as
            # literal characters, which is what happened: two Supplementary Table callouts
            # shipped reading "(**Supplementary Table 1**)", and the bold pass then failed to
            # match them because its pattern expects the callout to open the bracket.
            if _EMPHASIS.search(text):
                raise ValueError(
                    "the staging file marks emphasis with Markdown, which imports as literal "
                    f"asterisks and blocks the typography pass:\n    {_EMPHASIS.search(text).group(0)}"
                    f"\n    in: {text[:120]}\n"
                    "Write the callout plain, as (Supplementary Table 1); apply_typography.py "
                    "sets bold on figure callouts and italic on section references.")
            out.append(("BodyText", text))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docx", type=Path)
    ap.add_argument("--from-md", type=Path, required=True)
    ap.add_argument("--start-after", default="\n---\n",
                    help="text in the staging file after which the manuscript prose begins")
    ap.add_argument("--stop-at", default="## R6 note",
                    help="text in the staging file where the manuscript prose ends")
    ap.add_argument("--after-para", type=int, required=True,
                    help="insert after this paragraph index in the document")
    ap.add_argument("--drop-paras", type=str, default="",
                    help="comma-separated paragraph indices to delete AFTER inserting, so the "
                         "scaffold that donates each style survives until it has been cloned")
    ap.add_argument("--ledger", type=Path, default=ROOT / "docs/manuscript/number_ledger.json")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    md = a.from_md.read_text()
    if a.stop_at in md:
        md = md.split(a.stop_at)[0]
    items = blocks(md, a.start_after)
    if not items:
        print("[REFUSED] the staging file yielded no blocks", file=sys.stderr)
        return 2

    prose = "\n\n".join(t for s, t in items if s in CHECKED_STYLES)
    # An equation's numbers are held to NUM-3, which is narrower: a bare single digit is
    # notation and anything else has to trace to the ledger, so a reported constant cannot
    # ride into the document inside a fraction.
    math = "\n".join(omml.plain_text(t) for s, t in items if s == "equation")
    findings = (check_style(prose) + check_numbers(prose, a.ledger, ROOT)
                + check_math_numbers(math, a.ledger, ROOT))
    refusals = [f for f in findings if f.severity == REFUSE]
    for f in refusals:
        print(f, file=sys.stderr)
    if refusals:
        print(f"\n[NOT WRITTEN] {len(refusals)} refusal(s) across "
              f"{len(items)} block(s). The file is untouched.", file=sys.stderr)
        return 1

    warn = len(findings) - len(refusals)
    counts = {}
    for s, _ in items:
        counts[s] = counts.get(s, 0) + 1
    print(f"{len(items)} block(s): " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    print(f"{len(prose.split())} words of body prose, {warn} warning(s), 0 refusal(s)")

    if a.dry_run:
        for s, t in items[:4]:
            print(f"  [{s}] {t[:88]}")
        print("\n[DRY RUN] nothing written")
        return 0

    d = Docx(a.docx)
    before = len(d.paras)
    at = a.after_para
    try:
        for style, text in items:
            at = (d.add_equation(text, after=at) if style == "equation"
                  else d.add_paragraph(style, text, after=at))
    except EditRefused as e:
        print(f"[REFUSED] {e}", file=sys.stderr)
        return 2

    if a.drop_paras:
        # Deleting by descending index keeps every earlier index valid, which is the whole
        # reason the scaffold is removed after the clone rather than before it.
        for i in sorted((int(x) for x in a.drop_paras.split(",")), reverse=True):
            p = d.paras[i]
            p.getparent().remove(p)
        d.paras = list(d.doc.iter(W + "p"))

    path = d.save()
    print(f"\n[SAVED] {path}  {before} -> {len(d.paras)} paragraphs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
