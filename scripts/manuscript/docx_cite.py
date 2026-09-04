#!/usr/bin/env python
"""Cite a reference in the manuscript, storing it from Crossref if it is new.

    --cite 10.1126/science.add7046 --para 12 --after "the shared taxonomy"

STORING AND CITING ARE ONE OPERATION, and that is not a convenience. CIT-2 refuses a
reference the document does not cite, so a build that stores first and cites second has to
pass through a state the gate forbids: the first save is rejected and the store is stranded
in memory. Doing both in one call makes that state unreachable rather than documented.

Each argument to --cite is a DOI, or a tag already in the store. A DOI that is not stored is
fetched from Crossref and refused if it does not resolve, so a reference cannot be written
from memory. Several at one point go in one bracket, which is what Word's \\m does.

`references.ris` is EXPORTED from the store rather than maintained beside it, so the two
cannot describe different sets. What CIT-0/1/2 then catches is the case export cannot
prevent: a source added inside Word since the last export.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import citations                                                       # noqa: E402
from docx_lib import W, Docx, EditRefused                              # noqa: E402


def resolve(d: Docx, ref: str, tag: str | None) -> str:
    """The store tag for `ref`, fetching and storing the DOI when it is not there yet."""
    have = {r["Tag"]: r for r in citations.sources(d)}
    if ref in have:
        return ref
    by_doi = {r.get("DOI", "").lower(): r["Tag"] for r in have.values() if r.get("DOI")}
    if ref.lower() in by_doi:
        return by_doi[ref.lower()]
    if not ref.lower().startswith("10."):
        raise EditRefused(f"{ref!r} is neither a stored tag nor a DOI; stored tags are "
                          f"{', '.join(sorted(have)) or 'none yet'}")
    rec = citations.record_from_doi(ref, tag)
    citations.add_source(d, rec)
    print(f"[stored] {rec['Tag']}  {rec['Title'][:66]}  "
          f"{rec.get('JournalName', '')} {rec.get('Year', '')}", file=sys.stderr)
    return rec["Tag"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("docx", type=Path)
    ap.add_argument("--cite", help="comma-separated DOIs or stored tags to cite at one point")
    ap.add_argument("--para", type=int, help="paragraph index")
    ap.add_argument("--after", help="text the citation is inserted after")
    ap.add_argument("--batch", type=Path,
                    help="a whole section's citations, one per line, as "
                         "'para <tab> anchor text <tab> doi[,doi]'. Blank lines and lines "
                         "opening with # are ignored. All of them land in ONE save, so a "
                         "refusal anywhere leaves the document and the .ris untouched.")
    ap.add_argument("--tag", help="citation key for a single new DOI; defaults to author+year")
    ap.add_argument("--shown", help="cached field text; defaults to author-year")
    ap.add_argument("--list", action="store_true", help="print the stored records")
    ap.add_argument("--export-ris", action="store_true",
                    help="rewrite references.ris from the store and exit")
    ap.add_argument("--dry-run", action="store_true", help="check and report, never save")
    a = ap.parse_args()

    d = Docx(a.docx)
    ris = a.docx.parent / "references.ris"

    if a.list:
        for rec in citations.sources(d):
            who = ", ".join(last for last, _ in rec.get("authors", [])[:3]) or "?"
            print(f"{rec['Tag']:24s} {rec.get('Year', '????'):5s} {who:40.40s} "
                  f"{rec.get('DOI', '')}")
        return 0

    if a.export_ris and not a.cite:
        print(f"[ris] {citations.export_ris(d, ris)} record(s) -> {ris}", file=sys.stderr)
        return 0

    if a.batch:
        jobs = []
        for n, line in enumerate(a.batch.read_text().splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) != 3:
                ap.error(f"{a.batch}:{n} has {len(cols)} tab-separated fields, expected 3")
            jobs.append((int(cols[0]), cols[1], cols[2].strip()))
    elif a.cite:
        if a.para is None or not a.after:
            ap.error("--cite needs --para and --after")
        jobs = [(a.para, a.after, a.cite)]
    else:
        ap.error("nothing to do: pass --cite, --batch, --list or --export-ris")

    if a.tag and len(jobs) != 1:
        ap.error("--tag names one reference, so it cannot accompany a batch")
    shown = ""
    try:
        # Anchors inside one paragraph are taken left to right BY POSITION, because each
        # insertion splits the run it lands in and an anchor straddling an earlier split can
        # no longer be placed. Sorting on the anchor string instead orders them alphabetically,
        # which is the same set of insertions in an order that fails.
        def where(job):
            para, anchor, _ = job
            text = "".join(t.text or "" for t in d.paras[para].iter(W + "t"))
            return para, text.find(anchor)

        for para, anchor, refs in sorted(jobs, key=where):
            tags = [resolve(d, r.strip(), a.tag) for r in refs.split(",") if r.strip()]
            by_tag = {r["Tag"]: r for r in citations.sources(d)}
            shown = a.shown or "; ".join(
                citations.display_text(by_tag[t]).strip("()") for t in tags)
            citations.cite_after(d, para, anchor, tags, f"({shown})")
            if a.batch:
                print(f"[cite] p{para:<4d} ({shown})  after {anchor[-46:]!r}", file=sys.stderr)
    except EditRefused as e:
        print(f"[REFUSED] {e}", file=sys.stderr)
        return 2

    # The save reads references.ris to check the two are in step, so the export has to come
    # first. A refusal after it would leave the .ris describing a store that never landed, so
    # the previous text is restored on any failure and the pair moves together or not at all.
    was = ris.read_text(encoding="utf-8") if ris.exists() else ""
    citations.export_ris(d, ris)
    saved = False
    try:
        if not a.dry_run:
            d.save()
            saved = True
    except EditRefused as e:
        print(f"[REFUSED] {e}", file=sys.stderr)
    finally:
        if not saved:
            ris.write_text(was, encoding="utf-8")
    if not saved:
        if a.dry_run:
            print(f"[DRY RUN] {len(jobs)} citation(s) check out; nothing written",
                  file=sys.stderr)
            return 0
        return 2
    print(f"[SAVED] {len(jobs)} citation(s), {len(citations.sources(d))} record(s) in the "
          f"bibliography", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
