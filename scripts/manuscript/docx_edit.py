#!/usr/bin/env python
"""Scoped, checked, single-paragraph edit of a .docx master.

The .docx is the master, so there is no rebuild behind a bad edit. Three
consequences are built in. The edit is scoped to ONE paragraph named by index.
The checks run on the tool's own output and REFUSE the save, so bad text never
lands rather than being caught afterwards. And a timestamped backup is written
before any overwrite.

Check scope is the edited paragraph by default. Checking the whole document on
every edit would block the first edit on violations that were already there, so
`--check-all` sweeps the document when you actually want that.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_lib import Docx, EditRefused, _prose_text, project_root      # noqa: E402
from checks import REFUSE, check_citations, check_numbers, check_style  # noqa: E402

ROOT = project_root(Path(__file__))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("docx", type=Path)
    ap.add_argument("--para", type=int, required=True)
    ap.add_argument("--find", required=True)
    ap.add_argument("--replace", required=True)
    ap.add_argument("--allow-restyle", action="store_true",
                    help="permit a match that spans runs of DIFFERENT formatting")
    ap.add_argument("--check-all", action="store_true",
                    help="run checks over the whole document, not just the edited paragraph")
    ap.add_argument("--numbers-scope", choices=("new", "para", "all"), default="para",
                    help="which numbers must trace to an artifact. 'para' (default) is the "
                         "directive's rule and forces the ledger to be built as you write. "
                         "'new' checks only the replacement text, for prose edits around numbers "
                         "already registered. 'all' sweeps the document.")
    ap.add_argument("--ledger", type=Path, default=ROOT / "docs/manuscript/number_ledger.json")
    ap.add_argument("--ris", type=Path, default=ROOT / "docs/manuscript/references.ris")
    ap.add_argument("--skip-citations", action="store_true",
                    help="only while the .ris is not yet ported into this repo")
    ap.add_argument("--dry-run", action="store_true", help="check and report, never save")
    a = ap.parse_args()

    d = Docx(a.docx)
    try:
        info = d.edit(a.para, a.find, a.replace, allow_restyle=a.allow_restyle)
    except EditRefused as e:
        print(f"[REFUSED] {e}", file=sys.stderr)
        return 2

    # `_prose_text`, not the raw runs: a citation field's cached rendering belongs to Word and
    # is regenerated on refresh, so reading it here reported the semicolon inside a
    # multi-source bracket under STY-3 on every edit to that paragraph.
    whole = "\n".join(x.prose for x in d.listing(prose_only=True))
    scope = whole if a.check_all else _prose_text(d.paras[a.para])

    num_scope = {"new": a.replace, "para": scope, "all": whole}[a.numbers_scope]
    findings = check_style(scope)
    findings += check_numbers(num_scope, a.ledger, ROOT)
    if not a.skip_citations:
        # `Docx.field_keys` resolves a Word CITATION tag through the bibliography store to the
        # DOI the .ris records. This module used to carry its own copy that returned the raw
        # tag, so the two answered differently about the same document.
        findings += check_citations(d.field_keys(), a.ris, d.bibliography().values())

    for f in findings:
        print(f, file=sys.stderr)
    refusals = [f for f in findings if f.severity == REFUSE]

    if refusals:
        print(f"\n[NOT SAVED] {len(refusals)} refusal(s); "
              f"{len(findings) - len(refusals)} warning(s). The file is untouched.", file=sys.stderr)
        return 1
    if a.dry_run:
        print(f"\n[DRY RUN] edit is clean ({info}); nothing written.", file=sys.stderr)
        return 0

    backup_then_save = d.save()
    print(f"\n[SAVED] {backup_then_save}  {info}  "
          f"{len(findings)} warning(s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
