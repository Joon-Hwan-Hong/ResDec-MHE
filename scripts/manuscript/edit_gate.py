"""The dry-run gate every `apply_*.py` shares, because copying it has failed twice.

WHY THIS IS A MODULE AND NOT A BLOCK IN EACH SCRIPT. Each apply script used to carry its own
gate, and the same gate acquired a different defect in each of two consecutive passes.

  2026-09-09, first pass. The gate compared findings by (rule, context). A context is a
  38-character window, so an edit that changed neighbouring text moved the window of a finding
  it never touched and that finding read as INTRODUCED. It false-alarmed on a pre-existing STY-5.

  2026-09-09, second pass. The gate compared counts per rule, which fixed that, but only within
  the edited paragraph. A whole-document count could therefore move for a reason no per-edit
  line explained, and it did: the document read 24 findings before and 25 after, while the edits
  had introduced nothing at all and the move came entirely from a rule fix landing in the same
  turn. Reading that as a regression cost a round trip.

THE THIRD DEFECT NEITHER VERSION COULD SEE, and the reason this keys on sentences. An edit that
removes one STY-5 from a paragraph and introduces a different STY-5 into the same paragraph
leaves the per-rule count unchanged. A count gate passes it silently. `test_edit_gate.py` holds
that case.

SO THE CONTRACT HERE IS: compare the whole document, before against after, keyed on the SENTENCE
a finding sits in, which survives an edit elsewhere in the paragraph and carries no character
window. Report removed and introduced separately, and never report a bare count move.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from checks import check_numbers, check_style
from docx_lib import _text, spanned_runs

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def rebuild(doc, edits) -> dict[int, str]:
    """Every paragraph's text after all `edits`, applied in order, in memory."""
    out = {i: _text(p) for i, p in enumerate(doc.paras)}
    for edit in edits:
        index, _, old, new = edit[:4]
        out[index] = out[index].replace(old, new, 1)
    return out


def _key(index: int, finding, text: str) -> tuple:
    """A finding's identity: where it is, which rule, and the sentence carrying it.

    Deliberately not the context window. Two findings of one rule in one sentence collapse to
    one key, which is why the caller compares multisets rather than sets.
    """
    frag = finding.context.strip(". ")
    probe = frag[8:40]
    sentence = next((s for s in _SENT.split(text) if probe and probe in s), frag)
    return index, finding.rule, re.sub(r"\s+", " ", sentence).strip()[:110]


def findings(texts: dict[int, str]) -> Counter:
    return Counter(_key(i, f, t) for i, t in texts.items() if t.strip()
                   for f in check_style(t))


def preview(doc, edits, ledger: Path, root: Path) -> bool:
    """Print the gate and return True when every edit is safe to apply.

    Checks, per edit: the span matches exactly once in the paragraph named, and it sits in one
    run format unless the edit is a pure deletion. Then, over the WHOLE document: which findings
    the edits remove and which they introduce, and whether any number lost its source.
    """
    ok = True
    for edit in edits:
        index, label, old, new = edit[:4]
        deletion = bool(len(edit) > 4 and edit[4])
        whole = _text(doc.paras[index])
        here = whole.count(old)
        # `new` is passed so the report names the formats the WRITE crosses, which is what
        # `replace_span` narrows to. Without it the gate reported a restyle for a citation an
        # edit merely quotes as context and never changes.
        nodes, sigs = (spanned_runs(doc.paras[index], old, new) if here == 1 else ([], set()))
        print(f"  [{index:4d}] {label}")
        print(f"        matches {here} in paragraph {index}, {len(nodes)} node(s), "
              f"{len(sigs)} run format(s)"
              f"{', pure deletion so a restyle is moot' if deletion else ''}")
        print(f"        -  {old.strip()[:100]}")
        print(f"        +  {new.strip()[:100] or '(deleted)'}")
        if here != 1:
            print(f"          REFUSED: the span must match exactly once in paragraph {index}")
            ok = False
        if len(sigs) > 1 and not deletion:
            print("          REFUSED: the span crosses run formats and is not a deletion")
            ok = False

    before = {i: _text(p) for i, p in enumerate(doc.paras)}
    after = rebuild(doc, edits)
    fb, fa = findings(before), findings(after)
    removed, introduced = list((fb - fa).elements()), list((fa - fb).elements())
    print(f"\n  whole document, same rule both sides: {sum(fb.values())} finding(s) before, "
          f"{sum(fa.values())} after")
    print(f"    by rule before {dict(sorted(Counter(r for _, r, _ in fb).items()))}")
    print(f"    by rule after  {dict(sorted(Counter(r for _, r, _ in fa).items()))}")
    print(f"\n  REMOVED by these edits: {len(removed)}")
    for i, rule, sent in removed:
        print(f"    [{i:4d}] {rule}  {sent}")
    print(f"  INTRODUCED by these edits: {len(introduced)}")
    for i, rule, sent in introduced:
        print(f"    [{i:4d}] {rule}  {sent}")

    # Numbers are protected under AGT-03, so a rebuilt paragraph is checked whole rather than
    # per span: a number left standing beside edited words is still a number this edit is
    # responsible for.
    for i, text in after.items():
        was = {str(f) for f in check_numbers(before[i], ledger, root)}
        for f in check_numbers(text, ledger, root):
            if str(f) not in was:
                print(f"    [{i:4d}] NUMBER {f}")
                ok = False
    return ok
