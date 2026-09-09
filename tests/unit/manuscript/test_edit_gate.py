"""The shared dry-run gate, and the three defects its two copy-pasted ancestors had.

Every test below states the defect it fails on. The gate exists because the same block, copied
into each `apply_*.py`, acquired a different hole in each of two consecutive passes.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
edit_gate = importlib.import_module("edit_gate")


class FakeDoc:
    """Paragraph texts only. The gate's whole-document half never touches runs."""

    def __init__(self, texts):
        self.paras = list(texts)


def _text_of(p):
    return p


def test_a_swap_inside_one_paragraph_is_seen_although_the_count_does_not_move(monkeypatch):
    """The defect NEITHER ancestor could see.

    An edit that removes one STY-5 and introduces a different STY-5 into the same paragraph
    leaves the per-rule count at one. A gate comparing counts passes it in silence.
    """
    monkeypatch.setattr(edit_gate, "_text", _text_of)
    doc = FakeDoc([
        "The control is load-bearing rather than routine. The ordering held across every seed.",
    ])
    edits = [(0, "swap", "The control is load-bearing rather than routine.",
              "The control is load-bearing.")]
    after = edit_gate.rebuild(doc, edits)
    after[0] += " The result is a ranking rather than an importance."

    fb = edit_gate.findings({0: doc.paras[0]})
    fa = edit_gate.findings(after)
    assert sum(fb.values()) == sum(fa.values()) == 1, "a count gate sees no change here"
    assert list((fb - fa).elements()), "the removed finding must be named"
    assert list((fa - fb).elements()), "the introduced finding must be named"


def test_a_finding_the_edit_never_touched_is_not_reported_as_introduced(monkeypatch):
    """The FIRST ancestor's defect: keying on a context window.

    Editing text beside an untouched finding moved that finding's 38-character window, and the
    finding read as new. Keying on the sentence leaves it identical.
    """
    monkeypatch.setattr(edit_gate, "_text", _text_of)
    doc = FakeDoc([
        "That association is spread across the panel rather than concentrated. "
        "The lipid fraction carried markedly less: 576 of the metabolites are lipids.",
    ])
    edits = [(0, "colon", "The lipid fraction carried markedly less: 576 of the metabolites "
                          "are lipids.",
              "Of the metabolites 576 are lipids, so the lipid fraction carried less.")]
    fb = edit_gate.findings({0: doc.paras[0]})
    fa = edit_gate.findings(edit_gate.rebuild(doc, edits))
    assert not list((fa - fb).elements()), "the untouched STY-5 must not read as introduced"
    assert [k[1] for k in (fb - fa).elements()] == ["STY-4"], "only the colon goes"


def test_the_whole_document_is_compared_and_not_only_the_edited_paragraph(monkeypatch):
    """The SECOND ancestor's defect: a paragraph-scoped comparison.

    A count that moves for a reason outside the edited paragraph was invisible, so a rule change
    landing in the same turn read as a regression introduced by the edits.
    """
    monkeypatch.setattr(edit_gate, "_text", _text_of)
    doc = FakeDoc([
        "One result stands out: the neuronal split.",
        "The ordering is a ranking rather than an importance.",
    ])
    fb = edit_gate.findings({i: t for i, t in enumerate(doc.paras)})
    assert {k[0] for k in fb} == {0, 1}, "both paragraphs are in the baseline"
    edits = [(0, "colon", "One result stands out: the neuronal split.",
              "One result stands out, and it is the neuronal split.")]
    fa = edit_gate.findings(edit_gate.rebuild(doc, edits))
    assert [k[1] for k in (fb - fa).elements()] == ["STY-4"]
    assert not list((fa - fb).elements())
    assert any(k[0] == 1 for k in fa), "the untouched paragraph stays in the after set"


def test_rebuild_applies_every_edit_a_paragraph_carries(monkeypatch):
    """Four paragraphs in the last pass took more than one edit, so order and count both matter."""
    monkeypatch.setattr(edit_gate, "_text", _text_of)
    doc = FakeDoc(["alpha beta gamma delta"])
    edits = [(0, "one", "alpha", "ALPHA"), (0, "two", "gamma", "GAMMA")]
    assert edit_gate.rebuild(doc, edits)[0] == "ALPHA beta GAMMA delta"


def test_one_replacement_per_edit_so_a_repeated_span_cannot_be_swept_silently(monkeypatch):
    """`replace(..., 1)` is load-bearing: a span occurring twice is a refusal, not a sweep."""
    monkeypatch.setattr(edit_gate, "_text", _text_of)
    doc = FakeDoc(["the row and the row"])
    assert edit_gate.rebuild(doc, [(0, "x", "the row", "that row")])[0] == "that row and the row"
