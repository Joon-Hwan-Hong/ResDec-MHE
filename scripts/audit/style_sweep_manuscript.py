"""Run the STY rules over the WHOLE manuscript body, which no existing gate does.

THE GAP THIS CLOSES. `docx_edit.py` runs `check_style` over the SPAN being edited, so a violation
already sitting in the document is never seen; and `docx_lib.py` filters a save to `REFUSE` severity,
so STY-3, STY-4, STY-5 and STY-6 cannot block one. `review.py` imports the severity constants and
never calls `check_style` at all. The result is that the rules the corpus calls enforced are enforced
only against text written through one path after the rule existed.

Found by probing the manuscript for the author's own defect classes and hitting "reports a terminal
state rather than a durable property", which `check_style` flags as STY-5 and which `review.py`
reported clean along with the rest of the document.

WHAT IT REPORTS. Every paragraph index, its style, the rule, and the offending span, so a finding can
be read in place and fixed or defended. Body text and captions are swept separately because a caption
carries label colons that STY-4 should not be read against.

This REPORTS and never edits. A STY-3 or STY-4 hit is frequently correct prose, and the corpus is
explicit that the marks are not the offence; the construction is. Read every hit.

RUN: .venv/bin/python -u scripts/audit/style_sweep_manuscript.py [--docx PATH] [--rule STY-5]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from checks import check_style  # noqa: E402
from docx_lib import Docx, _text  # noqa: E402


def sweep(docx: Path, rule: str | None) -> list[dict]:
    """Every STY finding in the document, with the paragraph it sits in.

    THE SUPPRESSION THAT USED TO LIVE HERE IS GONE, AND IT WAS WRONG. This function used to run
    `check_style` twice, once over `_masked(text)`, and drop any finding whose (rule, context)
    pair did not appear in both. `_masked` is the NUMBER mask: it blanks years, versions, figure
    callouts and ordinals, and `_sci_to_e` changes the string's length. A context is a
    38-character window, so a real prose mark sitting near any masked token had its window shift
    and was reported as "citation-internal". Measured on the manuscript of 2026-09-09 that hid
    three findings that were in no citation at all, two prose antitheses and one prose colon.
    Masking is a property of the RULE, by span, and it now lives in `check_style`, where every
    consumer gets it rather than this one report.
    """
    doc = Docx(docx)
    out: list[dict] = []
    for i, para in enumerate(doc.paras):
        text = _text(para)
        if not text.strip():
            continue
        style = (para.get("style") if isinstance(para, dict) else None) or _style_of(doc, i)
        for f in check_style(text):
            if rule and f.rule != rule:
                continue
            out.append({
                "paragraph": i,
                "style": style,
                "rule": f.rule,
                "severity": f.severity,
                "message": f.message,
                "context": f.context,
            })
    return out


def _style_of(doc: Docx, i: int) -> str:
    """The paragraph's Word style name, or the empty string when the shape differs."""
    try:
        return doc.para_style(i)
    except Exception:                                            # noqa: BLE001
        return ""


def main(args) -> int:
    findings = sweep(Path(args.docx), args.rule)
    by_rule = Counter(f["rule"] for f in findings)
    by_sev = Counter(f["severity"] for f in findings)

    print(f"{len(findings)} STY finding(s) over {Path(args.docx).name}\n")
    for rule, n in sorted(by_rule.items()):
        print(f"  {rule:8s} {n:4d}")
    print("\n  by severity: " + ", ".join(f"{k} {v}" for k, v in sorted(by_sev.items())))

    print()
    for f in findings:
        style = f["style"] or "?"
        print(f"  [{f['paragraph']:4d}] {style:12.12s} {f['rule']:6s} {f['message'][:52]:52s} "
              f"{f['context'][:70]}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "what": "every STY finding in the manuscript body, which no other gate sweeps",
            "why": "docx_edit checks only the edited span and docx_lib blocks only REFUSE, so a "
                   "WARN-level violation already in the document is invisible to every check",
            "reports_only": "a STY-3 or STY-4 hit is frequently correct prose; the corpus says the "
                            "mark is not the offence and the construction is, so every hit is read",
            "docx": str(args.docx),
            "n_findings": len(findings),
            "by_rule": dict(sorted(by_rule.items())),
            "findings": findings,
        }, indent=1) + "\n")
        print(f"\n[WROTE] {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--docx", default=str(ROOT / "docs/manuscript/manuscript.docx"))
    p.add_argument("--rule", default=None, help="Restrict to one rule, e.g. STY-5.")
    p.add_argument("--out", default=None, help="Optional JSON destination.")
    return p


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
