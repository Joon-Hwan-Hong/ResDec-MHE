"""Do the LIVING documents agree with each other, and with the artifacts, on every headline number?

WHY THIS EXISTS. The provenance index now verifies claim-to-artifact (`verify_provenance_index.py`).
That is one of the two ways a number goes wrong here. The other is that a number is corrected in one
document and left standing in another: this project has hit that four times, most recently when the H2
chance probability was corrected to 0.00370 in the control doc while other files still said 0.00364.

**WHAT IT CHECKS.** For each headline value, whether every LIVING document that mentions the quantity
carries the current figure and none carries a superseded one. Living means the control doc, the
provenance index and the live block of the handoff. **MASTER-INFO and the decision log are append-only
by design**: a superseded number stays in the entry that first recorded it, and the correction is a
later entry. Scanning those for old values would report the archive working correctly as a fault, so
they are excluded and that exclusion is the point rather than a gap.

**A SUPERSEDED value is named explicitly rather than inferred.** A checker that guesses which of two
numbers is current cannot be trusted to say the other one is wrong.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
CONTROL = ROOT / "docs/results/2026-08-19-state-of-the-evidence.md"
PROV = ROOT / "docs/results/2026-08-24-results-provenance-index.md"
HANDOFF = ROOT / "docs/handoffs/CURRENT.md"
OUT = ROOT / "outputs/canonical/headline_agreement.json"

# (label, current value as printed, superseded values that must NOT appear, headline)
CLAIMS = [
    ("oracle-epoch ceiling",      ["0.4550"], ["0.4436"],           "H1"),
    ("nested deployable R2",      ["0.4266"], [],                    "H1"),
    ("nested fold-mean",          ["0.4215"], [],                    "H1"),
    ("TabPFN reference",          ["0.4189"], [],                    "H1"),
    ("SEA-AD transfer, base",     ["0.441"],  [],                    "H1"),
    ("SEA-AD transfer, full",     ["0.460"],  [],                    "H1"),
    ("H2 chance probability",     ["0.0037", "0.00370"], ["0.00364"], "H2"),
    ("LOCO floor, 16-present",    ["0.2647"], [],                    "H2"),
    ("retraining agreement",      ["0.3415"], [],                    "H2"),
    ("donor bootstrap",           ["0.5735"], [],                    "H2"),
    ("clinical AUC",              ["0.6415"], [],                    "H3"),
    ("attribution coupling, dm",  ["0.6402"], ["0.9538"],            "H3"),
]


# A document that corrects a number MUST contain the old one: "X was wrong, it is now Y" is the
# correct way to retract, and flagging it would push writers toward deleting the history instead.
RETRACTED = re.compile(
    r"~~|\bwas\b|\bpreviously\b|\bretract|\bcorrect|\bsupersede|\bdead\b|\bCLOSED\b|"
    r"\bno artifact\b|\bstale\b|\bbehind\b|\bnot reproduce", re.IGNORECASE)
SENT_END = re.compile(r"(?<=[.!?])\s+|\n\n")


def _sentence_around(text: str, start: int, end: int) -> str:
    """The clause the match sits in.

    A fixed character window is WRONG here and a mutation probe proved it: two occurrences a hundred
    characters apart share a window, so one retraction sentence whitelists a bare value planted beside
    it. A retraction applies to the number in its own clause, not to its neighbours.
    """
    lo = 0
    for m in SENT_END.finditer(text, 0, start):
        lo = m.end()
    m = SENT_END.search(text, end)
    hi = m.start() if m else len(text)
    return text[lo:hi]


def is_bare(text: str, value: str) -> bool:
    """True where the superseded value appears in a clause with NO retraction language."""
    for m in re.finditer(re.escape(value), text):
        if not RETRACTED.search(_sentence_around(text, m.start(), m.end())):
            return True
    return False


def live_handoff(text: str) -> str:
    """Only the newest checkpoint block. Older blocks record what was believed then."""
    lines = text.splitlines()
    marks = [i for i, l in enumerate(lines) if re.search(r"LATEST-\d+", l)]
    if len(marks) < 2:
        return text
    return "\n".join(lines[marks[0]:marks[1]])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true",
                    help="exit nonzero if any superseded value survives in a living document")
    args = ap.parse_args()

    docs = {"control doc": CONTROL.read_text(),
            "provenance index": PROV.read_text(),
            "handoff (live block)": live_handoff(HANDOFF.read_text())}

    rows, stale = [], []
    print(f"{'claim':<28}{'headline':<10}{'current in':<40}")
    for label, current, superseded, hl in CLAIMS:
        has = [d for d, t in docs.items() if any(c in t for c in current)]
        # only a BARE occurrence is a fault; one inside a retraction is the archive working
        bad = [f"{d}:{s}" for d, t in docs.items() for s in superseded if is_bare(t, s)]
        noted = [f"{d}:{s}" for d, t in docs.items() for s in superseded
                 if s in t and not is_bare(t, s)]
        stale += [(label, b) for b in bad]
        rows.append({"claim": label, "headline": hl, "current": current,
                     "superseded": superseded, "current_in": has, "superseded_bare_in": bad,
                     "superseded_inside_a_retraction": noted})
        mark = ', '.join(bad) if bad else (f"(retracted in {len(noted)})" if noted else "-")
        print(f"{label:<28}{hl:<10}{', '.join(has) or '(nowhere)':<38}{mark}")

    print()
    for hl in ("H1", "H2", "H3"):
        n = [r for r in rows if r["headline"] == hl]
        cited = [r for r in n if r["current_in"]]
        print(f"  {hl}: {len(cited)} of {len(n)} headline numbers appear in at least one living doc")
    if stale:
        print(f"\nSUPERSEDED VALUES SURVIVING IN LIVING DOCS ({len(stale)}):")
        for label, where in stale:
            print(f"   {label}: {where}")
    else:
        print("\nNo superseded value survives in any living document.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"claims": rows, "stale": stale,
                               "living_docs": list(docs),
                               "excluded": ["docs/MASTER-INFO.md",
                                            "docs/handoffs/whole-model-goal-decisions.md"],
                               "exclusion_reason": (
                                   "append-only by design: a superseded number stays in the entry "
                                   "that recorded it and the correction is a later entry, so "
                                   "scanning them would report the archive working as a fault")},
                              indent=2))
    print(f"wrote {OUT}")
    return 1 if (stale and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
