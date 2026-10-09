"""Apply the round-6 citation actions of the 9 October review cycle to the Word master.

Reads docs/reviews/review_20261008_round3/checked_citations6.json: new sources are fetched from
Crossref and stored (citations.record_from_doi, the docx_cite path), retags rewrite an existing field
(Docx.retag_citation), insertions add a field after a unique anchor (citations.cite_after). Cached
results are numeric placeholders; Word regenerates numbering and the bibliography on open because
w:updateFields is set. references.ris is re-exported from the store. --dry-run saves a scratch copy
through the same gate; --apply saves the master (backup kept).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
import citations  # noqa: E402
from docx_lib import W, Docx, _text  # noqa: E402

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASELINE = "12ce0670cd7236227b6a8da336b5790e19877e9a2c2f00b893cbc5b8d851dbb8"
ACTIONS = ROOT / ".scratchpad/metareview_20261008/round6/citations6_working.json"
SCRATCH = ROOT / ".scratchpad/metareview_20261008/round6/citations"


def field_text(doc: Docx, para: int, tags: list[str]) -> str:
    for sdt in doc.paras[para].iter(W + "sdt"):
        instr = " ".join("".join(x.text or "" for x in sdt.iter(W + "instrText")).split())
        words = instr.split()
        found = [words[1]] + [words[k + 1] for k in range(2, len(words) - 1) if words[k] == "\\m"]
        if found == tags:
            return "".join(t.text or "" for t in sdt.iter(W + "t"))
    raise SystemExit(f"[{para}] no field cites {tags}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(MASTER.read_bytes()).hexdigest() != BASELINE:
        raise SystemExit("Master differs from the round-6 baseline")
    doc = Docx(MASTER)
    actions = json.loads(ACTIONS.read_text())["citations"]
    have = {r["Tag"] for r in citations.sources(doc)}
    for action in actions:
        for source in action["new_sources"]:
            if source["tag"] not in have:
                citations.add_source(doc, citations.record_from_doi(source["doi"], source["tag"]))
                have.add(source["tag"])
                print(f"[stored] {source['tag']} {source['doi']}")
    placeholder = len(have) + 1
    for action in actions:
        para = action["paragraph"]
        if action["action"] == "retag":
            shown = field_text(doc, para, action["old_tags"])
            doc.retag_citation(para, action["old_tags"], action["tags"], shown)
            print(f"[retag] [{para}] {action['old_tags']} -> {action['tags']}")
        else:
            citations.cite_after(doc, para, action["anchor"], action["tags"], f"[{placeholder}]")
            print(f"[cite]  [{para}] {action['tags']} after {action['anchor'][-40:]!r}")
    ris = MASTER.parent / "references.ris"
    if args.apply:
        citations.export_ris(doc, ris)
        print("saved", doc.save())
    else:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        (SCRATCH / "number_ledger.json").write_bytes((MASTER.parent / "number_ledger.json").read_bytes())
        citations.export_ris(doc, SCRATCH / "references.ris")
        print("dry run saved", doc.save(SCRATCH / "manuscript.docx"))


if __name__ == "__main__":
    main()
