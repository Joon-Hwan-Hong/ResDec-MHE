"""Write the prose specification for the 8 October revision from the current master.

Paragraph text is read with native citation fields replaced by their composer tokens,
then each edit is either a whole-paragraph rewrite or an exact replacement that must
match once. The output feeds the guarded native composer; this script edits nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, W  # noqa: E402

MASTER = ROOT / "docs/manuscript/manuscript.docx"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def tokenized(paragraph, index):
    out, count = [], 0

    def walk(node):
        nonlocal count
        for child in node:
            if child.tag == W + "sdt":
                if child.find(W + "sdtPr/" + W + "citation") is None:
                    raise ValueError(f"Non-citation control in paragraph {index}")
                out.append(f"{{{{CIT:{index}:{count}}}}}")
                count += 1
            elif child.tag == W + "r":
                out.append("".join(t.text or "" for t in child.iter(W + "t")))
            elif child.tag in (M + "oMath", M + "oMathPara", W + "hyperlink"):
                raise ValueError(f"Protected native content in paragraph {index}")
            elif child.tag != W + "pPr":
                walk(child)

    walk(paragraph)
    return "".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edits", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    edits = json.loads(args.edits.read_text())
    doc = Docx(MASTER)
    revisions, report = {}, []
    for key, entry in edits["paragraphs"].items():
        index = int(key)
        current = tokenized(doc.paras[index], index)
        if "anchor" in entry and not current.startswith(entry["anchor"]):
            raise SystemExit(f"[{index}] anchor differs: {current[:80]!r}")
        if "text" in entry:
            new = entry["text"]
        else:
            new = current
            for old, replacement in entry["replace"]:
                if new.count(old) != 1:
                    raise SystemExit(f"[{index}] span matches {new.count(old)} times: {old[:70]!r}")
                new = new.replace(old, replacement)
        old_tokens = sorted(t for t in current.split("{{")[1:])
        new_tokens = sorted(t for t in new.split("{{")[1:])
        if [t.split("}}")[0] for t in old_tokens] != [t.split("}}")[0] for t in new_tokens] \
                and not entry.get("moves_citations"):
            raise SystemExit(f"[{index}] citation tokens changed without moves_citations")
        revisions[str(index)] = new
        report.append((index, len(current.split()), len(new.split())))
    spec = {
        "baseline_sha256": hashlib.sha256(MASTER.read_bytes()).hexdigest(),
        "revisions": revisions,
        "insertions": edits.get("insertions", []),
        "deletions": edits.get("deletions", []),
        "moves": edits.get("moves", []),
        "expected_anchors": [
            {"index": int(k), "text_sha256": hashlib.sha256(
                "".join(t.text or "" for t in doc.paras[int(k)].iter(W + "t")).encode()).hexdigest()}
            for k in edits["paragraphs"]
        ],
        "ready": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    for index, before, after in report:
        print(f"[{index:4d}] words {before} -> {after}")


if __name__ == "__main__":
    main()
