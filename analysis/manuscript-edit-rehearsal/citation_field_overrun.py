"""Report citation fields whose cached result is not their rendering, for any .docx.

THIS DELEGATES TO `checks.check_field_results` AND DEFINES NOTHING OF ITS OWN. It began as a
standalone probe with its own pattern, which is a second copy of a rule, and this project has
paid for a duplicated rule often enough that the probe was rewritten to call the real one the
moment the real one existed. What this adds over the save-time gate is that it runs on an
ARBITRARY file: a backup, an archive copy, a rehearsal, none of which any gate reads.

The damage it finds is described at `docx_lib.field_result_nodes` and `checks.check_field_results`.

RUN: .venv/bin/python analysis/manuscript-edit-rehearsal/citation_field_overrun.py [docx ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from checks import check_field_results  # noqa: E402
from docx_lib import Docx  # noqa: E402


def scan(path: Path) -> int:
    try:
        results = Docx(path).citation_field_results()
    except Exception as e:                                        # noqa: BLE001
        print(f"{path.name}: unreadable ({e})")
        return 0
    found = check_field_results(results)
    print(f"{path.name}: {len(results)} citation field(s), {len(found)} damaged")
    for f in found:
        print(f"  {f}")
    return len(found)


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]] or [ROOT / "docs/manuscript/manuscript.docx"]
    raise SystemExit(1 if sum(scan(a) for a in args) else 0)
