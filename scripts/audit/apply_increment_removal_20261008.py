"""Preview or apply the removal of the encoder-increment sentence through the guarded native composer.

The composer preserves citation fields, equations, hyperlinks, front matter and the source
library, refuses removal of any existing citation, and applies only an independently reviewed
candidate whose bytes match the current spec assembly. This entrypoint fits nothing.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/audit"))
import apply_six_figure_revision_20261006 as native_revision  # noqa: E402

BASELINE = "273eebe267f6e4784d3cf6437afbb491e738aceeee48a06467b9ae53d339a041"
RIS_BASELINE = "ed3d0e90a0886b53158e2817d90e2eeea202b50f305e703436f5efda596f1a52"
WORK = ROOT / ".scratchpad/revision_20261008/increment/native"


def main():
    native_revision.BASELINE = BASELINE
    native_revision.RIS_BASELINE = RIS_BASELINE
    native_revision.WORK = WORK
    native_revision.MASTER = ROOT / "docs/manuscript/manuscript.docx"
    ris = ROOT / "docs/manuscript/references.ris"
    if hashlib.sha256(ris.read_bytes()).hexdigest() != RIS_BASELINE:
        raise ValueError("Author RIS changed; reground before applying")
    native_revision.main()


if __name__ == "__main__":
    main()
