"""Preview/apply the approved source-bound reader revision through the native gate.

Uses the established citation/equation-preserving composer with the current
incoming master, not its historical command-line baseline. Applying requires the
independently reviewed candidate file and exact candidate hash.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/audit"))
import apply_six_figure_revision_20261006 as native_revision

BASELINE = "da7203be4886dc7cf0aabfc3b221f2b41e120317fe029c1672c97901fa7a12a7"
RIS_BASELINE = "ed3d0e90a0886b53158e2817d90e2eeea202b50f305e703436f5efda596f1a52"
WORK = ROOT / ".scratchpad/reader_revision_20261007/native"


def main():
    native_revision.BASELINE = BASELINE
    native_revision.RIS_BASELINE = RIS_BASELINE
    native_revision.WORK = WORK
    native_revision.MASTER = ROOT / "docs/manuscript/manuscript.docx"
    if hashlib.sha256((ROOT / "docs/manuscript/references.ris").read_bytes()).hexdigest() != RIS_BASELINE:
        raise ValueError("Author RIS changed; reground before applying")
    native_revision.main()


if __name__ == "__main__":
    main()
