"""Apply the reviewed separate MEC/LEC labels using the existing guarded Word route.

Only Figure 1 media and its caption change. The reusable apply procedure checks
fresh anchors, preview, candidate identity, exact native preservation and backup.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts/audit/apply_figure1_cohort_order_20261007.py"
WORK = ROOT / ".scratchpad/figure1_distinct_entorhinal_20261007/native"


def main():
    spec = importlib.util.spec_from_file_location("guarded_figure1_apply", SOURCE)
    library = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(library)
    library.BASE = "2f2d5bc76bc0603a35e47414e261194b34c7f517e30817a25555370bfe88b560"
    library.WORK = WORK
    library.CAPTION = WORK.parent / "reviewed_caption.json"
    library.main()


if __name__ == "__main__":
    main()
