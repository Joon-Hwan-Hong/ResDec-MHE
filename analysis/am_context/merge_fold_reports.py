"""Assemble one arm report from the per-fold part reports the parallel driver writes.

THE MERGE IS CHECKED RATHER THAN CONCATENATED. Each part carries the whole arm's settings alongside
its one fold row, so the parts of one arm must agree on every setting; a part built with a different
k, a different signature file or a different design would otherwise disappear into a report that
reads as one arm. The fields that legitimately differ per part are the fold row itself and the
elapsed time, and those are the only two treated as such.

Usage: ./py analysis/am_context/merge_fold_reports.py parts_k150
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS = ROOT / "analysis/am_context" / (sys.argv[1] if len(sys.argv) > 1 else "parts")

VARIES = {"folds", "elapsed_min"}

by_arm: dict[str, list[Path]] = {}
for path in sorted(PARTS.glob("*_fold*.json")):
    by_arm.setdefault(path.name.rsplit("_fold", 1)[0], []).append(path)

if not by_arm:
    raise SystemExit(f"no part reports under {PARTS}")

for arm, paths in by_arm.items():
    payloads = [json.loads(p.read_text()) for p in paths]
    shared = {k: v for k, v in payloads[0].items() if k not in VARIES}
    for p, payload in zip(paths, payloads):
        differing = [
            k for k, v in payload.items() if k not in VARIES and shared.get(k) != v
        ]
        if differing:
            raise SystemExit(
                f"{p} disagrees with {paths[0]} on {differing}; parts of one arm must share every "
                "setting or the merged report describes an arm that was never run."
            )
    rows = sorted((r for payload in payloads for r in payload["folds"]), key=lambda r: r["fold"])
    folds = [r["fold"] for r in rows]
    if len(set(folds)) != len(folds):
        raise SystemExit(f"{arm}: fold {folds} appears twice across the parts")
    out = ROOT / "outputs/canonical" / f"{Path(rows[0]['path']).parents[1].name}.json"
    out.write_text(json.dumps({
        **shared,
        "folds": rows,
        "elapsed_min": round(sum(p["elapsed_min"] for p in payloads), 2),
        "elapsed_note": "the sum over the per-fold processes, which ran in parallel, so it is the "
                        "CPU cost of the arm and not its wall clock",
        "merged_from": [str(p.relative_to(ROOT)) for p in paths],
    }, indent=1) + "\n")
    print(f"{arm:<26s} folds {folds} -> {out.relative_to(ROOT)}")
