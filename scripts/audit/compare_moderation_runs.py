"""Compare two moderation runs by PARSED CONTENT, never by bytes.

Bytes conflate the data with float repr, key order and whitespace, and this repo
has already paid for that once. So: parse both CSVs, align them on their key
columns, and report per-column agreement plus the largest absolute disagreement.
The provenance JSONs are compared as parsed dicts, key by key, and the report says
exactly which keys moved.

The script prints a verdict and returns non-zero when `--expect same` is given and
the values disagree. `--expect differ` inverts it, which is how the comparator is
itself checked: a comparator that cannot see a real change is not evidence of
anything when it reports no change.

RUN:
    .venv/bin/python scripts/audit/compare_moderation_runs.py \\
        --a <dir_a> --b <dir_b> --method gcm_independence --expect same
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

_KEYS = ["cell_type", "gene"]


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    keys = [k for k in _KEYS if k in df.columns]
    return df.sort_values(keys).reset_index(drop=True), keys


def _compare_csv(a_path: Path, b_path: Path) -> tuple[bool, list[str]]:
    lines: list[str] = []
    if not a_path.is_file() or not b_path.is_file():
        return False, [f"  MISSING: {a_path if not a_path.is_file() else b_path}"]
    a, keys = _load(a_path)
    b, _ = _load(b_path)
    lines.append(f"  rows {len(a)} vs {len(b)}; columns {a.shape[1]} vs {b.shape[1]}")
    if list(a.columns) != list(b.columns):
        only_a = [c for c in a.columns if c not in b.columns]
        only_b = [c for c in b.columns if c not in a.columns]
        lines.append(f"  COLUMN SET DIFFERS: only in A {only_a}; only in B {only_b}")
        return False, lines
    if len(a) != len(b):
        lines.append("  ROW COUNT DIFFERS")
        return False, lines
    for k in keys:
        if not (a[k].astype(str) == b[k].astype(str)).all():
            lines.append(f"  KEY COLUMN '{k}' DIFFERS")
            return False, lines

    same = True
    for col in a.columns:
        if col in keys:
            continue
        va, vb = a[col], b[col]
        if not np.issubdtype(va.dtype, np.number) or not np.issubdtype(
            vb.dtype, np.number
        ):
            eq = (va.astype(str) == vb.astype(str)).all()
            lines.append(f"  {col:28s} non-numeric, identical={bool(eq)}")
            same &= bool(eq)
            continue
        xa = va.to_numpy(dtype=float)
        xb = vb.to_numpy(dtype=float)
        nan_a, nan_b = np.isnan(xa), np.isnan(xb)
        nan_match = bool(np.array_equal(nan_a, nan_b))
        both = ~nan_a & ~nan_b
        diff = np.abs(xa[both] - xb[both]) if both.any() else np.array([0.0])
        n_diff = int((diff > 0).sum())
        lines.append(
            f"  {col:28s} n={both.sum():6d} nan_pattern_match={nan_match} "
            f"cells_differing={n_diff} max_abs_diff={diff.max():.3e}"
        )
        same &= nan_match and n_diff == 0
    return same, lines


def _compare_json(a_path: Path, b_path: Path) -> list[str]:
    lines: list[str] = []
    if not (a_path.is_file() and b_path.is_file()):
        return ["  provenance missing on one side"]
    a = json.loads(a_path.read_text())
    b = json.loads(b_path.read_text())
    # runtime_sec / produced_at are wall-clock facts about the run, not about the
    # result; naming them here keeps the diff about the analysis.
    volatile = {"runtime_sec", "produced_at"}

    def walk(pa, pb, prefix=""):
        keys = sorted(set(pa) | set(pb))
        for k in keys:
            if k in volatile:
                continue
            path = f"{prefix}{k}"
            if k not in pa:
                lines.append(f"  ADDED   {path} = {pb[k]!r}")
            elif k not in pb:
                lines.append(f"  REMOVED {path} = {pa[k]!r}")
            elif isinstance(pa[k], dict) and isinstance(pb[k], dict):
                walk(pa[k], pb[k], prefix=f"{path}.")
            elif pa[k] != pb[k]:
                lines.append(f"  CHANGED {path}: {pa[k]!r} -> {pb[k]!r}")

    walk(a, b)
    if not lines:
        lines.append("  identical apart from wall-clock fields")
    return lines


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", type=Path, required=True, help="run A output base")
    p.add_argument("--b", type=Path, required=True, help="run B output base")
    p.add_argument("--method", required=True)
    p.add_argument("--expect", choices=("same", "differ"), required=True)
    args = p.parse_args()

    da, db = args.a / args.method, args.b / args.method
    all_same = True
    for name in ("per_ct_gene.csv", "stability.csv", "per_ct.csv"):
        fa, fb = da / name, db / name
        if not fa.is_file() and not fb.is_file():
            continue
        print(f"{name}:")
        same, lines = _compare_csv(fa, fb)
        print("\n".join(lines))
        print(f"  -> values identical: {same}")
        all_same &= same

    print("provenance.json (parsed, key by key):")
    print("\n".join(_compare_json(da / "provenance.json", db / "provenance.json")))

    for base, tag in ((args.a, "A"), (args.b, "B")):
        mf = base / "manifest.json"
        if mf.is_file():
            recs = json.loads(mf.read_text())["records"]
            hashes = sorted({r["config_hash"] for r in recs})
            print(f"manifest {tag}: config_hash {hashes}")

    verdict_ok = all_same if args.expect == "same" else not all_same
    print(
        f"\nVERDICT: values {'IDENTICAL' if all_same else 'DIFFER'}; "
        f"expected {args.expect} -> {'PASS' if verdict_ok else 'FAIL'}"
    )
    return 0 if verdict_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
