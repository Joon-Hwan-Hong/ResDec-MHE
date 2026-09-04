#!/usr/bin/env python
"""Locate a value inside a JSON artifact and show what it sits beside.

Every number in the manuscript needs a key path into an artifact that still
reproduces it. Guessing that path is how a number ends up true of the wrong
thing: the same float often appears at several keys, and two unrelated
quantities in this project share the value 0.3700.

So this PROPOSES candidates and prints each one's siblings. The key is chosen by
reading what the surrounding structure means, never by taking the first match.

    find_value.py <artifact.json> --value 0.4266
    find_value.py <artifact.json> --keys              # show the structure instead
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def walk(node, path=()):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from walk(v, path + (k,))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk(v, path + (i,))
    else:
        yield path, node


def siblings(blob, path):
    """The container holding `path`, rendered shallowly."""
    cur = blob
    for k in path[:-1]:
        cur = cur[k]
    if isinstance(cur, dict):
        return {k: (v if not isinstance(v, (dict, list)) else f"<{type(v).__name__}>")
                for k, v in cur.items()}
    return f"<list of {len(cur)}>"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("artifact", type=Path)
    ap.add_argument("--value", help="the number (or string) written in the prose")
    ap.add_argument("--tol", type=float, default=5e-5)
    ap.add_argument("--keys", action="store_true", help="print the top two levels instead")
    ap.add_argument("--depth", type=int, default=2)
    a = ap.parse_args()

    blob = json.loads(a.artifact.read_text())

    if a.keys or a.value is None:
        def show(node, path=(), d=0):
            if d > a.depth or not isinstance(node, (dict, list)):
                print(f"  {'.'.join(map(str, path)) or '<root>'} = "
                      f"{json.dumps(node)[:110] if not isinstance(node, (dict, list)) else f'<{type(node).__name__} of {len(node)}>'}")
                return
            if isinstance(node, dict):
                for k, v in node.items():
                    show(v, path + (k,), d + 1)
            else:
                print(f"  {'.'.join(map(str, path))} = <list of {len(node)}>")
        show(blob)
        return 0

    try:
        want, numeric = float(a.value), True
    except ValueError:
        want, numeric = a.value, False

    hits = []
    for path, leaf in walk(blob):
        if numeric:
            try:
                if abs(float(leaf) - want) <= a.tol:
                    hits.append(path)
            except (TypeError, ValueError):
                continue
        elif str(leaf) == want:
            hits.append(path)

    if not hits:
        print(f"NOT FOUND: {a.value} in {a.artifact}")
        return 1
    print(f"{len(hits)} match(es) for {a.value} in {a.artifact}\n")
    for path in hits:
        print("  key:", json.dumps([str(k) for k in path]))
        print("  beside:", json.dumps(siblings(blob, path))[:400], "\n")
    if len(hits) > 1:
        print("MORE THAN ONE KEY CARRIES THIS VALUE. Read the structure before choosing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
