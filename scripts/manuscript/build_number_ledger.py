#!/usr/bin/env python
"""Build the manuscript's number ledger from the provenance index.

WHY IT IS DERIVED RATHER THAN HAND-WRITTEN. `verify_provenance_index.py --strict`
already opens every artifact and re-reads the value at its key, and it runs as a
gate. A hand-written ledger would be a second, unverified copy of the same map,
free to drift from the one the gate checks. Deriving it means a number that stops
reproducing fails in both places at once.

WHAT IT REFUSES TO DO. A ledger keyed by the number cannot hold two quantities
that share a value, and this project has that case: the SEA-AD label-purity
rescue and the prospective decline correlation are both 0.3700 and are unrelated.
Emitting either one silently would let the checker certify a sentence against the
wrong artifact. So a value claimed by more than one row is written to the
COLLISIONS block instead of the ledger, and stays out of the manuscript until a
`--resolve` entry names which artifact that number means.

    build_number_ledger.py                      # report, write nothing
    build_number_ledger.py --write              # emit docs/manuscript/number_ledger.json
    build_number_ledger.py --show 0.3700        # what claims a value
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checks import _norm, _reproduces                                  # noqa: E402

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
INDEX = ROOT / "outputs/canonical/provenance_index_verification.json"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"
RESOLUTIONS = ROOT / "docs/manuscript/number_collisions_resolved.json"
# Separates a value from the phrase that binds one occurrence of it: "128 @ donors whose impairment".
CONTEXT_SEP = " @ "
# Numbers the manuscript reports that the results provenance index does not carry a row for.
# Declared by hand, one artifact and key each, and verified on every build exactly as the
# derived entries are. Kept separate from the index because the index provenances the RESULTS
# documents and this provenances the MANUSCRIPT; they are different documents with different
# number sets, and merging them would make each answer for the other's coverage.
SOURCES = ROOT / "docs/manuscript/number_sources.json"

_BOLD = re.compile(r"\*+")
_SEG = re.compile(r"\[(\d+)\]")


def expand(path: str) -> str:
    """The index writes repo paths with OUT/ and SCRIPTS/ prefixes."""
    return path.replace("OUT/", "outputs/").replace("SCRIPTS/", "scripts/")


def key_of(keypath: str) -> list[str]:
    """`per_cell_type[26].delta_r2` -> ['per_cell_type', '26', 'delta_r2'].

    The index writes list positions in brackets; the checker walks a flat list of steps
    and indexes a list when it meets one, so the bracket has to become its own step.
    """
    return [s for s in _SEG.sub(r".\1", keypath).split(".") if s]


def leaf(artifact: Path, key: list[str]):
    cur = json.loads(artifact.read_text())
    for k in key:
        cur = cur[int(k)] if isinstance(cur, list) else cur[k]
    return cur


def transform_for(stored, written: str):
    """Which unit change carries the artifact's value to the printed one.

    The provenance index accepts three: identity, a share printed as a percentage, and
    the same magnitude with the opposite sign. The ledger records WHICH, because a
    percentage and a sign flip are different acts and only one of them is ever a typo.
    """
    try:
        want, got = float(written), float(stored)
    except (TypeError, ValueError):
        return None
    dp = len(written.split(".")[1]) if "." in written else 0
    if round(got, dp) == round(want, dp):
        return 1
    if dp and round(got * 100.0, dp) == round(want, dp):
        return 100
    if round(-got, dp) == round(want, dp):
        return -1
    return None


def candidates(rows):
    """value -> [candidate, ...]. One candidate per (row, artifact) that carries it."""
    out = defaultdict(list)
    for r in rows:
        if r["status"] != "reproduced":
            continue
        claim = _BOLD.sub("", r["claim"]).strip()
        by_base = {Path(expand(p)).name: expand(p) for p in r.get("paths_effective") or r["paths"]}
        for value, locations in (r.get("found_at") or {}).items():
            for loc in locations:
                base, _, keypath = loc.partition(":")
                full = by_base.get(base)
                if not full or not keypath:
                    continue
                key = key_of(keypath)
                try:
                    stored = leaf(ROOT / full, key)
                except Exception:                                     # noqa: BLE001
                    continue
                scale = transform_for(stored, _norm(value))
                if scale is None:
                    continue
                out[_norm(value)].append({
                    "artifact": full, "key": key, "claim": claim,
                    "exp": r.get("exp_ids") or [], "scale": scale,
                })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--show", help="print every claim that carries this value")
    a = ap.parse_args()

    rows = json.loads(INDEX.read_text())["rows"]
    cand = candidates(rows)

    if a.show:
        tok = _norm(a.show)
        for c in cand.get(tok, []):
            print(f"  {c['artifact']}:{'.'.join(c['key'])}\n    claim: {c['claim']}"
                  f"\n    EXP {c['exp']}\n")
        if not cand.get(tok):
            print(f"no provenance row carries {a.show}")
        return 0

    raw_resolved = json.loads(RESOLUTIONS.read_text()) if RESOLUTIONS.exists() else {}
    # A key of the form "128 @ donors whose impairment" binds an OCCURRENCE rather than a value.
    # The bare form still binds the value, and is what a number without a nearby phrase falls back
    # to, so the two live in one file and the default stays explicit.
    resolved, context = {}, {}
    for k, v in raw_resolved.items():
        if k.startswith("_"):
            continue
        if CONTEXT_SEP in k:
            value, phrase = k.split(CONTEXT_SEP, 1)
            value, phrase = value.strip(), phrase.strip()
            if not phrase:
                raise SystemExit(f"{RESOLUTIONS.name} entry {k!r} has an empty context phrase; "
                                 f"a scoped entry that matches everything is a value entry.")
            context.setdefault(value, []).append(dict(v, phrase=phrase))
        else:
            resolved[k] = v

    ledger, collisions, broken, flipped = {}, {}, [], []
    for value, cs in sorted(cand.items()):
        # Two candidates naming the same artifact and key are one fact recorded twice.
        uniq = {(c["artifact"], tuple(c["key"])): c for c in cs}
        if len(uniq) > 1:
            pick = resolved.get(value)
            chosen = next((c for c in uniq.values()
                           if c["artifact"] == (pick or {}).get("artifact")
                           and c["key"] == (pick or {}).get("key")), None)
            if chosen is None:
                collisions[value] = [{"artifact": c["artifact"], "key": c["key"],
                                      "claim": c["claim"], "scale": c["scale"]}
                                     for c in uniq.values()]
                continue
        else:
            chosen = next(iter(uniq.values()))
        entry = {"artifact": chosen["artifact"], "key": chosen["key"],
                 "note": chosen["claim"], "exp": chosen["exp"]}
        if chosen["scale"] != 1:
            entry["scale"] = chosen["scale"]
        ok, detail = _reproduces(entry, value, ROOT)
        if not ok:
            broken.append((value, detail, chosen["artifact"]))
            continue
        # A sign flip is the transform that is also the shape of a typo, so it is listed
        # rather than absorbed. AGT-03 protects signs during editing; it cannot protect
        # one that entered the ledger unexamined.
        if chosen["scale"] == -1:
            flipped.append((value, chosen["artifact"], ".".join(chosen["key"])))
        ledger[value] = entry

    # Hand-declared sources are applied AFTER the index, so a manuscript-specific choice can
    # override an index row that happens to carry the same value for a different claim.
    declared = json.loads(SOURCES.read_text()) if SOURCES.exists() else {}
    for value, entry in declared.items():
        if value.startswith("_"):
            continue
        # REFUSE an unknown key rather than drop it. This was a silent allowlist, and adding
        # `literature` for figures quoted from a cited paper produced entries that looked
        # declared, arrived at `_reproduces` stripped back to nothing, and died on a KeyError
        # for the artifact they were never supposed to have.
        known = {"artifact", "key", "note", "scale", "tol", "literature"}
        unknown = sorted(set(entry) - known)
        if unknown:
            raise SystemExit(f"number_sources.json entry {value!r} carries unknown key(s) "
                             f"{unknown}; known keys are {sorted(known)}")
        e = {k: v for k, v in entry.items() if k in known}
        ok, detail = _reproduces(e, value, ROOT)
        if not ok:
            broken.append((value, detail, e.get("artifact", "?")))
            continue
        ledger[value] = e
        collisions.pop(value, None)

    # Context-scoped entries are verified exactly as every other entry is: the artifact is opened
    # and the value re-read. An unverified one would be a way to launder any number past the gate.
    scoped_ok = {}
    for value, cands in context.items():
        for c in cands:
            e = {k: v for k, v in c.items() if k != "phrase"}
            ok, detail = _reproduces(e, value, ROOT)
            if not ok:
                broken.append((f"{value} @ {c['phrase']}", detail, e.get("artifact", "?")))
                continue
            scoped_ok.setdefault(value, []).append(c)
    if scoped_ok:
        ledger["__context__"] = scoped_ok

    print(f"provenance rows      {len(rows)}")
    print(f"context-scoped       {sum(len(v) for v in scoped_ok.values())} "
          f"occurrence binding(s) over {len(scoped_ok)} value(s)")
    print(f"hand-declared        {len([k for k in declared if not k.startswith('_')])}")
    print(f"values with a source {len(cand)}")
    print(f"ledger entries       {len(ledger) - (1 if '__context__' in ledger else 0)}"
          f"   (each re-read from its artifact just now)")
    print(f"  of which sign-flipped against the artifact: {len(flipped)}")
    print(f"collisions withheld  {len(collisions)}")
    print(f"failed to reproduce  {len(broken)}")
    for v, detail, art in broken:
        print(f"  FAIL {v}: {detail}  [{art}]")
    for v, art, k in flipped:
        print(f"  SIGN-FLIPPED {v}: artifact stores the opposite sign at {art}:{k}")
    for v, cs in collisions.items():
        print(f"  COLLISION {v}:")
        for c in cs:
            print(f"      {c['artifact']}:{'.'.join(c['key'])}  <- {c['claim'][:80]}")

    if a.write:
        LEDGER.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
        print(f"\nwrote {LEDGER}")
        if collisions:
            p = LEDGER.with_name("number_collisions.json")
            p.write_text(json.dumps(collisions, indent=1, sort_keys=True) + "\n")
            print(f"wrote {p}  (resolve in {RESOLUTIONS.name} before writing any of these)")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
