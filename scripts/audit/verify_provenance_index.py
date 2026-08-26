"""Does every number in the provenance index still reproduce from the artifact it names?

WHY THIS EXISTS. The provenance index maps each reportable result to its value, artifact, producer,
EXP id and control-doc section. That mapping is only worth having if the value still matches the file,
and nothing checked it. Checking by hand found EXP-281: the chance probability carrying the
per-cell-type headline appeared in NO artifact and did not reproduce from its own stated model. One
hand check found one defect, so the sweep is worth mechanising.

**WHAT IT CAN AND CANNOT CONCLUDE.** A number is REPRODUCED if it appears, at the precision the doc
prints it, somewhere in the JSON the row names. That is a weaker statement than "this artifact computes
this claim": a coincidental match is possible, and matching at 4 decimal places makes it unlikely rather
than impossible. NOT FOUND is the informative direction and is a LEAD, not a verdict: the row may name
a directory, the value may be derived from several fields, or the artifact may store it under a
transform (a share as a fraction, a percentage as a percent). Every NOT FOUND is for a human to read.

**IT DELIBERATELY DOES NOT PARSE PROSE.** Cells like "verdict flips in 10 of 10" carry counts that are
not stored as numbers anywhere; they are reported separately rather than counted as failures, because
calling them failures would bury the real ones.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DOC = ROOT / "docs/results/2026-08-24-results-provenance-index.md"
OUT = ROOT / "outputs/canonical/provenance_index_verification.json"
CONTROL = ROOT / "docs/results/2026-08-19-state-of-the-evidence.md"
INDEX_JSON = ROOT / "outputs/canonical/experiment_index.json"
EXPID = re.compile(r"EXP-(\d+)")
SECTION = re.compile(r"\b(\d+(?:\.\d+)?[a-z]?)\b")
# rows that cite a document rather than a section of the control doc
DOC_ALIASES = {"labels doc": "docs/results/2026-08-23-abc-labels-in-rosmap-terms.md"}
# a row may declare its value DERIVED, meaning the named producer computes it from the named
# inputs and no file stores it. Not an exemption: the producer must still exist.
DERIVED = re.compile(r"\bDERIVED\b")
# A row may exist precisely to record a figure that NO artifact holds: EXP-274's 0.0217, which four
# documents carried and nothing computes. Demanding the artifact hold it inverts the check. The
# declaration is honoured but COUNTED SEPARATELY, so an escape hatch cannot hide in the pass column.
DECLARED_ABSENT = re.compile(r"matches no artifact|reproduce[sd]? from nothing", re.IGNORECASE)

ROW = re.compile(r"^\|(?P<cells>.+)\|\s*$")
# Match scientific notation WHOLE (1.3e-4 is one number, not "1.3" and "-4"), and require a
# sign or a boundary before a minus so a range like "0.64-0.75%" is not read as a negative.
NUM = re.compile(r"(?<![\d.eE])[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|(?<![\d.eE])[-+]?\d+(?:[eE][-+]?\d+)?")
# The closing backtick must NOT be required: a cell like `script.py --flag ...` wraps the whole
# invocation, so demanding it immediately after the path matched nothing.
PATH = re.compile(r"`((?:OUT|SCRIPTS|outputs|scripts|data)/[A-Za-z0-9_./{},*<>+-]+)")
BARE_PY = re.compile(r"`([A-Za-z0-9_]+\.py)`")


def artifact_exists(p: str) -> bool:
    """A row may name a directory, a wildcard, or a BRACE set like `{seed21,seed42}`.

    Python's glob does not expand braces, so `{seed21,seed42}` matched nothing and 49 rows naming a
    real path read as unresolvable. Braces and `<REGION>` are both collapsed to `*` before globbing.
    """
    real = str(ROOT / p.replace("OUT/", "outputs/").replace("SCRIPTS/", "scripts/"))
    if any(c in real for c in "{}*<>"):
        import glob as _g
        import re as _re
        pat = _re.sub(r"\{[^}]*\}", "*", real)
        pat = _re.sub(r"<[^>]*>", "*", pat)
        return bool(_g.glob(pat))
    return Path(real).exists()


def expand(paths) -> list[Path]:
    """Resolve `{a,b}` sets, `<placeholder>` and `*` to the concrete files they name."""
    import glob as _g
    out: list[Path] = []
    for p in paths:
        real = str(ROOT / p.replace("OUT/", "outputs/").replace("SCRIPTS/", "scripts/"))
        if any(c in real for c in "{}*<>"):
            pat = re.sub(r"\{[^}]*\}", "*", real)
            pat = re.sub(r"<[^>]*>", "*", pat)
            out += [Path(x) for x in sorted(_g.glob(pat))[:40]]
        else:
            out.append(Path(real))
    return [x for x in out if x.exists()]


def structural(cells, paths, registered, headings, carry=None) -> dict:
    """The three requirements that do NOT depend on the value being a comparable number.

    A cell reading exactly `same` inherits the row above, which is this table's convention. Reading it
    literally makes a correct row look like it names nothing.
    """
    carry = carry if carry is not None else {}
    producers = [p for c in cells for p in PATH.findall(c)
                 if p.startswith(("SCRIPTS/", "scripts/"))]
    # a producer named by bare filename is still a producer if exactly one script has that name
    for c in cells[3:4]:
        for nm in BARE_PY.findall(c):
            hits = list((ROOT / "scripts").rglob(nm))
            if len(hits) == 1:
                producers.append("scripts/" + str(hits[0].relative_to(ROOT / "scripts")))
    if not producers and any(c.strip().strip("`") == "same" for c in cells[3:4]):
        producers = list(carry.get("producers", []))
    if not paths and any(c.strip().strip("`") == "same" for c in cells[2:3]):
        paths = list(carry.get("paths", []))
    paths = [x for x in paths if not x.startswith(("SCRIPTS/", "scripts/"))]
    prod_ok = [p for p in producers if artifact_exists(p)]
    art_ok = [p for p in paths if artifact_exists(p)]
    exp_ids = sorted({int(g) for c in cells for g in EXPID.findall(c)})
    exp_ok = [e for e in exp_ids if e in registered]
    secs = SECTION.findall(cells[-1]) if len(cells) >= 5 else []
    sec_ok = [x for x in secs if x in headings]
    # a row may cite a whole DOCUMENT instead of a numbered section, which is a valid pointer
    if not sec_ok and len(cells) >= 5:
        named = cells[-1].strip().lower()
        for doc in DOC_ALIASES:
            if doc in named:
                sec_ok = [DOC_ALIASES[doc]]
                break
    return {"paths_effective": paths, "producers": producers, "producers_resolving": prod_ok,
            "artifacts_resolving": art_ok,
            "exp_ids": exp_ids, "exp_ids_registered": exp_ok,
            "doc_sections": secs, "doc_sections_found": sec_ok,
            "structurally_complete": bool(art_ok and prod_ok and exp_ok and sec_ok)}


def numbers_from(path: Path):
    """Every numeric value an artifact carries, whatever container it is in.

    The first version read JSON only, so 44 rows naming a `.npz`, a directory or a checkpoint glob
    were reported as "no artifact to compare against" when the number was sitting right there. A
    checkpoint's R2 is IN ITS FILENAME (`best-6-0.5539.ckpt`), which is the project's own convention.
    """
    try:
        if path.is_dir():
            acc = []
            for q in sorted(path.rglob("*.json"))[:60]:
                acc += [(f"{q.name}:{k}", v) for k, v in flatten(json.loads(q.read_text()), [])]
            return acc or None
        if path.suffix == ".json":
            return [(f"{path.name}:{k}", v) for k, v in flatten(json.loads(path.read_text()), [])]
        if path.suffix == ".npz":
            import numpy as _np
            z = _np.load(path, allow_pickle=True)
            acc = []
            for k in z.files:
                v = z[k]
                if v.dtype.kind in "fiu":
                    acc += [(f"{path.name}:{k}", float(x)) for x in _np.ravel(v)[:20000]]
            return acc or None
        if path.suffix == ".csv":
            import csv as _csv
            acc = []
            with open(path) as fh:
                for j, row in enumerate(_csv.reader(fh)):
                    for cell in row:
                        try:
                            acc.append((f"{path.name}:row{j}", float(cell)))
                        except ValueError:
                            pass
            return acc or None
        if path.suffix == ".ckpt":
            # the project stores the monitored R2 in the checkpoint filename
            return [(f"{path.name}:filename", float(x))
                    for x in NUM.findall(path.name)] or None
    except Exception:
        return None
    return None


def flatten(o, acc, at=""):
    """Collect (key path, value) so a match names the field it came from.

    A bare pool of floats cannot distinguish "the artifact computes this claim" from "some unrelated
    field happens to hold this float". The key path is what makes a coincidental match visible.
    """
    if isinstance(o, dict):
        for k, v in o.items():
            flatten(v, acc, f"{at}.{k}" if at else str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            flatten(v, acc, f"{at}[{i}]")
    elif isinstance(o, bool):
        pass
    elif isinstance(o, (int, float)):
        acc.append((at, float(o)))
    return acc


def matches(target: str, pool) -> list[str]:
    """Key paths holding the target, at the precision the DOC prints, so 0.4550 matches 0.45498310.

    Returns every field that matched rather than a yes/no, so the report can show WHERE the number
    lives and a reader can see at a glance whether the field is the one the claim is about.
    """
    try:
        want = float(target)
    except ValueError:
        return []
    dp = len(target.split(".")[1]) if "." in target else 0
    hits: list[str] = []
    for at, v in pool:
        if (round(v, dp) == round(want, dp)
                # a share printed as a percentage, or the same magnitude with the other sign
                or (dp and round(v * 100.0, dp) == round(want, dp))
                or round(-v, dp) == round(want, dp)):
            hits.append(at)
    return hits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doc", type=Path, default=DOC)
    ap.add_argument("--min-abs", type=float, default=0.001,
                    help="ignore literals below this magnitude: 1, 2, 5 and 10 appear in every "
                         "artifact by chance and matching them proves nothing (default: 0.001)")
    ap.add_argument("--min-int", type=float, default=100.0,
                    help="whole numbers are checked only at or above this magnitude. A decimal is "
                         "self-evidently distinctive; a bare integer is not, and 3, 5 and 16 match "
                         "something in every artifact. 1649672 matches nothing by accident, so "
                         "excluding every integer left real counts unchecked (default: 100)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if any row fails to reproduce or is structurally short, so this "
                         "can gate a commit instead of only printing")
    args = ap.parse_args()

    # DONE criterion 1 asks for FOUR things at once: a reproducer, an artifact, an EXP id and a
    # control-doc section. Checking the value alone answers one of the four and would let a row with
    # no producer and an unregistered id read as verified.
    registered = {e["stem"] for e in json.loads(INDEX_JSON.read_text())["entries"]}
    control = CONTROL.read_text()
    headings = set(SECTION.findall("\n".join(
        l for l in control.splitlines() if l.startswith("#"))))

    cache: dict = {}
    carry: dict = {}
    rows, stats = [], {"reproduced": 0, "not_found": 0, "no_numeric": 0, "no_json": 0,
                       "derived": 0, "declared_absent": 0}

    for line in args.doc.read_text().splitlines():
        m = ROW.match(line)
        if not m:
            continue
        cells = [c.strip() for c in m.group("cells").split("|")]
        if len(cells) < 3 or set(cells[0]) <= set("-: ") or cells[0].lower() == "result":
            continue
        claim, value = cells[0], cells[1]
        paths = [p for c in cells for p in PATH.findall(c)
                 if p.startswith(("OUT/", "outputs/", "data/"))]
        # "reproduces all four to 0.01" states a TOLERANCE; there is no such number in the artifact
        # and flagging it trains the reader to ignore the report. A parenthetical naming a RETRACTED
        # figure ("was 0.00364, which reproduced from nothing") is the same case: the row is correct
        # BECAUSE it carries the old number, so demanding the artifact hold it inverts the check.
        # The structural check runs FIRST because it resolves the effective path. A continuation row
        # names no artifact of its own and inherits the one above it; comparing its value against the
        # row's own (empty) path instead reported 32 rows as having no artifact while the structural
        # half was reading the carried one. Both halves now read the same file.
        info = structural(cells, paths, registered, headings, carry)
        # A row that names no artifact inherits the one above. When it ALSO carries a different EXP
        # id, the inheritance is attaching one experiment's number to another experiment's file.
        # That is how EXP-265's Poisson result came to cite EXP-264's artifact, which contains no
        # Poisson analysis; the number was right and the file could not have supported it.
        inherited = not paths and bool(info["paths_effective"])
        borrowed = inherited and bool(info["exp_ids"]) and bool(carry.get("exp_ids")) \
            and set(info["exp_ids"]) != set(carry["exp_ids"])
        info["borrows_another_experiments_artifact"] = borrowed
        carry = {"paths": info["paths_effective"], "producers": info["producers"],
                 "exp_ids": info["exp_ids"]}
        # "18,627" is ONE number. Without this it parsed as 18 and 627, both below any threshold,
        # so a distinctive count read as two meaningless ones. Only a comma between digits that is
        # followed by exactly three digits is a thousands separator.
        # An EXP id in the value cell parsed as a NEGATIVE NUMBER once whole numbers began to be
        # checked: "EXP-309" became -309, magnitude 309, and was demanded of the artifact. Ids are
        # references, never values, so they go before any number is extracted.
        value_n = re.sub(r"\b(?:EXP|D)-?\d+\b", " ", value)
        value_n = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", value_n)
        # Strip "to X" only in the TOLERANCE sense ("reproduces 4 published to 0.01"). The bare rule
        # also ate values: "increment GROWS to +0.2055" is a measurement, and exempting it meant a
        # real number was never compared against the artifact that is supposed to hold it.
        cleaned = re.sub(
            r"(reproduc\w+|match\w+|agree\w+|within|identical)([^|]{0,40}?)\bto\s+[-+]?\d*\.\d+",
            r"\1\2 ", value_n, flags=re.IGNORECASE)
        cleaned = re.sub(r"\((?:was|previously)[^)]*\)", " ", cleaned, flags=re.IGNORECASE)
        # Tested on the CLEANED cell, never the raw one: a retraction parenthetical carries this
        # same wording beside a LIVE number, and matching the raw cell skipped that number too.
        if DECLARED_ABSENT.search(cleaned):
            stats["declared_absent"] = stats.get("declared_absent", 0) + 1
            rows.append({"claim": claim, "value": value, "status": "declared_absent",
                         "paths": paths, **info})
            continue
        wanted = [t for t in NUM.findall(cleaned)
                  if (abs(float(t)) >= args.min_abs and "." in t)
                  or ("." not in t and abs(float(t)) >= args.min_int)]
        if not wanted:
            stats["no_numeric"] += 1
            rows.append({"claim": claim, "value": value, "status": "no_numeric",
                         "paths": paths, **info})
            continue
        pool = []
        seen_json = False
        for f in expand(info["paths_effective"]):
            if str(f) not in cache:
                cache[str(f)] = numbers_from(f)
            if cache[str(f)]:
                pool += cache[str(f)]
                seen_json = True
        if not seen_json:
            stats["no_json"] += 1
            rows.append({"claim": claim, "value": value, "status": "no_json", "paths": paths,
                         **info})
            continue
        found = {t: sorted(set(matches(t, pool)))[:4] for t in wanted}
        missing = [t for t in wanted if not found[t]]
        if missing and DERIVED.search(value):
            missing = []
            stats["derived"] = stats.get("derived", 0) + 1
        st = "reproduced" if not missing else "not_found"
        stats[st] += 1
        rows.append({"claim": claim, "value": value, "status": st,
                     "paths": paths, "checked": wanted, "missing": missing,
                     "found_at": found, **info,
                     "has_all_four": bool(info["structurally_complete"] and st != "not_found")})

    print(f"{len(rows)} rows parsed from {args.doc.name}\n")
    for k in ("reproduced", "not_found", "no_json", "no_numeric", "derived", "declared_absent"):
        print(f"  {k:<12} {stats[k]}")
    scored = [r for r in rows if r["status"] in ("reproduced", "not_found")]
    four = [r for r in scored if r.get("has_all_four")]
    whole = [r for r in rows if r.get("structurally_complete")]
    print(f"\nDONE criterion 1")
    print(f"  ALL {len(rows)} rows, structure (artifact + producer + REGISTERED EXP id + doc section):")
    print(f"     {len(whole)} complete, {len(rows)-len(whole)} short")
    print(f"  the {len(scored)} rows whose VALUE can be compared mechanically:")
    print(f"     {len(four)} carry all four INCLUDING a reproducing value")
    print(f"  the other {len(rows)-len(scored)} carry prose or name a directory, so the value is not")
    print(f"     mechanically comparable; their structure is checked above, not skipped")
    for miss, label in (("artifacts_resolving", "artifact does not resolve"),
                        ("producers_resolving", "no producer that exists"),
                        ("exp_ids_registered", "no REGISTERED EXP id"),
                        ("doc_sections_found", "no control-doc section that exists")):
        n = [r for r in rows if not r.get(miss)]
        if n:
            print(f"    {label}: {len(n)}  e.g. {[r['claim'][:32] for r in n[:3]]}")

    borrowed = [r for r in rows if r.get("borrows_another_experiments_artifact")]
    if borrowed:
        print(f"\nROWS INHERITING `same` UNDER A DIFFERENT EXP ID: {len(borrowed)}. Each is a row "
              f"whose number may belong to a\ndifferent artifact than the one it resolves to. "
              f"Read each; the inheritance is not always wrong.")
        for r in borrowed:
            print(f"  {r['claim'][:48]:50s} {r['exp_ids']} inherits {r['paths_effective'][:1]}")

    bad = [r for r in rows if r["status"] == "not_found"]
    if bad:
        print(f"\nNOT FOUND, each a LEAD to read rather than a verdict:")
        for r in bad:
            print(f"  {r['claim'][:52]:<54} missing {r['missing']}")
            for p in r["paths"][:2]:
                print(f"       {p}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stats["has_all_four"] = len(four)
    stats["numerically_checkable"] = len(scored)
    stats["structurally_complete"] = len(whole)
    stats["total_rows"] = len(rows)
    OUT.write_text(json.dumps({"doc": str(args.doc), "stats": stats, "rows": rows}, indent=2))
    print(f"\nwrote {OUT}")
    if args.strict and (bad or len(whole) != len(rows)):
        print(f"\nSTRICT: {len(bad)} value(s) not reproducing, "
              f"{len(rows) - len(whole)} row(s) structurally short")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
