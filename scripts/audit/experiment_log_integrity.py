"""Check that every path the experiment registry names still resolves.

WHAT THIS ANSWERS AND WHAT IT DOES NOT. `docs/MASTER-INFO.md` registers 418 entries and names the
producers and artifacts each one rests on. Nothing has ever checked those names against the disk, so
an entry can cite a script that was archived or an artifact that was rebuilt under another name and
read as authoritative anyway. This resolves every named path. It does NOT re-derive any entry's
headline number: that needs the entry's own units and estimator and is judged per entry.

A MISSING PATH IS NOT AUTOMATICALLY A DEFECT, and the report refuses to grade it as one.
`scripts/` is version-controlled, so a script the registry names and the tree lacks is a broken
citation. `outputs/` and `data/` are gitignored working artifacts: a rebuilt, renamed or cleaned
artifact is the normal condition of a two-year working tree, and a RETRACTED entry is expected to
have lost its inputs. The classes are counted separately and no row carries a pass or fail.

PATTERNS ARE NOT PATHS. The registry writes `fold{0..4}/checkpoints/best-*-*.ckpt` and `R*.pt`. A
brace range or a glob is resolved by expansion, and a path the extractor truncated mid-brace
(`data/canonical/tabpfn_{oof`) is reported as unparseable rather than counted against the entry: a
parser artifact recorded as a missing artifact would be a manufactured defect.

AND ONE CHECK THAT IS NOT ABOUT EXISTENCE. An artifact whose modification time is later than the
date its entry claims to have measured it on has been rebuilt under that entry, so the entry's
numbers may no longer be in the file it points at. That is how EXP-333 came to quote n 193 from a
file EXP-348 later rebuilt at n 441, with nothing in either entry's text saying so.

RUN: .venv/bin/python -u scripts/audit/experiment_log_integrity.py
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
INDEX = ROOT / "outputs/canonical/experiment_index.json"
OUT = ROOT / "outputs/canonical/experiment_log_integrity.json"

BRACE_GROUP = re.compile(r"\{([^{}]*)\}")
BRACE_RANGE = re.compile(r"^(\d+)\.\.(\d+)$")
GLOB_CHARS = set("*?[")
# `<N>`, `<REGION>`, `<sid>`: a placeholder the registry writes for a family of paths.
TEMPLATE = re.compile(r"<[^<>]+>")


def expand(pattern: str) -> list[str] | None:
    """Expand `{a..b}` ranges and `{a,b}` alternations. None when a brace is unbalanced.

    An unbalanced brace means the registry text was truncated, which is a fact about the extractor
    and not about the disk, so it is reported apart from a genuinely missing artifact.
    """
    if pattern.count("{") != pattern.count("}"):
        return None
    out = [pattern]
    while any("{" in p for p in out):
        nxt = []
        for p in out:
            m = BRACE_GROUP.search(p)
            if not m:
                return None
            body = m.group(1)
            rng = BRACE_RANGE.match(body)
            parts = ([str(i) for i in range(int(rng.group(1)), int(rng.group(2)) + 1)]
                     if rng else [x.strip() for x in body.split(",")])
            nxt += [p[:m.start()] + part + p[m.end():] for part in parts]
        out = nxt
    return out


def resolve(path: str) -> tuple[str, list[str]]:
    """Classify one registry path as resolved, missing, templated or unparseable.

    EVERY EXPANSION MUST EXIST, not just one of them. `{a,b,c,d}` names four artifacts, and grading
    the path resolved because one of the four is on disk makes the report's own headline false: it
    would say the registry's paths resolve while three named artifacts are absent. A partial hit is
    reported as missing, with an example of what did match.

    An `<N>` or `<REGION>` placeholder is a TEMPLATE, not a path. Counting it missing manufactures a
    defect out of a naming convention, which is the same error the brace handling avoids.
    """
    if TEMPLATE.search(path):
        return "templated", []
    expanded = expand(path)
    if expanded is None:
        return "unparseable", []
    hits: list[str] = []
    misses = 0
    for p in expanded:
        if GLOB_CHARS & set(p):
            # A glob is anchored at the repo root; the first path component before any wildcard is
            # the directory to glob from, which `Path.glob` handles directly.
            found = [str(m.relative_to(ROOT)) for m in ROOT.glob(p)]
            hits += found
            misses += 0 if found else 1
        elif (ROOT / p).exists():
            hits.append(p)
        else:
            misses += 1
    return ("resolved" if hits and misses == 0 else "missing"), sorted(hits)[:5]


def git_fate(path: str) -> dict:
    """Whether a cited script that is gone was ever committed, and if so where it was deleted.

    THE DISTINCTION THIS DRAWS, and it changes what a reader can do about the citation. A script that
    was tracked and later deleted is RECOVERABLE from the commit that removed it. A script that was
    never committed is gone, and the entry resting on it can never be re-run. Reporting both as
    "missing" hides which of the two a reader is looking at.
    """
    name = Path(path).name
    try:
        log = subprocess.run(
            ["git", "log", "--all", "--full-history", "--oneline", "--", f"*{name}"],
            cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.strip()
        if not log:
            return {"fate": "never_tracked",
                    "why": "no commit on any branch has ever touched this path, so it cannot be "
                           "recovered and the entry resting on it cannot be re-run"}
        deleted = subprocess.run(
            ["git", "log", "--diff-filter=D", "--all", "--format=%h", "--", f"*{name}"],
            cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.split()
    except (OSError, subprocess.SubprocessError):
        # Both calls are inside the try: the second is the slower of the two, and letting it raise
        # here would kill the whole audit before anything is written.
        return {"fate": "unknown", "why": "git did not answer"}
    return {"fate": "deleted_but_recoverable", "n_commits_touching": len(log.splitlines()),
            "deleted_in": deleted[0] if deleted else None,
            "recover_with": f"git show {deleted[0]}^:{path}" if deleted else None}


# Both header conventions the registry uses, `**Date:**` and `**Date(s):**`. Matching only the
# first covered 91 of the 166 entries that declare one.
DATE = re.compile(r"\*\*Dates?(?:\(s\))?:\*\*\s*\(?(\d{4}-\d{2}-\d{2})")
ARTIFACT_LINE = re.compile(r"\*\*Artifacts?:\*\*(.*)")
BACKTICKED = re.compile(r"`((?:outputs|data)/[^`]+)`")


def entry_dates(src: Path, entries: list[dict]) -> dict[str, str]:
    """The `**Date:**` each entry declares, read from its first few lines in the registry."""
    lines = src.read_text().splitlines()
    out = {}
    for e in entries:
        for ln in lines[e["line"] - 1: e["line"] + 12]:
            m = DATE.search(ln)
            if m:
                out[e["key"]] = m.group(1)
                break
    return out


def declared_artifacts(src: Path, entries: list[dict]) -> dict[str, list[str]]:
    """Paths an entry declares on an `**Artifact:**` line, which is what that entry WROTE.

    A path in an entry's prose can be an input, and a cohort metadata file read by sixteen entries
    is the pipeline working rather than a collision. The `**Artifact:**` line is the entry's own
    claim to have produced the file, so two entries declaring one path is an unversioned overwrite:
    the later producer wins the file and the earlier entry keeps quoting values no longer in it.
    """
    lines = src.read_text().splitlines()
    owners: dict[str, list[str]] = {}
    for e in entries:
        for ln in lines[e["line"] - 1: e["line"] + 12]:
            m = ARTIFACT_LINE.search(ln)
            if not m:
                continue
            for path in BACKTICKED.findall(m.group(1)):
                owners.setdefault(path, [])
                if e["key"] not in owners[path]:
                    owners[path].append(e["key"])
    return owners


def artifacts_newer_than_their_entry(entries: list[dict], dates: dict[str, str]) -> list[dict]:
    """Entries whose named artifact was written AFTER the entry was, which is how numbers go stale.

    THE DEFECT THIS SURFACES, and it is not hypothetical. Two entries can name the same `outputs/`
    path months apart. The later producer overwrites it, the earlier entry keeps quoting values that
    are no longer in the file, and nothing in the earlier entry's own text says so: EXP-333 and
    EXP-348 share `serum_signal_vs_draw_interval.json`, where the numbers moved from n 193 to n 441.

    A mere shared path is not the signal, because most shared paths are shared INPUTS and a cohort's
    metadata being read by sixteen entries is the pipeline working. The signal is an artifact whose
    modification time is later than the date the entry claims to have measured it on, whatever the
    reason, so it catches a silent rebuild by an unrelated producer as well as by a named one.

    A one-day grace is allowed because an entry is dated by day and its artifact is written to the
    second, so a same-day rebuild is the entry's own run.
    """
    out = []
    for e in entries:
        date = dates.get(e["key"])
        if not date:
            continue
        stale = []
        for p in e.get("paths", []):
            if p.startswith("scripts/") or GLOB_CHARS & set(p) or "{" in p:
                continue
            f = ROOT / p
            if not f.is_file():
                continue
            written = datetime.date.fromtimestamp(f.stat().st_mtime)
            if (written - datetime.date.fromisoformat(date)).days > 1:
                stale.append({"path": p, "entry_date": date, "artifact_written": str(written)})
        if stale:
            out.append({"key": e["key"], "line": e["line"], "artifacts": stale})
    return sorted(out, key=lambda r: r["key"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=INDEX)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    index = json.loads(args.index.read_text())
    entries = index["entries"]
    src = ROOT / index["source"]
    dates = entry_dates(src, entries)
    stale = artifacts_newer_than_their_entry(entries, dates)
    owners = declared_artifacts(src, entries)
    collisions = [{"path": p, "declared_by": ks} for p, ks in sorted(owners.items())
                  if len(ks) > 1]
    amended = set(index.get("amendment_edges", {}))

    rows, totals = [], Counter()
    for e in entries:
        checked = []
        for p in e.get("paths", []):
            status, hits = resolve(p)
            kind = p.split("/", 1)[0]
            totals[f"{kind}:{status}"] += 1
            checked.append({"path": p, "status": status, "kind": kind,
                            **({"example_match": hits[0]} if hits else {})})
        # A cited script that now lives under an archive directory is a stale citation, not lost
        # code, and the two call for different work.
        missing_scripts, archived_scripts = [], []
        for c in checked:
            if c["status"] != "missing" or c["kind"] != "scripts":
                continue
            found = sorted(ROOT.glob(f"scripts/**/archive/**/{Path(c['path']).name}"))
            if found:
                archived_scripts.append({"cited": c["path"],
                                         "now_at": str(found[0].relative_to(ROOT))})
            else:
                missing_scripts.append(c["path"])
        missing_artifacts = [c["path"] for c in checked
                             if c["status"] == "missing" and c["kind"] != "scripts"]
        rows.append({
            "key": e["key"],
            "line": e["line"],
            "title": e["title"],
            "amended_by_another_entry": e["key"] in amended,
            "n_paths": len(checked),
            "n_resolved": sum(c["status"] == "resolved" for c in checked),
            "missing_scripts": missing_scripts,
            "archived_scripts": archived_scripts,
            "missing_artifacts": missing_artifacts,
            "unparseable": [c["path"] for c in checked if c["status"] == "unparseable"],
        })

    report = {
        "what": "every path the experiment registry names, resolved against the working tree",
        "what_it_does_not_check": "whether an entry's headline number reproduces from its artifact, "
                                  "which needs that entry's own estimator and is judged per entry",
        "why_missing_is_not_graded": "scripts/ is version-controlled so a missing one is a broken "
                                     "citation; outputs/ and data/ are gitignored working artifacts "
                                     "where a rebuild, a rename or a clean is the normal condition, "
                                     "and an amended entry is expected to have lost its inputs",
        "source_index": str(args.index.relative_to(ROOT)),
        "n_entries": len(rows),
        "n_entries_with_no_named_path": sum(r["n_paths"] == 0 for r in rows),
        "path_totals": dict(sorted(totals.items())),
        "entries_missing_a_script": sorted(
            [{"key": r["key"], "line": r["line"],
              "missing": [{"path": m, **git_fate(m)} for m in r["missing_scripts"]],
              "amended": r["amended_by_another_entry"]}
             for r in rows if r["missing_scripts"]], key=lambda r: r["key"]),
        "entries_citing_an_archived_script": sorted(
            [{"key": r["key"], "line": r["line"], "moved": r["archived_scripts"]}
             for r in rows if r["archived_scripts"]], key=lambda r: r["key"]),
        "artifacts_written_after_their_entry": stale,
        "staleness_check_coverage": {
            "entries_declaring_a_date": len(dates),
            "of_total_entries": len(entries),
            "why_partial": "an entry with no **Date:** or **Date(s):** header cannot be "
                           "compared against its artifact's modification time, so this check "
                           "speaks only for the entries that declare one",
        },
        "one_artifact_declared_by_two_entries": collisions,
        "entries": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    print(f"{report['n_entries']} entries, {report['n_entries_with_no_named_path']} name no path")
    for k, v in report["path_totals"].items():
        print(f"  {k:24s} {v}")
    print(f"\nentries citing a script that is not in the tree: "
          f"{len(report['entries_missing_a_script'])}")
    for r in report["entries_missing_a_script"][:40]:
        for m in r["missing"]:
            extra = (f" deleted in {m['deleted_in']}" if m["fate"] == "deleted_but_recoverable"
                     else "")
            print(f"  {r['key']:44s} {m['path'].split('/')[-1]:34s} {m['fate']}{extra}")
    print(f"\nentries citing a script that has since been archived: "
          f"{len(report['entries_citing_an_archived_script'])}")
    for r in report["entries_citing_an_archived_script"][:20]:
        for m in r["moved"]:
            print(f"  {r['key']:52s} {m['cited']} -> {m['now_at']}")
    print(f"\nartifact paths declared by more than one entry: {len(collisions)}")
    for c in collisions[:20]:
        print(f"  {c['path']}")
        print(f"      {', '.join(c['declared_by'])}")
    print(f"\nentries whose named artifact was written after the entry: {len(stale)} "
          f"(checked over the {len(dates)} of {len(entries)} entries that declare a date)")
    for r in stale[:25]:
        for a in r["artifacts"]:
            print(f"  {r['key']:44s} dated {a['entry_date']}, "
                  f"{a['path']} written {a['artifact_written']}")
    print(f"\n[WROTE] {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
