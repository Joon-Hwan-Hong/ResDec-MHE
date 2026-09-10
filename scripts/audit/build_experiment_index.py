"""Extract a compact, COMPLETE index of every registered experiment from MASTER-INFO.

WHY THIS EXISTS, stated as the failure it prevents. `MASTER-INFO.md` is 1.1 MB and
`whole-model-goal-decisions.md` is 2.0 MB. Nobody reads either end to end, so in practice the
CONTROL DOC gets read instead and its SILENCES get read as ABSENCES. That produced three wrong
statements in three days, every one of them a result that was registered and correct:

  * the whole-model LOCO arm (EXP-088, qualified 2026-08-05) -- the control doc had zero mentions of
    `whole_model`, so three sessions of interpretability work were described as encoder-only
  * the 16-present roster for LOCO's floor concordance (D599) -- the control doc kept quoting the
    31-roster +0.4077 while comparing it against 16-roster attribution numbers
  * the SEA-AD EFFICACY transport (EXP-074, 2026-07-13) -- the control doc said "one cohort, not
    answered for the efficacy headline" for six weeks while Spearman 0.441 at p 0.0005 sat on disk

A summary cannot be trusted to say what does NOT exist. **This makes "does a result on X exist?" a
grep against a complete list rather than a recall test**, which is the only version of that question
that has a correct answer.

TWO PROPERTIES THIS INDEX MUST HAVE, both of which its first version lacked.

**IT MUST ENUMERATE BOTH HEADER LEVELS.** Registry entries live at `## EXP-NNN` and `### EXP-NNN`
and MASTER-INFO's own instructions say both are canonical and that any enumerating scan must match
`^#{2,3} EXP-`. Matching `^## ` alone drops 75 of 319 entries, and the dropped set is not random: it
is where the later corrections were written, so the index would answer EXP-171 with its original
eight hits and never surface EXP-179 recording that those hits were tied at the permutation floor.

**IT MUST GROUP AN ID'S CONTINUATIONS AND FLAG ITS AMENDMENTS.** A bare `EXP-NNN` is not a unique
key: multi-part entries (EXP-024's `-stepA`..`-stepE`) and addenda deliberately reuse an id. An index
that lists a first entry without its addendum reproduces the very failure above. Entries are
therefore grouped by numeric stem in source order, and any entry that another entry retracts,
corrects, supersedes or overturns is stamped with the id that did it.

Emits one row per registered entry: id, header level, title, amendment links, and every `outputs/`,
`data/` or `scripts/` path the entry names.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SRC = ROOT / "docs/MASTER-INFO.md"
OUT_MD = ROOT / "docs/results/EXPERIMENT-INDEX.md"
OUT_JSON = ROOT / "outputs/canonical/experiment_index.json"

# Both header levels are canonical; see the module docstring. The id token runs to the first
# character that cannot belong to a slug, so `EXP-024-stepA-perm-null` stays one key while
# `EXP-171:` and `EXP-078 ADDENDUM` stop at the colon and the space.
HEAD = re.compile(r"^(#{2,3})\s+(EXP-[0-9][0-9A-Za-z_-]*)(.*)$")
ANY_HEAD = re.compile(r"^#{1,6}\s")
EXP_ID = re.compile(r"EXP-(\d+)")
# A comma is allowed only INSIDE a balanced brace group, so `table.{csv,md}` survives intact while
# the comma separating two cited paths in prose still ends the match.
PATH = re.compile(r"(?:outputs|data|scripts)/(?:\{[^{}]*\}|[A-Za-z0-9_./*<>-])+")

# Verbs that make one entry supersede another. Paired with an id inside WINDOW characters.
# QUALIFIES was missing until 2026-09-10, and it is the verb the two entries most likely to leave
# stale copies behind actually used. EXP-396 qualifies EXP-388's reinstatement and EXP-397 qualifies
# EXP-373's interval; neither linked, so EXP-388 kept reading as a live full reinstatement in an
# index whose stated job is to be checked before asserting a result does not exist.
AMEND_VERB = re.compile(
    r"\b(RETRACTION|RETRACTS|RETRACTED|RETRACTING|CORRECTION|CORRECTS|CORRECTED|"
    r"SUPERSEDES|SUPERSEDED|OVERTURNS|OVERTURNED|WITHDRAWN|WITHDRAWS|REPLACES|"
    r"QUALIFIES|QUALIFIED|QUALIFY|QUALIFYING)\b",
    re.IGNORECASE)
WINDOW = 60


def title_of(key: str, rest: str) -> str:
    """Slug-style headers keep their description inside the id token, leaving `rest` empty."""
    t = rest.strip().lstrip(":-\u2014 ").strip()
    if t:
        return t
    parts = key.split("-", 2)
    return parts[2].replace("-", " ") if len(parts) == 3 else ""


def parse(text: str) -> list[dict]:
    lines = text.splitlines()
    entries: list[dict] = []
    cur: dict | None = None
    for n, ln in enumerate(lines, start=1):
        m = HEAD.match(ln)
        if m:
            cur = {
                "key": m.group(2),
                "level": len(m.group(1)),
                "stem": int(EXP_ID.match(m.group(2)).group(1)),
                "line": n,
                "title": title_of(m.group(2), m.group(3)),
                "heading_ids": sorted({int(g) for g in EXP_ID.findall(ln)}),
                "is_continuation": False,
                "paths": [], "n_lines": 0, "body": [ln],
            }
            entries.append(cur)
            continue
        if cur is not None:
            if ANY_HEAD.match(ln):
                cur = None
                continue
            cur["n_lines"] += 1
            cur["body"].append(ln)
            for p in PATH.findall(ln):
                # `scripts/.../train.py` is prose eliding a directory, not a path on disk. Emitting
                # it puts a path in the index that nothing can ever resolve.
                if "..." in p or p in cur["paths"]:
                    continue
                cur["paths"].append(p)
    return entries


def amendment_edges(entries: list[dict]) -> dict[int, list[str]]:
    """base stem -> keys that amend it. One exact source and one heuristic one.

    Ids are matched on the whole entry and compared to verb positions by SPAN DISTANCE. Slicing a
    window out of the text first would cut ids mid-number, and `EXP-042` truncated to `EXP-0`
    parses as a phantom experiment zero.
    """
    first_line = {}
    for e in entries:
        first_line.setdefault(e["stem"], e["line"])

    edges: dict[int, set[str]] = {}
    evidence: dict[tuple[int, str], str] = {}
    seen: set[int] = set()
    for e in entries:
        # EXACT: MASTER-INFO's documented convention is that a reused id with `addendum` in the
        # header records a later finding under the same experiment.
        if e["stem"] in seen:
            e["is_continuation"] = True
            edges.setdefault(e["stem"], set()).add(e["key"])
        seen.add(e["stem"])

        # HEURISTIC: an amendment verb within WINDOW characters of another experiment's id.
        blob = "\n".join(e["body"])
        verbs = [(m.start(), m.end()) for m in AMEND_VERB.finditer(blob)]
        if not verbs:
            continue
        for im in EXP_ID.finditer(blob):
            base = int(im.group(1))
            if base == e["stem"]:
                continue
            # An entry cannot amend one that was not yet written. This drops every backwards edge,
            # including the reciprocal half of each pair two entries generate by discussing
            # each other.
            if base not in first_line or first_line[base] >= e["line"]:
                continue
            for vs, ve in verbs:
                if max(vs, im.start()) - min(ve, im.end()) > WINDOW:
                    continue
                # DIRECTION. "retracted BY EXP-244" names the CORRECTOR, not the corrected, so an
                # edge with that id as base points the wrong way. Three such edges made correct
                # entries look like uncorrected ones.
                between = blob[ve:im.start()] if ve <= im.start() else ""
                if re.match(r"^[\s,]*(by|in)\b", between, re.IGNORECASE):
                    continue
                # POSSESSIVE, and the apostrophe alone does NOT settle direction. "EXP-281's own
                # correction" makes it the AGENT; "RETRACTS EXP-218's dissociation" makes it the
                # OBJECT. What separates them is whether the id PRECEDES the verb. Keying on the
                # apostrophe alone dropped two true edges, EXP-218 and EXP-239.
                if blob[im.end():im.end() + 2] in ("'s", "\u2019s") and im.end() <= vs:
                    continue
                # A "Related:" or "Dependencies:" list names neighbours, not amendments. But such a
                # line CAN carry a real supersession in an id's own parenthetical, as in
                # "EXP-004 (pilot N=10, supersedes)". Measured: suppressing the whole line cost 3 of
                # 12 true edges on the labelled set. So inside those lines, keep an edge only when
                # the verb sits in the id's OWN trailing parenthetical.
                line_start = blob.rfind("\n", 0, im.start()) + 1
                if re.match(r"\s*(\*\*)?(Related|Dependencies)", blob[line_start:im.start()],
                            re.IGNORECASE):
                    tail = blob[im.end():im.end() + 70]
                    own_paren = re.match(r"\s*\([^)]*$", tail[:vs - im.end()]) if vs > im.end() else None
                    if not (own_paren and vs - im.end() <= 70):
                        continue
                lo, hi = min(vs, im.start()), max(ve, im.end())
                evidence[(base, e["key"])] = blob[max(0, lo - 25):hi + 25].replace("\n", " ")
                edges.setdefault(base, set()).add(e["key"])
                break
    return {k: sorted(v) for k, v in edges.items()}, evidence


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=SRC,
                    help="registry markdown to index (default: docs/MASTER-INFO.md)")
    args = ap.parse_args()

    text = args.src.read_text(errors="replace")
    entries = parse(text)

    # COUNT THE SOURCE INDEPENDENTLY, DO NOT TRUST THE PARSE. A regex that silently stops matching
    # produces a shorter index that looks exactly like a complete one, which is how the first
    # version of this script dropped 75 entries without ever failing.
    expected = len(re.findall(r"(?m)^#{2,3} EXP-\d", text))
    if len(entries) != expected:
        raise SystemExit(f"parsed {len(entries)} entries but the source has {expected} "
                         f"'^#{{2,3}} EXP-<digit>' headers; the header regex is not matching all "
                         f"of them.")

    edges, evidence = amendment_edges(entries)
    by_stem: dict[int, list[dict]] = {}
    for e in entries:
        by_stem.setdefault(e["stem"], []).append(e)

    lvl2 = sum(1 for e in entries if e["level"] == 2)
    conts = sum(1 for e in entries if e["is_continuation"])
    thin = [e for e in entries if not e["title"] or e["n_lines"] < 2]
    print(f"{len(entries)} entries registered in {args.src.name} "
          f"({lvl2} at '##', {len(entries)-lvl2} at '###'), {len(by_stem)} distinct ids")
    print(f"  continuations (addenda / reused ids): {conts}")
    print(f"  ids carrying an amendment link: {len(edges)}")
    print(f"  with at least one named artifact path: {sum(1 for e in entries if e['paths'])}")
    print(f"  thin entries (no title or under 2 lines): {len(thin)}"
          + (f" -> {[e['key'] for e in thin][:8]}" if thin else ""))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "n_entries": len(entries), "n_distinct_ids": len(by_stem), "source": str(args.src),
        "amendment_edges": {str(k): v for k, v in edges.items()},
        "amendment_evidence": {f"{b}<-{a}": t for (b, a), t in sorted(evidence.items())},
        "entries": [{k: v for k, v in e.items() if k != "body"} for e in entries],
    }, indent=2))

    md = ["# Experiment index (generated, do not hand-edit)",
          "",
          f"Every entry registered in `{args.src.relative_to(ROOT)}`: {len(entries)} entries at "
          f"`##` and `###` combined, under {len(by_stem)} distinct ids.",
          "",
          "**Use this before asserting that a result does NOT exist.** The control doc is a summary "
          "and its silences are not absences; four wrong statements in three days came from reading "
          "it that way.",
          "",
          "**Read every row for an id, not the first one.** Ids are reused deliberately for "
          f"addenda and multi-part experiments, and {conts} of these entries are continuations, "
          "each listed as its own row under the id it continues.",
          "",
          "**The `later entries to read` column is a pointer, not a verdict.** It names every "
          "later entry that mentions this id within "
          f"{WINDOW} characters of a word like retracts, corrects, supersedes or overturns. Some "
          "of those are retractions, some are re-runs, and some are the word appearing inside an "
          "artifact name. The text that triggered each link is in "
          "`outputs/canonical/experiment_index.json` under `amendment_evidence`, so checking one "
          "is a single lookup. A blank cell means nothing was detected, not that nothing exists.",
          "",
          "Regenerate with `scripts/audit/build_experiment_index.py`.",
          "",
          "| id | lvl | title | later entries to read | artifacts named |", "|---|---|---|---|---|"]
    for stem in sorted(by_stem):
        for e in by_stem[stem]:
            t = e["title"].replace("|", "\\|")[:150]
            if e["is_continuation"]:
                t = "(continuation) " + t
            am = ", ".join(edges.get(stem, []))
            pth = ", ".join(f"`{p}`" for p in e["paths"][:3])
            if len(e["paths"]) > 3:
                pth += f" (+{len(e['paths'])-3})"
            md.append(f"| {e['key']} | {e['level']} | {t} | {am} | {pth} |")
    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"\nwrote {OUT_MD}\nwrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
