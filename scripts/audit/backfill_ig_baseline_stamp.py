"""Backfill the `ig_baseline` provenance key onto artifacts that predate it, from EVIDENCE.

WHY THIS IS NEEDED. `ig_baseline` is now stamped on every attribution summary, and the trio
producer's arm guard refuses an IG npz whose reference point differs from the run's. A missing key
reads as `zeros`, which is correct for every artifact written before the flag existed. **But the
donor-mean artifacts produced on 2026-08-21 also predate the stamp**, so they read as `zeros` too and
would be refused as a comparison axis, or worse, silently treated as a zero-baseline arm.

WHY IT READS THE LOG INSTEAD OF THE PATH. The obvious shortcut is to stamp anything under a directory
whose name contains "donormean". That is assuming the answer from a filename I chose myself. Each run
logged `fold N: donor-mean IG baseline over M/M training donors`, which is the producer stating what
it actually did, so that line is the evidence and its absence is a refusal. A directory whose log
cannot be found is REPORTED and skipped, never guessed.

WHAT IT REFUSES:
  * a summary that already carries `ig_baseline` (nothing to backfill; never overwrite provenance)
  * a run log that does not confirm the donor-mean reference on EVERY fold it ran
  * a missing log

DRY RUN BY DEFAULT. Editing artifacts after the fact is a provenance smell even when correct, so the
default prints what it would do and writes nothing. `--apply` is required to write, and every write is
recorded with the log line that justified it.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
EVID = ROOT / ".scratchpad/evidence"
SUMMARIES = ("composite_attribution_summary.json", "composite_attribution_summary_absfirst.json")

# (artifact directory, the run log that produced it). Explicit rather than globbed: a glob would
# happily pair a directory with a log that did not produce it.
PAIRS: tuple[tuple[str, str], ...] = (
    # NOTE the log name: this arm's log is `ig_donormean.log`, not `rosmap_donormean.log`. The
    # first draft of this table guessed the latter and the evidence check REFUSED the most
    # load-bearing artifact in the set rather than stamping it. That refusal is the design
    # working; do not "fix" it by loosening the check.
    ("outputs/audit_ig_baseline/captum_ig_donormean", "ig_donormean.log"),
    ("outputs/audit_ig_baseline/captum_ig_donormean_shuffle_gene_axis_shuffle_gene_axis",
     "rosmap_donormean_shuffle.log"),
    ("outputs/audit_ig_baseline/captum_ig_donormean_matchedfloor_shuffle_gene_axis",
     "rosmap_matchedfloor.log"),
    ("outputs/audit_ig_baseline/seaad_donormean/MEC", "seaad_mec_donormean.log"),
    ("outputs/audit_ig_baseline/seaad_donormean_shuffle/MEC_shuffle_gene_axis",
     "seaad_mec_donormean_shuffle.log"),
    ("outputs/audit_ig_baseline/seaad_donormean_matchedfloor/MEC_shuffle_gene_axis",
     "seaad_mec_matchedfloor.log"),
)
# the nine grid regions, whose logs follow one naming scheme
for _r in ("DFC", "MTG", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"):
    PAIRS += (
        (f"outputs/audit_ig_baseline/seaad_donormean/{_r}", f"grid_{_r}_obs.log"),
        (f"outputs/audit_ig_baseline/seaad_donormean_matchedfloor/{_r}_shuffle_gene_axis",
         f"grid_{_r}_floor.log"),
    )

CONFIRM = re.compile(r"fold (\d+): donor-mean IG baseline over (\d+)/(\d+) training donors")


def evidence(log: Path) -> tuple[bool, str]:
    """Does this log prove every fold used a donor-mean reference over its FULL training set?"""
    if not log.is_file():
        return False, f"no log at {log}"
    hits = CONFIRM.findall(log.read_text(errors="replace"))
    if not hits:
        return False, "log carries no donor-mean baseline line"
    partial = [h for h in hits if h[1] != h[2]]
    if partial:
        return False, f"log shows a PARTIAL training set on fold(s) {[h[0] for h in partial]}"
    return True, f"{len(hits)} fold(s) confirmed, full training set on each"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--apply", action="store_true",
                    help="Write the key. Without this the script only reports what it would do, "
                         "because editing an artifact's provenance after the fact should be a "
                         "deliberate act rather than a side effect of running a check.")
    a = ap.parse_args()

    wrote = skipped = already = refused = 0
    for rel, log_name in PAIRS:
        d = ROOT / rel
        if not d.is_dir():
            continue
        ok, why = evidence(EVID / log_name)
        if not ok:
            print(f"REFUSED  {rel}\n         {why}")
            refused += 1
            continue
        for name in SUMMARIES:
            p = d / name
            if not p.is_file():
                continue
            s = json.loads(p.read_text())
            if "ig_baseline" in s:
                print(f"already  {rel}/{name}: {s['ig_baseline']!r}")
                already += 1
                continue
            if a.apply:
                s["ig_baseline"] = "donor_mean"
                p.write_text(json.dumps(s, indent=2))
                print(f"WROTE    {rel}/{name}  ({why})")
                wrote += 1
            else:
                print(f"would    {rel}/{name}  ({why})")
                skipped += 1

    print(f"\n{'APPLIED' if a.apply else 'DRY RUN'}: wrote {wrote}, would-write {skipped}, "
          f"already stamped {already}, refused {refused}")
    if not a.apply and skipped:
        print("Re-run with --apply to write.")
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
