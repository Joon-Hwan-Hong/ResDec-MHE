#!/usr/bin/env python
"""What the artifacts measured that the prose does not report.

WHY. A Results section quotes a point estimate and leaves the interval, the null, the per-fold
spread and the per-donor distribution sitting in the same JSON object. Some of that is right,
because a manuscript is not a data dump. Some of it is a claim reported without its
uncertainty, which is a different thing.

This reads every artifact the number ledger points at, finds the SIBLING fields of each key the
prose uses, and classifies what was left behind. It decides nothing. It exists so the choice of
which dimension to report is made deliberately rather than by whichever field was easiest to
quote.

    dimension_audit.py                  # what is available and unused, by kind
    dimension_audit.py --artifact PATH  # everything one artifact holds beside what is quoted
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

# What a sibling field is FOR. The manuscript's obligation differs by kind, which is why they
# are separated rather than counted together.
KINDS = {
    "interval": (r"ci9?5?|conf|interval|lower|upper|q025|q975|_lo$|_hi$|hdi",
                 "an interval on a point estimate the prose already quotes"),
    "null": (r"null|perm|shuffle|floor|chance|random_|control",
             "the null or control the estimate was measured against"),
    "spread": (r"_sd$|_std$|stderr|se$|_var$|iqr|q25|q75|mad|spread",
               "the dispersion of the estimate"),
    "per_fold": (r"per_fold|by_fold|fold\d|per_seed|by_seed|seed\d",
                 "the fold or seed level values behind a mean"),
    "n": (r"^n$|^n_|_n$|n_donors|n_used|sample_size|df$",
          "the denominator"),
    "p": (r"^p$|_p$|p_value|pval|q_bh|q_|fdr|padj",
          "the test statistic beside the effect"),
    "effect": (r"effect|delta|margin|gap|diff|ratio|fold_change|z$|_z$",
               "a second effect measure on the same comparison"),
    "power": (r"detect|power|resolv|mde",
              "what the design could have resolved"),
}


def classify(field: str) -> str | None:
    low = field.lower()
    for kind, (pat, _) in KINDS.items():
        if re.search(pat, low):
            return kind
    return None


def container(blob, key: list[str]):
    """The object holding the quoted key, so its siblings can be read."""
    cur = blob
    for k in key[:-1]:
        cur = cur[int(k)] if isinstance(cur, list) else cur[k]
    return cur


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifact", help="report one artifact in full")
    ap.add_argument("--kind", help="report only this kind of unused dimension")
    a = ap.parse_args()

    ledger = json.loads(LEDGER.read_text())
    # Not every entry names an artifact. A literature-sourced value carries a DOI and no key path,
    # and `__context__` holds the occurrence-scoped bindings as a value-to-list map rather than an
    # entry. Both belong in the ledger and neither has a sibling structure to audit.
    used = defaultdict(set)
    for value, e in ledger.items():
        if value == "__context__":
            for cands in e.values():
                for c in cands:
                    if "artifact" in c:
                        used[c["artifact"]].add(".".join(str(k) for k in c["key"]))
            continue
        if "artifact" not in e:
            continue
        used[e["artifact"]].add(".".join(str(k) for k in e["key"]))

    unused = defaultdict(list)
    for artifact, keys in sorted(used.items()):
        p = ROOT / artifact
        if not p.exists():
            continue
        try:
            blob = json.loads(p.read_text())
        except Exception:                                     # noqa: BLE001
            continue
        if a.artifact and a.artifact not in artifact:
            continue
        for kpath in sorted(keys):
            key = kpath.split(".")
            try:
                sibs = container(blob, key)
            except Exception:                                 # noqa: BLE001
                continue
            if not isinstance(sibs, dict):
                continue
            quoted = key[-1]
            for name, val in sibs.items():
                if name == quoted or isinstance(val, (dict, list)):
                    continue
                kind = classify(name)
                if kind and (not a.kind or kind == a.kind):
                    unused[kind].append((artifact.split("/")[-1], kpath, name, val))

    if a.artifact:
        for kind in sorted(unused):
            print(f"\n{kind.upper()}  ({KINDS[kind][1]})")
            for art, kpath, name, val in unused[kind]:
                print(f"    {kpath}  ->  {name} = {json.dumps(val)[:60]}")
        return 0

    print(f"{len(ledger)} numbers in the manuscript, drawn from {len(used)} artifacts.\n")
    print("DIMENSIONS THE ARTIFACTS HOLD BESIDE WHAT THE PROSE QUOTES\n")
    for kind in sorted(unused, key=lambda k: -len(unused[k])):
        rows = unused[kind]
        arts = sorted({r[0] for r in rows})
        print(f"  {kind:9} {len(rows):4} field(s) across {len(arts)} artifact(s)"
              f"   [{KINDS[kind][1]}]")
        for art, kpath, name, val in rows[:4]:
            print(f"      {art[:44]:46} {kpath.split('.')[-1]} -> {name} = {json.dumps(val)[:34]}")
        if len(rows) > 4:
            print(f"      ... {len(rows) - 4} more")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
