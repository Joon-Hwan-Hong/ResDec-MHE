"""Audit the CCC manifest's `tested` count against what is actually testable.

`run_ccc_moderation.py:142` defines `_UNTESTED_STATUSES = ("too_sparse", "too_few_subjects")`, and
lines 552 and 847 build `tested_mask` as the complement of that pair. So a channel counts as TESTED
whenever its status is `ok`, `perm_unreliable`, OR `ill_conditioned`:

  ill_conditioned   observed beta_int is non-finite; p_perm is NaN; the channel is not in the FDR
                    set at all. It is unambiguously NOT tested.
  perm_unreliable   fewer than 100 finite permutation draws. p_perm and the q-values ARE kept and
                    DO enter FDR, so this one is a judgement call, not a plain bug: the channel was
                    tested, but by an instrument whose denominator is below the reliability floor.

This script does not pick the definition. It reports all three counts per region and per arm so the
size of the gap decides whether any published rate moves:

  manifest_tested   what the artifact says (ok + perm_unreliable + ill_conditioned)
  testable_strict   ok only
  in_fdr_set        ok + perm_unreliable (channels with a finite p_perm that reached FDR)

It also recomputes `significant / tested` under each denominator, because a rate is only as sound
as the denominator named beside it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
OUT = Path(__file__).resolve().parent / "tested_denominator_audit.json"

ARMS = {
    "rosmap_shipped": ROOT / "outputs/canonical/ccc_moderation",
    "seaad_uncorrected_shipped": ROOT / "outputs/replication/seaad/ccc_moderation",
    "seaad_copath_corrected": ROOT / "outputs/replication/seaad_copath/ccc_moderation",
}


def audit_dir(d: Path) -> dict | None:
    pc = d / "per_channel.csv"
    mf = d / "manifest.json"
    if not pc.exists():
        return None
    df = pd.read_csv(pc, low_memory=False)
    counts = df["status"].value_counts().to_dict()
    n_ok = int(counts.get("ok", 0))
    n_unrel = int(counts.get("perm_unreliable", 0))
    n_ill = int(counts.get("ill_conditioned", 0))
    manifest_tested = n_ok + n_unrel + n_ill
    rec: dict = {
        "status_breakdown": {str(k): int(v) for k, v in counts.items()},
        "manifest_tested_recomputed": manifest_tested,
        "testable_strict_ok_only": n_ok,
        "in_fdr_set_ok_plus_unreliable": n_ok + n_unrel,
        "inflation_vs_strict": manifest_tested - n_ok,
        "inflation_vs_fdr_set": manifest_tested - (n_ok + n_unrel),
        "n_rows": int(len(df)),
    }
    if mf.exists():
        m = json.loads(mf.read_text())
        ch = m.get("channels", {})
        rec["manifest_tested_as_written"] = ch.get("tested")
        rec["manifest_significant_as_written"] = ch.get("significant")
        rec["manifest_in_scope"] = ch.get("in_scope")
        rec["manifest_matches_recompute"] = ch.get("tested") == manifest_tested
        rec["region"] = m.get("provenance", {}).get("region")
        rec["outcome_construct"] = m.get("provenance", {}).get("outcome_construct")
        rec["n_min"] = m.get("parameters", {}).get("n_min")
        sig = ch.get("significant")
        if sig is not None:
            rec["rate_on_manifest_tested"] = (
                round(sig / manifest_tested, 5) if manifest_tested else None
            )
            rec["rate_on_strict"] = round(sig / n_ok, 5) if n_ok else None
            rec["rate_on_fdr_set"] = (
                round(sig / (n_ok + n_unrel), 5) if (n_ok + n_unrel) else None
            )
    return rec


def main() -> None:
    report: dict[str, object] = {}
    for arm, base in ARMS.items():
        if not base.exists():
            report[arm] = {"missing": str(base)}
            continue
        entries: dict[str, object] = {}
        top = audit_dir(base)
        if top is not None:
            entries["<root>"] = top
        for sub in sorted(p for p in base.iterdir() if p.is_dir()):
            r = audit_dir(sub)
            if r is not None:
                entries[sub.name] = r
        report[arm] = entries
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
