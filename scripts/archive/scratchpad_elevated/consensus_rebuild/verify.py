"""#433: is the full-roster widening INERT on every value the deployed artifacts carry?

The change widens ``ranks``/``top5_counts`` from the 10 DISPLAY rows to the full
roster and adds roster accounting. The claim is that it changes no value a
narrower emission carried, and moves no plotted row.

That claim is about pure widening, so the instrument is EXACT equality on the
PARSED CONTENT (never bytes: key order and json float repr are not the claim).

Design: the 10 SEA-AD regions are MATCHED CONTROLS. They differ from their
deployed artifact in exactly one variable, my code change, so any inequality
there is my defect. ROSMAP differs in TWO (my change + the stale Wasserstein
input, D256 defect 3), which is why it cannot be used to test inertness and is
reported separately.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.interpretability.make_consensus_heatmap_figure import (  # noqa: E402
    compute_consensus,
    resolve_method_json_paths,
)

SEAAD = ROOT / "outputs/replication/seaad/interpretability"
ROSMAP_ART = ROOT / "outputs/canonical/interpretability/figures/consensus_heatmap"
REGIONS = ["DFC", "MTG", "MEC", "V1C", "ITG", "AnG", "STG", "FI", "HIP", "LEC"]


def compare(old: dict, new: dict, label: str) -> list[str]:
    """Exact-equality diffs on every value the OLD artifact carried."""
    bad = []
    if old["row_cts"] != new["row_cts"]:
        bad.append(f"row_cts MOVED\n    old={old['row_cts']}\n    new={new['row_cts']}")
    for ct, v in old.get("top5_counts", {}).items():
        if ct not in new["top5_counts"]:
            bad.append(f"top5_counts DROPPED {ct!r}")
        elif new["top5_counts"][ct] != v:
            bad.append(f"top5_counts[{ct!r}] {v} -> {new['top5_counts'][ct]}")
    for ct, per_m in old.get("ranks", {}).items():
        if ct not in new["ranks"]:
            bad.append(f"ranks DROPPED {ct!r}")
            continue
        for m, r in per_m.items():
            if new["ranks"][ct].get(m, "MISSING") != r:
                bad.append(f"ranks[{ct!r}][{m!r}] {r} -> {new['ranks'][ct].get(m,'MISSING')}")
    return bad


def main() -> int:
    print("=== MATCHED CONTROLS: 10 SEA-AD regions, one variable changed (my code) ===")
    n_ok = 0
    newinfo = {}
    for reg in REGIONS:
        art = SEAAD / reg / "figures/consensus_heatmap/consensus_heatmap_data.json"
        if not art.exists():
            print(f"  {reg:<5} artifact MISSING")
            continue
        old = json.loads(art.read_text())
        try:
            new = compute_consensus(
                resolve_method_json_paths("seaad", reg), 10, cohort="seaad", region=reg
            )
        except Exception as e:  # noqa: BLE001
            print(f"  {reg:<5} RECOMPUTE FAILED: {type(e).__name__}: {e}")
            continue
        bad = compare(old, new, reg)
        newinfo[reg] = new
        if bad:
            print(f"  {reg:<5} *** {len(bad)} DIFFERENCE(S) — my change is NOT inert")
            for b in bad[:6]:
                print(f"          {b}")
        else:
            n_ok += 1
            print(f"  {reg:<5} inert: row_cts and every shared value identical "
                  f"({len(old.get('top5_counts', {}))} counts, "
                  f"{len(old.get('ranks', {}))} rank rows checked)")
    print(f"\n  {n_ok}/{len(REGIONS)} regions exactly reproduce their deployed values.")

    print("\n=== WHAT THE WIDENING NEWLY EXPOSES (per region) ===")
    print(f"{'region':<7}{'roster':>8}{'any vote':>10}{'shown':>7}{'hidden':>8}"
          f"{'placements':>13}   hidden cell types")
    for reg, new in newinfo.items():
        hid = new["hidden_voting_cts"]
        print(f"{reg:<7}{new['n_full_roster']:>8}{new['n_cts_with_any_vote']:>10}"
              f"{new['n_display_rows']:>7}{new['n_hidden_voting_cts']:>8}"
              f"{new['n_placements_shown']:>6}/{new['n_placements_total']:<6}   "
              + ", ".join(f"{k} ({v})" for k, v in hid.items()))

    print("\n=== ROSMAP: differs in TWO variables, reported not tested ===")
    old = json.loads((ROSMAP_ART / "consensus_heatmap_data.json").read_text())
    new = compute_consensus(resolve_method_json_paths("rosmap"), 10, cohort="rosmap")
    bad = compare(old, new, "rosmap")
    print(f"  deployed row_cts ({len(old['row_cts'])}): {old['row_cts']}")
    print(f"  rebuilt  row_cts ({len(new['row_cts'])}): {new['row_cts']}")
    print(f"  n_full_roster={new['n_full_roster']}  n_cts_with_any_vote="
          f"{new['n_cts_with_any_vote']}  placements="
          f"{new['n_placements_shown']}/{new['n_placements_total']}")
    print(f"  hidden voting cell types: {new['hidden_voting_cts']}")
    print(f"  differences vs deployed: {len(bad)}")
    for b in bad:
        print(f"    {b}")
    print("\n  Any difference here is the STALE WASSERSTEIN (D256 defect 3) plus the")
    print("  widening, NOT evidence about inertness — the SEA-AD block above tests that.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
