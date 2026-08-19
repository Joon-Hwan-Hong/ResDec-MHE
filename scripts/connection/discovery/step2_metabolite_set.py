"""STEP 2 of Build D. Turn the brain axis into a metabolite set using ONLY external annotation.

THE TRAP THIS SCRIPT EXISTS TO AVOID. If the metabolite set were picked by looking at which serum
features correlate with the resilience residual, the held-out test in step 3 would be a rediscovery
of its own selection and worth nothing. So this script never opens the residual. It reads the brain
axis from step 1, the KEGG records downloaded by fetch_kegg.sh, and the Metabolon chemical
annotation sheet. That is the whole input list.

WHAT STEP 1 MEASURED, and what it forces this script to do. Three of 67 SRM proteins track the
residual after Benjamini-Hochberg on 487 training donors: VGF (r +0.2729), IGFBP5 (r -0.2252) and
SYT12 (r +0.1788), with STX1A just outside at q 0.0503. Two of the three, VGF and SYT12, are also
among the eight proteins whose brain levels serum predicts out of sample (EXP-171). The axis the
tissue names is therefore NEUROSECRETORY AND PRESYNAPTIC VESICULAR, not a metabolic-enzyme axis.

AND A MEASURED NEGATIVE THAT SHAPES THE RULE. A Fisher test of KEGG map membership among the axis
genes against the 67-protein panel as background finds NOTHING enriched: the synaptic vesicle cycle
is 1 of 9 axis genes against 9 of 64 panel genes, p 0.77. That is a property of the panel, which was
curated to be synaptic, and not evidence against the axis. It does mean a statistical
pathway-enrichment rule is unavailable here, so the mapping rests on NAMED membership of specific
axis proteins in specific KEGG maps. Stated plainly because it is the weakest link in the build.

THE FROZEN RULE, three pre-specified sets, all built, all tested, BH across the three.

  Set N, narrow.  Metabolon features whose KEGG compound id belongs to hsa04721, Synaptic vesicle
                  cycle. Brain warrant: SYT12 is a synaptotagmin and STX1A a syntaxin of that
                  cycle; SYT1, SV2B and STX4 from the cross-tissue eight are the same machinery.
                  The compound roster is KEGG's, downloaded, not chosen here.
  Set W, wide.    Metabolon features whose KEGG compound id belongs to hsa04080, Neuroactive
                  ligand-receptor interaction. Brain warrant: VGF is the tissue's strongest
                  resilience-tracking protein and hsa04080 is its ONLY KEGG pathway membership.
  Set S, sub-pathway expansion. Every Metabolon feature sharing a SUB_PATHWAY with a member of
                  N or W. Brain warrant identical; the external annotation doing the expanding is
                  Metabolon's own SUB_PATHWAY column, not a judgement made here.

IGFBP5 is a step-1 survivor that KEGG places in no pathway at all. It therefore contributes no
metabolite, and none is invented for it.

Output is a frozen JSON carrying, per metabolite, the CHEM_ID, name, KEGG and HMDB ids, the
Metabolon pathway labels, and the exact reason it is in the set.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from common import KEGG_DIR, RESULTS, load_serum  # noqa: E402

ANCHOR_MAPS = {
    "hsa04721": "Synaptic vesicle cycle",
    "hsa04080": "Neuroactive ligand-receptor interaction",
}
SET_OF_MAP = {"hsa04721": "N_synaptic_vesicle_cycle", "hsa04080": "W_neuroactive_ligand"}


def map_compounds(map_id: str) -> dict[str, str]:
    """COMPOUND block of a downloaded KEGG record: compound id -> compound name."""
    out: dict[str, str] = {}
    in_block = False
    for line in (KEGG_DIR / f"{map_id}.txt").read_text().splitlines():
        if line.startswith("COMPOUND"):
            in_block = True
            line = line[8:]
        elif in_block and line[:1].strip():
            break
        if in_block:
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and parts[0].startswith("C"):
                out[parts[0]] = parts[1].strip()
    return out


def main() -> None:
    axis = json.loads((RESULTS / "step1_brain_axis.json").read_text())
    mb, feat, ann = load_serum()
    ann = ann.set_index("CHEM_ID")

    kegg_of: dict[str, list[str]] = {}
    for chem in feat:
        v = ann["KEGG"].get(chem)
        if isinstance(v, str) and v.strip() and v.strip().lower() != "nan":
            kegg_of[chem] = [t.strip() for t in v.replace(";", ",").split(",") if t.strip()]
    print(f"Metabolon features: {len(feat)} | carrying a KEGG id: {len(kegg_of)}", flush=True)

    rows: dict[str, dict] = {}
    for map_id, map_name in ANCHOR_MAPS.items():
        cpds = map_compounds(map_id)
        print(f"{map_id} {map_name}: {len(cpds)} KEGG compounds", flush=True)
        for chem, ids in kegg_of.items():
            hit = [c for c in ids if c in cpds]
            if not hit:
                continue
            r = rows.setdefault(
                chem,
                {
                    "chem_id": chem,
                    "chemical_name": str(ann["CHEMICAL_NAME"].get(chem)),
                    "super_pathway": str(ann["SUPER_PATHWAY"].get(chem)),
                    "sub_pathway": str(ann["SUB_PATHWAY"].get(chem)),
                    "kegg": ",".join(ids),
                    "hmdb": str(ann["HMDB"].get(chem)),
                    "sets": [],
                    "provenance": [],
                },
            )
            tag = SET_OF_MAP[map_id]
            if tag not in r["sets"]:
                r["sets"].append(tag)
            for c in hit:
                r["provenance"].append(
                    f"KEGG compound {c} ({cpds[c]}) is a member of {map_id} {map_name}"
                )

    anchors = sorted(rows)
    anchor_subs = sorted(
        {rows[c]["sub_pathway"] for c in anchors if rows[c]["sub_pathway"] not in ("nan", "None", "")}
    )
    print(f"\nanchor metabolites (N or W): {len(anchors)}")
    print(f"SUB_PATHWAYs they occupy: {len(anchor_subs)} -> {anchor_subs}", flush=True)

    for chem in feat:
        sub = str(ann["SUB_PATHWAY"].get(chem))
        if sub not in anchor_subs:
            continue
        pulled_by = sorted({rows[a]["chemical_name"] for a in anchors if rows[a]["sub_pathway"] == sub})
        r = rows.setdefault(
            chem,
            {
                "chem_id": chem,
                "chemical_name": str(ann["CHEMICAL_NAME"].get(chem)),
                "super_pathway": str(ann["SUPER_PATHWAY"].get(chem)),
                "sub_pathway": sub,
                "kegg": ",".join(kegg_of.get(chem, [])),
                "hmdb": str(ann["HMDB"].get(chem)),
                "sets": [],
                "provenance": [],
            },
        )
        if "S_sub_pathway_expansion" not in r["sets"]:
            r["sets"].append("S_sub_pathway_expansion")
        r["provenance"].append(
            f"Metabolon SUB_PATHWAY '{sub}' contains the anchor metabolite(s) {', '.join(pulled_by)}"
        )

    sets = {
        "N_synaptic_vesicle_cycle": sorted(c for c, r in rows.items() if "N_synaptic_vesicle_cycle" in r["sets"]),
        "W_neuroactive_ligand": sorted(c for c, r in rows.items() if "W_neuroactive_ligand" in r["sets"]),
        "S_sub_pathway_expansion": sorted(c for c, r in rows.items() if "S_sub_pathway_expansion" in r["sets"]),
    }
    for k, v in sets.items():
        print(f"\n=== {k}: {len(v)} metabolites")
        if k != "S_sub_pathway_expansion":
            for c in v:
                r = rows[c]
                print(f"   {c:>6s} {r['chemical_name'][:44]:46s} {r['sub_pathway'][:34]:36s} {r['kegg']}")
        else:
            by_sub: dict[str, int] = {}
            for c in v:
                by_sub[rows[c]["sub_pathway"]] = by_sub.get(rows[c]["sub_pathway"], 0) + 1
            for s, n in sorted(by_sub.items(), key=lambda kv: -kv[1]):
                print(f"   {n:4d}  {s}")

    payload = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "axis_proteins": axis["axis_proteins"],
        "axis_enrichment_note": (
            "KEGG map membership among the axis genes is NOT enriched over the 67-protein SRM panel "
            "background (synaptic vesicle cycle 1/9 axis vs 9/64 panel, Fisher p 0.77), because the "
            "panel was curated to be synaptic. The map choice is by named membership of specific "
            "axis proteins, not by an enrichment statistic."
        ),
        "anchor_maps": ANCHOR_MAPS,
        "n_features_total": len(feat),
        "n_features_with_kegg": len(kegg_of),
        "sets": {k: v for k, v in sets.items()},
        "set_sizes": {k: len(v) for k, v in sets.items()},
        "metabolites": {c: rows[c] for c in sorted(rows)},
    }
    out = RESULTS / "step2_metabolite_set.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out}")


main()
