"""STEP 1 of Build D. Ask the POST-MORTEM TISSUE which biology matters, using no blood at all.

THE QUESTION THIS STEP ANSWERS. Among the 67 proteins measured by targeted LC-SRM in post-mortem
DLPFC, which ones track the resilience residual? The answer is the DISCOVERY INSTRUMENT: it is what
licenses reading one small, pre-specified corner of the serum panel instead of all 1,568 features.

WHAT IS AND IS NOT IN THIS STEP. Brain protein levels and the residual, on TRAINING donors only.
The serum matrix is never opened here, so nothing that happens downstream can be a rediscovery of a
serum-outcome correlation. That separation is the entire point of the build and it is enforced by
running this as its own script with its own output file.

DESIGN. Pearson correlation of each protein against the residual on the in-cohort donors who have
SRM, pairwise-complete. A permuted null over donors, shared across proteins so the panel-wide
comparison is against one null, and Benjamini-Hochberg across the 67. The residual is built from
src/data/residualization.py with the copath_all axes and fitted on the in-cohort donors only.

WHAT EACH OUTCOME MEANS, written before the run.
  * Several proteins survive and they concentrate in one functional family -> the tissue names an
    axis, and step 2 may map that axis to metabolites through an external annotation.
  * Several survive but scatter across unrelated families -> there is no axis to map, and the build
    should report that rather than invent a family.
  * None survives -> the discovery instrument is blunt at this n, and the pre-specified serum test
    has no brain-side warrant. Say so and stop.

The functional label attached to each protein is KEGG membership, an EXTERNAL annotation downloaded
from the KEGG REST API, never a judgement made while looking at the correlations.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from common import (  # noqa: E402
    KEGG_DIR,
    RESULTS,
    SEED,
    bh,
    cohort_ids,
    load_srm,
    metadata,
    residual_target,
)

N_PERM = 2000
# The SRM panel names two measured species that are peptides rather than gene products. The alias is
# an annotation fact, recorded here so the KEGG mapping in step 2 is reproducible.
SRM_GENE_ALIAS = {"bA": "APP", "bA38": "APP", "tau_AT8": "MAPT", "tau_AT8_s202": "MAPT"}


def kegg_pathway_genes(map_id: str) -> set[str]:
    """Gene symbols of one KEGG pathway, parsed from the record fetched by fetch_kegg.sh."""
    text = (KEGG_DIR / f"{map_id}.txt").read_text().splitlines()
    symbols: set[str] = set()
    in_gene = False
    for line in text:
        if line.startswith("GENE"):
            in_gene = True
            line = line[4:]
        elif in_gene and line[:1].strip():
            break
        if in_gene:
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and ";" in parts[1]:
                symbols.add(parts[1].split(";")[0].strip())
    return symbols


def main() -> None:
    rng = np.random.default_rng(SEED)
    coh = cohort_ids()
    sr, proteins = load_srm()
    md = metadata()

    donors = [i for i in sr.index if i in set(md["ROSMAP_IndividualID"])]
    train_ids = {i for i in donors if i in coh}
    tmap = residual_target(donors, train_ids)
    train = [i for i in donors if i in train_ids and np.isfinite(tmap.get(i, np.nan))]
    y = np.array([tmap[i] for i in train])
    print(
        f"SRM donors mapped to metadata: {len(donors)} | in-cohort with a finite residual: {len(train)}",
        flush=True,
    )
    print(f"residual on those {len(train)} donors: mean {y.mean():+.4f} sd {y.std(ddof=1):.4f}", flush=True)

    perms = np.array([rng.permutation(len(train)) for _ in range(N_PERM)])
    rows = []
    for c in proteins:
        v = pd.to_numeric(sr.loc[train, c], errors="coerce").to_numpy(float)
        m = np.isfinite(v)
        if m.sum() < 100:
            continue
        r = float(stats.pearsonr(v[m], y[m])[0])
        # permute the residual, keep the protein's own missingness pattern fixed
        null = np.array([float(stats.pearsonr(v[m], y[p][m])[0]) for p in perms])
        p_two = (int((np.abs(null) >= abs(r)).sum()) + 1) / (N_PERM + 1)
        rows.append(
            {
                "protein": c,
                "n": int(m.sum()),
                "r": round(r, 4),
                "z": round(float((r - null.mean()) / null.std(ddof=1)), 3),
                "p_perm": round(p_two, 4),
            }
        )

    q = bh([x["p_perm"] for x in rows])
    for i, x in enumerate(rows):
        x["q_BH"] = round(float(q[i]), 4)
    rows.sort(key=lambda x: -abs(x["r"]))

    sv_genes = kegg_pathway_genes("hsa04721")
    snare_genes = kegg_pathway_genes("hsa04130")
    for x in rows:
        g = SRM_GENE_ALIAS.get(x["protein"], x["protein"])
        x["gene"] = g
        x["kegg_hsa04721_synaptic_vesicle_cycle"] = g in sv_genes
        x["kegg_hsa04130_snare_vesicular_transport"] = g in snare_genes

    hits = [x for x in rows if x["q_BH"] < 0.05]
    print(f"\n=== SRM brain protein vs resilience residual, {len(rows)} proteins, BH across all ===")
    print(f"{'protein':14s} {'n':>4s} {'r':>8s} {'z':>7s} {'p_perm':>7s} {'q_BH':>7s}  KEGG")
    for x in rows[:24]:
        tag = []
        if x["kegg_hsa04721_synaptic_vesicle_cycle"]:
            tag.append("SVcycle")
        if x["kegg_hsa04130_snare_vesicular_transport"]:
            tag.append("SNARE")
        star = " *" if x["q_BH"] < 0.05 else "  "
        print(
            f"{x['protein'][:13]:14s} {x['n']:4d} {x['r']:+8.4f} {x['z']:+7.2f} "
            f"{x['p_perm']:7.4f} {x['q_BH']:7.4f}{star} {','.join(tag)}"
        )
    print(f"\n  surviving BH q<0.05: {len(hits)} of {len(rows)}", flush=True)

    # Enrichment of the surviving set for the synaptic vesicle cycle, against the panel base rate.
    def fisher(flag: str) -> dict:
        a = sum(1 for x in hits if x[flag])
        b = len(hits) - a
        c = sum(1 for x in rows if x[flag]) - a
        d = len(rows) - len(hits) - c
        odds, p = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
        return {
            "in_hits": a, "hits_total": len(hits),
            "in_panel": a + c, "panel_total": len(rows),
            "odds_ratio": None if not np.isfinite(odds) else round(float(odds), 4),
            "p_fisher_greater": round(float(p), 5),
        }

    enrich = {
        "kegg_hsa04721_synaptic_vesicle_cycle": fisher("kegg_hsa04721_synaptic_vesicle_cycle"),
        "kegg_hsa04130_snare_vesicular_transport": fisher("kegg_hsa04130_snare_vesicular_transport"),
    }
    for k, v in enrich.items():
        print(
            f"  {k}: {v['in_hits']}/{v['hits_total']} of hits vs {v['in_panel']}/{v['panel_total']} "
            f"of the panel, odds {v['odds_ratio']}, p {v['p_fisher_greater']}",
            flush=True,
        )

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_srm_donors": len(donors),
        "n_train": len(train),
        "n_perm": N_PERM,
        "n_proteins": len(rows),
        "n_surviving_BH": len(hits),
        "axis_proteins": [x["protein"] for x in hits],
        "axis_genes": sorted({x["gene"] for x in hits}),
        "enrichment": enrich,
        "rows": rows,
    }
    (RESULTS / "step1_brain_axis.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {RESULTS / 'step1_brain_axis.json'}")


main()
