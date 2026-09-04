"""THE SET-LEVEL TEST: does EXP-171's synaptic cross-tissue signal survive in an UNBIASED proteome?

WHY THE PER-PROTEIN SCAN COULD NOT ANSWER THIS. The proteome-wide scan returned 0 of 8,817 at BH q<0.05.
That is not evidence against EXP-171 and cannot be. Held-out n is 125, and BH across 8,817 tests puts the
required top p near 5.7e-6, which at n=125 needs r about 0.38. EXP-171's hits on the curated panel were
+0.18 to +0.25. The scan is underpowered BY CONSTRUCTION for the effect size in question, so its null is
a statement about multiplicity, not about biology. Quoting it as a refutation would be the
"significant versus non-significant is not a test of the difference" error this project has recorded.

THE INSTRUMENT THAT DOES HAVE POWER. Ask whether synaptic proteins AS A SET are more predictable from
serum than the rest of the proteome. That is ONE test, not 8,817, and it uses every protein's effect
rather than only those clearing a threshold. EXP-171's claim was always about synaptic ENRICHMENT
(6 of 8 hits synaptic, Fisher odds 11.75, p 0.0036), so the set is the matched instrument for it.

THREE DEFINITIONS OF "SYNAPTIC", AND WHY THE ORDER MATTERS. A hand-curated list is a degree of freedom
belonging to whoever wrote it, so the EXTERNAL definitions lead and the hand-made one is disclosed as
such and reported last. All three are reported whatever they show.
  KEGG_hsa04721  PRIMARY,   external. Synaptic vesicle cycle, 79 genes, downloaded from KEGG REST.
  KEGG_hsa04130  SECONDARY, external. SNARE interactions in vesicular transport, 33 genes.
  CURATED_SYN    TERTIARY,  HAND-MADE by this project. Carries selection freedom. Never quote alone.

TWO NULLS, BECAUSE THE FIRST ONE IS NOT ENOUGH.
  NULL A, label permutation: shuffle which genes are in the set. Tests only whether the set is special.
  NULL B, DETECTION-MATCHED: draw random gene sets matched on held-out n, in strata. This is the null
    that matters. Proteins detected in more donors are measured better and are therefore easier to
    predict for a purely technical reason, and synaptic proteins in brain tissue are abundant. Without
    this control an "enrichment" could be an abundance ranking wearing a biological label, which is
    exactly the failure this project already recorded for attribution magnitude.

GENE-LEVEL, NOT ROW-LEVEL. The proteome carries multiple rows per gene (isoforms, distinct peptides), so
49 curated symbols matched 62 rows. Rows for one gene are not independent draws. Every statistic here
collapses rows to genes first, and both nulls permute GENES.

THE STATISTIC. Fisher-z of each gene's held-out r, multiplied by sqrt(n-3), which is the standardised
effect and is comparable across proteins whose held-out n differs (77 to 125 here from missingness).
Raw r is NOT comparable across differing n and is reported only alongside.

PRE-COMMITTED READINGS.
  * Set beats NULL B          -> the synaptic cross-tissue signal generalises beyond the curated panel.
                                 EXP-171 is not an artifact of panel composition.
  * Set beats A but not B     -> the apparent enrichment tracks detection depth, not synaptic identity.
                                 Report it as a detection confound and retire the generalisation claim.
  * Set beats neither         -> no evidence at proteome scale. State the detectable-effect floor, since
                                 a null without its floor says nothing, and leave EXP-171 standing on
                                 its own panel with its scope narrowed to that panel IN WRITING.
"""
from __future__ import annotations
import json, os, sys, collections
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
SCAN = ROOT / "outputs/canonical/modalities_snapshot/serum_tmt_proteome_v2.json"
KEGG = ROOT / ".scratchpad/connection/discovery/kegg"
N_PERM = 20000
CURATED = {"SV2B", "SV2A", "SV2C", "SYT1", "SYT11", "SYT12", "SNAP25", "SNAP91", "STX1A", "STX1B",
           "STX4", "STX7", "STX12", "STXBP1", "STXBP3", "STXBP5", "SYN1", "SYN2", "SYN3", "VAMP1",
           "VAMP2", "VAMP3", "CPLX1", "CPLX2", "NRGN", "RAB3A", "RAB3B", "SYP", "SYPL1", "VGF",
           "NPTX2", "VSNL1", "VAPB", "VAPA", "NSF", "NAPA", "AP2M1", "AP2B1", "DNM1", "AMPH",
           "SYNGR1", "SYNJ1", "PCLO", "BSN", "RIMS1", "UNC13A", "CADPS", "SYNPO", "SYT7"}


def kegg_symbols(mapid):
    """Gene SYMBOLS of one KEGG pathway, from the REST records Build D already downloaded."""
    want = set()
    for ln in (KEGG / "gene2path.txt").read_text().splitlines():
        p = ln.split("\t")
        if len(p) == 2 and p[1].replace("path:", "") == mapid:
            want.add(p[0].replace("hsa:", ""))
    syms = set()
    for ln in (KEGG / "hsa_genes.txt").read_text().splitlines():
        p = ln.split("\t")
        if len(p) >= 4 and p[0].replace("hsa:", "") in want:
            # KEGG packs "SYMBOL, ALIAS; description" into the description field
            head = p[3].split(";")[0]
            for s in head.split(","):
                s = s.strip()
                if s and s.replace("-", "").replace("_", "").isalnum():
                    syms.add(s.upper())
    return syms


def main():
    if not SCAN.exists():
        raise SystemExit(f"scan not finished: {SCAN}")
    d = json.loads(SCAN.read_text())
    rows = d.get("all_rows")
    if not rows:
        raise SystemExit("scan JSON has no all_rows; the run that saved only the top 80 is the old one")
    print(f"scan: {d['n_proteins']} proteins | train {d['n_train']} held out {d['n_heldout']} "
          f"| sex_adjusted {d.get('sex_adjusted')} | p {d.get('p_method')}", flush=True)

    # ---- collapse rows to GENES (rows of one gene are not independent) ----
    by_gene = collections.defaultdict(list)
    for x in rows:
        by_gene[str(x["protein"]).split("_")[0].split("-")[0].upper()].append(x)
    genes = sorted(by_gene)
    eff = np.array([np.mean([np.arctanh(np.clip(float(y["r"]), -0.999, 0.999)) * np.sqrt(max(int(y["n_ho"]) - 3, 1))
                             for y in by_gene[g]]) for g in genes])
    rbar = np.array([np.mean([float(y["r"]) for y in by_gene[g]]) for g in genes])
    nbar = np.array([np.mean([int(y["n_ho"]) for y in by_gene[g]]) for g in genes])
    print(f"collapsed {len(rows)} rows -> {len(genes)} genes "
          f"({sum(1 for g in genes if len(by_gene[g])>1)} genes carry >1 row)", flush=True)

    SETS = [("KEGG_hsa04721_synaptic_vesicle_cycle", kegg_symbols("hsa04721"), "PRIMARY, external"),
            ("KEGG_hsa04130_SNARE_vesicular", kegg_symbols("hsa04130"), "SECONDARY, external"),
            ("CURATED_SYN", CURATED, "TERTIARY, HAND-MADE by this project")]

    rng = np.random.default_rng(42)
    gi = {g: i for i, g in enumerate(genes)}
    # detection strata for NULL B
    qs = np.quantile(nbar, [0.2, 0.4, 0.6, 0.8])
    stratum = np.digitize(nbar, qs)
    out = {"n_proteins": d["n_proteins"], "n_genes": len(genes), "n_heldout": d["n_heldout"],
           "sex_adjusted": d.get("sex_adjusted"), "sets": {}}

    print(f"\n{'set':42s} {'k':>4s} {'meanZ':>8s} {'rest':>8s} {'mean_r':>7s} {'pA_label':>9s} {'pB_detect':>10s}")
    for name, syms, status in SETS:
        idx = np.array([gi[s] for s in syms if s in gi], dtype=int)
        k = len(idx)
        if k < 5:
            print(f"{name:42s} {k:4d}   too few genes present in the proteome to test")
            out["sets"][name] = {"status": status, "k_in_proteome": k, "note": "too few to test"}
            continue
        mask = np.zeros(len(genes), bool); mask[idx] = True
        obs = float(eff[mask].mean() - eff[~mask].mean())

        # NULL A: unrestricted label permutation
        nullA = np.empty(N_PERM)
        for t in range(N_PERM):
            pm = rng.permutation(mask)
            nullA[t] = eff[pm].mean() - eff[~pm].mean()
        pA = (int((np.abs(nullA) >= abs(obs)).sum()) + 1) / (N_PERM + 1)

        # NULL B: detection-matched draws, same stratum counts as the observed set
        want = collections.Counter(stratum[idx])
        pool = {s: np.flatnonzero(stratum == s) for s in want}
        nullB = np.empty(N_PERM)
        for t in range(N_PERM):
            pick = np.concatenate([rng.choice(pool[s], size=c, replace=False) for s, c in want.items()])
            m2 = np.zeros(len(genes), bool); m2[pick] = True
            nullB[t] = eff[m2].mean() - eff[~m2].mean()
        pB = (int((np.abs(nullB) >= abs(obs)).sum()) + 1) / (N_PERM + 1)

        pct = float((nullB < obs).mean() * 100)
        out["sets"][name] = {
            "status": status, "k_in_proteome": k, "genes_present": sorted(genes[i] for i in idx),
            "mean_effect_set": round(float(eff[mask].mean()), 4),
            "mean_effect_rest": round(float(eff[~mask].mean()), 4),
            "difference": round(obs, 4), "mean_r_set": round(float(rbar[mask].mean()), 4),
            "mean_r_rest": round(float(rbar[~mask].mean()), 4),
            "mean_n_set": round(float(nbar[mask].mean()), 1), "mean_n_rest": round(float(nbar[~mask].mean()), 1),
            "p_nullA_label_permutation": round(pA, 5),
            "p_nullB_detection_matched": round(pB, 5),
            "percentile_vs_detection_matched": round(pct, 2), "n_perm": N_PERM}
        print(f"{name:42s} {k:4d} {eff[mask].mean():+8.4f} {eff[~mask].mean():+8.4f} "
              f"{rbar[mask].mean():+7.4f} {pA:9.5f} {pB:10.5f}", flush=True)

    print(f"\ndetection check (is the set simply better measured?):")
    for name in out["sets"]:
        s = out["sets"][name]
        if "mean_n_set" in s:
            print(f"  {name:42s} mean held-out n  set {s['mean_n_set']:6.1f}  rest {s['mean_n_rest']:6.1f}")

    prim = out["sets"].get("KEGG_hsa04721_synaptic_vesicle_cycle", {})
    if "p_nullB_detection_matched" in prim:
        pB = prim["p_nullB_detection_matched"]; pA = prim["p_nullA_label_permutation"]
        verdict = ("SYNAPTIC SIGNAL GENERALISES to the unbiased proteome" if pB < 0.05 else
                   "tracks DETECTION DEPTH, not synaptic identity" if pA < 0.05 else
                   "NO set-level evidence at proteome scale; EXP-171's scope stays its own panel")
        out["verdict"] = verdict
        print(f"\n  => {verdict}", flush=True)

    p = ROOT / "outputs/canonical/modalities_snapshot/tmt_synaptic_set_test.json"
    p.write_text(json.dumps(out, indent=2)); print(f"wrote {p}")


if __name__ == "__main__":
    main()
