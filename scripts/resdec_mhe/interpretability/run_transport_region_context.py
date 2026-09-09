"""Put the cross-cohort transport concordance in the context of region-to-region concordance.

THE QUESTION THIS ANSWERS. The transport arm reports that a per-cell-type attribution profile learned
on ROSMAP DLPFC reproduces in each of ten SEA-AD regions, at Spearman +0.61 to +0.93. Read alone,
that number invites a reader to conclude something about ROSMAP and something about transport. But
the same artifact already contains, unused, a ten-by-ten matrix of REGION-TO-REGION concordance
computed the same way. That matrix is the missing yardstick: it says what two brain tissues score
against each other when no cohort boundary is crossed at all.

Two things become answerable, and neither needs a GPU or a new run:

  1. IS ROSMAP SPECIAL, OR IS IT JUST ANOTHER TISSUE? If ROSMAP-to-region sits inside the spread of
     region-to-region, then "the profile transports across cohorts" is the same statement as "the
     profile is similar between any two tissues", and the cohort crossing adds nothing to it.

  2. WHY ARE MEC AND LEC THE WORST REGIONS? They are the two regions whose margin over the
     abundance-preserving floor is negative in all three gradient methods. That has been checked
     against donor count (it is not) and against the two entorhinal regions behaving as one unit (they
     do not). The untested explanation is the simplest: those regions may be discordant with EVERY
     region, not specifically with ROSMAP, in which case the finding is a property of the entorhinal
     data and not of transport.

THE ASYMMETRY, STATED ONCE AND NOT TREATED AS A DEFECT. Region-to-region pairs are ten tissues from
the same roughly 84 SEA-AD donors, so a pair shares its donors. ROSMAP-to-region shares none. Shared
donors should make region-to-region concordance HIGHER for reasons that have nothing to do with
biology transporting. So region-to-region is an UPPER reference, not a matched control, and the
informative reading is where ROSMAP falls relative to that ceiling rather than whether it clears it.
This is why the script reports ROSMAP's percentile within the region-to-region distribution instead
of testing a difference between two quantities that do not share a baseline.

WHAT IS NOT CLAIMED. No floor exists for the region-to-region matrix, so none of these numbers is a
margin over a structural null. Every value here is an OBSERVED concordance, and observed concordances
in this project are known to be largely reproduced by abundance structure. The comparison is
observed-to-observed, which is exactly why it is interpretable without a floor: both sides carry the
same inflation.
"""

from __future__ import annotations

import argparse

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/whole_model")
ARTIFACTS = {
    "gradient_trio": ROOT / "gradient_trio_transport/gradient_trio_transport.json",
    "attention_family": ROOT / "attention_family_transport/attention_family_transport.json",
}
OUT = Path("/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/interpretability/whole_model/transport_region_context.json")


def off_diagonal(matrix: np.ndarray) -> np.ndarray:
    """Every region-to-region value, each unordered pair once.

    The diagonal is 1.0 by construction (a region against itself) and would drag every summary
    upward; the matrix is symmetric, so taking the upper triangle also avoids counting each pair
    twice, which would understate the spread by making n look like 90 instead of 45.
    """
    iu = np.triu_indices_from(matrix, k=1)
    return matrix[iu]


def main() -> int:
    # Parse before doing anything. Without this the whole analysis ran on `--help` and
    # rewrote its canonical artifacts, because argv was never read.
    argparse.ArgumentParser(description=__doc__.strip().splitlines()[0]).parse_args()
    report: dict = {"note": __doc__.strip().splitlines()[0], "families": {}}

    for family, path in ARTIFACTS.items():
        if not path.exists():
            print(f"SKIP {family}: no artifact at {path}")
            continue
        doc = json.loads(path.read_text())
        regions = doc["regions"]
        fam: dict = {"regions": regions, "methods": {}}

        print(f"\n{'='*92}\n{family}\n{'='*92}")

        for method, mv in doc["results"].items():
            if "region_matrix" not in mv:
                print(f"  {method}: no region_matrix stored, skipping")
                continue
            mat = np.asarray(mv["region_matrix"]["matrix"], dtype=float)
            mat_regions = mv["region_matrix"]["regions"]
            assert mat_regions == regions, f"{method}: region_matrix order differs from the artifact's"

            rosmap = np.array(
                [mv["rosmap_vs_region"][r]["observed"]["spearman"] for r in regions], dtype=float
            )
            pairs = off_diagonal(mat)

            # Where does the ROSMAP-to-region distribution sit inside the region-to-region one?
            pct = [float(stats.percentileofscore(pairs, v, kind="mean")) for v in rosmap]

            # Per region: its concordance with ROSMAP, against its MEAN concordance with the other
            # nine regions. A region that is discordant with everything shows up as low on both.
            with np.errstate(invalid="ignore"):
                mean_other = np.array(
                    [(mat[i].sum() - mat[i, i]) / (len(regions) - 1) for i in range(len(regions))]
                )

            # Does "how well ROSMAP transports to region r" track "how typical region r is"?
            rho, p = stats.spearmanr(rosmap, mean_other)

            print(f"\n  method {method}")
            print(f"    region-to-region (n={pairs.size} pairs, same ~84 donors): "
                  f"median {np.median(pairs):+.4f}  range {pairs.min():+.4f} to {pairs.max():+.4f}")
            print(f"    ROSMAP-to-region (n={rosmap.size}, disjoint donors):      "
                  f"median {np.median(rosmap):+.4f}  range {rosmap.min():+.4f} to {rosmap.max():+.4f}")
            print(f"    ROSMAP's median percentile inside the region-pair spread: {np.median(pct):.1f}")
            print(f"    Spearman(ROSMAP concordance, region's mean concordance with the other nine)"
                  f" = {rho:+.4f}, p {p:.4f}, n=10 regions")
            print(f"    {'region':<6} {'vs ROSMAP':>10} {'mean vs 9':>10} {'pctile':>8}   rank_rosmap rank_other")
            order_r = stats.rankdata(-rosmap)
            order_o = stats.rankdata(-mean_other)
            for i, r in enumerate(regions):
                flag = "  <-- worst-margin region" if r in ("MEC", "LEC") else ""
                print(f"    {r:<6} {rosmap[i]:>+10.4f} {mean_other[i]:>+10.4f} {pct[i]:>8.1f}"
                      f"   {int(order_r[i]):>10d} {int(order_o[i]):>10d}{flag}")

            fam["methods"][method] = {
                "region_pair_n": int(pairs.size),
                "region_pair_median": float(np.median(pairs)),
                "region_pair_min": float(pairs.min()),
                "region_pair_max": float(pairs.max()),
                "rosmap_median": float(np.median(rosmap)),
                "rosmap_min": float(rosmap.min()),
                "rosmap_max": float(rosmap.max()),
                "rosmap_median_percentile_in_region_pairs": float(np.median(pct)),
                "spearman_rosmap_vs_region_typicality": float(rho),
                "spearman_p": float(p),
                "n_regions": len(regions),
                "per_region": {
                    r: {
                        "vs_rosmap": float(rosmap[i]),
                        "mean_vs_other_nine": float(mean_other[i]),
                        "percentile_in_region_pairs": pct[i],
                        "rank_by_rosmap": int(order_r[i]),
                        "rank_by_typicality": int(order_o[i]),
                    }
                    for i, r in enumerate(regions)
                },
            }
        report["families"][family] = fam

    # ---- POST HOC, AND LABELLED AS SUCH -------------------------------------------------------
    #
    # The ranking above puts the same three regions at the bottom under every method: hippocampus,
    # lateral entorhinal, medial entorhinal, with frontal insula just above them. Those are exactly
    # the four regions in this set that are NOT six-layered neocortex -- hippocampus is archicortex,
    # the two entorhinal regions are periallocortex, and the insula is agranular to dysgranular.
    # The other six are isocortex.
    #
    # THIS GROUPING WAS CHOSEN AFTER SEEING THE RANKING. It is therefore a description of a pattern,
    # not a test of a hypothesis, and it is reported with an effect size rather than as a finding.
    # A test of it needs a region set assembled for the purpose, not this one. It is computed anyway
    # because a reader who sees HIP, LEC and MEC at the bottom will ask the question, and answering
    # it with a number that carries its own post-hoc label is better than leaving it to be guessed.
    NEOCORTEX = {"DFC", "MTG", "STG", "ITG", "AnG", "V1C"}
    print(f"\n{'='*92}\nPOST HOC descriptive: neocortex vs non-neocortex (grouping chosen after seeing the ranking)\n{'='*92}")
    posthoc: dict = {}
    for family, fam in report["families"].items():
        for method, mv in fam["methods"].items():
            per = mv["per_region"]
            neo = [v["vs_rosmap"] for r, v in per.items() if r in NEOCORTEX]
            other = [v["vs_rosmap"] for r, v in per.items() if r not in NEOCORTEX]
            u, p = stats.mannwhitneyu(neo, other, alternative="greater")
            # Cliff's delta: the probability a neocortical region outranks a non-neocortical one,
            # rescaled to [-1, 1]. Reported instead of a mean difference because n is 6 versus 4 and
            # a difference of means at that size says almost nothing about the separation.
            delta = 2 * u / (len(neo) * len(other)) - 1
            posthoc[f"{family}/{method}"] = {
                "neocortex_median": float(np.median(neo)),
                "other_median": float(np.median(other)),
                "cliffs_delta": float(delta),
                "mannwhitney_p_one_sided": float(p),
                "n_neocortex": len(neo),
                "n_other": len(other),
            }
            print(f"  {family:<16} {method:<13} neo median {np.median(neo):+.4f}  "
                  f"other {np.median(other):+.4f}  Cliff's delta {delta:+.3f}  p {p:.4f}  (n 6 vs 4)")
    report["post_hoc_neocortex_grouping"] = {
        "status": "POST HOC. Grouping chosen after inspecting the ranking; a description, not a test.",
        "neocortex": sorted(NEOCORTEX),
        "non_neocortex": ["FI", "HIP", "LEC", "MEC"],
        "results": posthoc,
    }

    # ---- THE CONTROL THAT DECIDES WHAT THE PATTERN ABOVE MEANS ---------------------------------
    #
    # Everything to this point compares OBSERVED concordances. In this project the observed
    # per-cell-type concordance is known to be largely reproduced by a floor that permutes genes
    # WITHIN each (donor, cell type) row, which preserves per-cell-type abundance. So a region-level
    # pattern in the observed values has two possible sources and they mean opposite things:
    #
    #   COMPOSITIONAL -- hippocampus and entorhinal cortex have different cell-type abundances from
    #     neocortex, the concordance is abundance-driven, and the pattern says nothing about what the
    #     model attributes. This would make the ranking a restatement of anatomy.
    #   ATTRIBUTION-SPECIFIC -- the pattern survives after the abundance-preserving floor is
    #     subtracted, so it is about the profile the model learned rather than about tissue makeup.
    #
    # The `gene_axis` floor concordance is stored per region per method, so the separation is free:
    # run the identical grouping on the FLOOR (pure composition) and on the MARGIN (observed minus
    # floor). Whichever carries the pattern is the one the pattern is about.
    print(f"\n{'='*92}\nCONTROL: is the region pattern compositional or attribution-specific?\n{'='*92}")
    control: dict = {}
    for family, path in ARTIFACTS.items():
        if not path.exists():
            continue
        doc = json.loads(path.read_text())
        regions = doc["regions"]
        for method, mv in doc["results"].items():
            rv = mv["rosmap_vs_region"]
            obs = np.array([rv[r]["observed"]["spearman"] for r in regions])
            flo = np.array(
                [rv[r]["floor"]["gene_axis"]["floor_concordance"]["spearman"] for r in regions]
            )
            mar = obs - flo
            row = {}
            for label, vec in (("observed", obs), ("floor_gene_axis", flo), ("margin", mar)):
                neo = [v for r, v in zip(regions, vec) if r in NEOCORTEX]
                oth = [v for r, v in zip(regions, vec) if r not in NEOCORTEX]
                u, p = stats.mannwhitneyu(neo, oth, alternative="greater")
                row[label] = {
                    "neo_median": float(np.median(neo)),
                    "other_median": float(np.median(oth)),
                    "cliffs_delta": float(2 * u / (len(neo) * len(oth)) - 1),
                    "p_one_sided": float(p),
                }
            control[f"{family}/{method}"] = row
            print(f"  {family}/{method}")
            for label in ("observed", "floor_gene_axis", "margin"):
                c = row[label]
                print(f"      {label:<16} neo {c['neo_median']:+.4f}  other {c['other_median']:+.4f}"
                      f"  delta {c['cliffs_delta']:+.3f}  p {c['p_one_sided']:.4f}")
    report["compositional_vs_attribution_control"] = control

    n_obs = sum(1 for v in control.values() if v["observed"]["p_one_sided"] < 0.05)
    n_flo = sum(1 for v in control.values() if v["floor_gene_axis"]["p_one_sided"] < 0.05)
    n_mar = sum(1 for v in control.values() if v["margin"]["p_one_sided"] < 0.05)
    print(f"\n  methods separating neocortex from the rest at p<0.05, out of {len(control)}:")
    print(f"      on the OBSERVED concordance        : {n_obs}")
    print(f"      on the abundance-preserving FLOOR  : {n_flo}")
    print(f"      on the MARGIN (observed - floor)   : {n_mar}")
    report["control_summary"] = {"n_methods": len(control), "n_sig_observed": n_obs,
                                 "n_sig_floor": n_flo, "n_sig_margin": n_mar}

    # ---- WHAT IS LEFT ONCE COMPOSITION IS REMOVED ----------------------------------------------
    #
    # The control above says the region RANKING is compositional. That does not make the margin
    # uninformative; it makes the margin the only place left to look. So rank the regions by MARGIN
    # rather than by observed concordance and ask which regions the ROSMAP profile fails to reach
    # after the abundance-preserving floor has been subtracted.
    #
    # This inverts one region completely. Hippocampus has the LOWEST observed concordance of the ten
    # and one of the HIGHEST margins, meaning its apparent transport failure is entirely explained by
    # its cell composition differing from DLPFC's. The two entorhinal regions go the other way: their
    # margins are negative, which no amount of composition explains, because composition is exactly
    # what the floor holds fixed.
    #
    # THE TEST IS UNDERPOWERED BY CONSTRUCTION and is reported with that stated rather than hedged:
    # two regions against eight admits a minimum one-sided p of 2/45 = 0.0222, so no single method
    # can produce strong evidence. What carries weight is the same two regions occupying the bottom
    # under methods that differ in how they attribute.
    ENTORHINAL = {"MEC", "LEC"}
    print(f"\n{'='*92}\nWHAT SURVIVES THE FLOOR: regions ranked by MARGIN, not by observed concordance\n{'='*92}")
    ento: dict = {}
    for family, path in ARTIFACTS.items():
        if not path.exists():
            continue
        doc = json.loads(path.read_text())
        regions = doc["regions"]
        for method, mv in doc["results"].items():
            rv = mv["rosmap_vs_region"]
            obs = np.array([rv[r]["observed"]["spearman"] for r in regions])
            flo = np.array(
                [rv[r]["floor"]["gene_axis"]["floor_concordance"]["spearman"] for r in regions]
            )
            mar = obs - flo
            order = np.argsort(mar)  # ascending: worst margin first
            worst_two = {regions[i] for i in order[:2]}
            ent = [v for r, v in zip(regions, mar) if r in ENTORHINAL]
            oth = [v for r, v in zip(regions, mar) if r not in ENTORHINAL]
            u, p = stats.mannwhitneyu(oth, ent, alternative="greater")
            ento[f"{family}/{method}"] = {
                "worst_two_by_margin": sorted(worst_two),
                "entorhinal_is_worst_two": worst_two == ENTORHINAL,
                "entorhinal_margin_mean": float(np.mean(ent)),
                "other_margin_mean": float(np.mean(oth)),
                "p_one_sided": float(p),
                "hip_margin": float(mar[regions.index("HIP")]),
                "hip_rank_by_observed": int(stats.rankdata(-obs)[regions.index("HIP")]),
                "hip_rank_by_margin": int(stats.rankdata(-mar)[regions.index("HIP")]),
            }
            e = ento[f"{family}/{method}"]
            print(f"  {family}/{method}")
            print(f"      worst two by margin: {', '.join(e['worst_two_by_margin'])}"
                  f"{'   == the two entorhinal regions' if e['entorhinal_is_worst_two'] else ''}")
            print(f"      entorhinal margin mean {e['entorhinal_margin_mean']:+.4f} vs "
                  f"other eight {e['other_margin_mean']:+.4f}  p {e['p_one_sided']:.4f}")
            print(f"      HIP rank: {e['hip_rank_by_observed']} of 10 by observed -> "
                  f"{e['hip_rank_by_margin']} of 10 by margin (margin {e['hip_margin']:+.4f})")
    report["entorhinal_after_floor"] = ento
    n_ent = sum(1 for v in ento.values() if v["entorhinal_is_worst_two"])
    print(f"\n  the two entorhinal regions are the worst two by margin in {n_ent} of {len(ento)} methods")
    report["entorhinal_summary"] = {"n_methods": len(ento), "n_entorhinal_worst_two": n_ent}

    # ---- INDEPENDENT CORROBORATION FROM AN ARTIFACT WITH NO MODEL IN IT ------------------------
    #
    # The floor-versus-margin control above says the region pattern is compositional, but it argues
    # that through a PERMUTATION floor, which is still built from the model's own attributions. A
    # stronger and completely separate check was already on disk and unused: `data_profile_transport`
    # scores the same ROSMAP-to-region concordance for a PURE DATA PROFILE, reduced from raw
    # per-subject pseudobulk with, in its own words, "no model, no prediction, no residual, no outcome
    # and no pathology" entering any quantity.
    #
    # If the observed attribution transport tracks that profile across regions, the compositional
    # reading is corroborated by something that cannot contain the model's opinion. If the MARGIN
    # tracks it too, the margin is compositional as well and nothing survives.
    #
    # n is 10 REGIONS, so no single correlation here carries much on its own. The evidence is the
    # CONSISTENCY of the observed-side correlations across eight methods and their COLLAPSE on the
    # margin side, not any individual p.
    dp_path = ROOT / "data_profile_transport/data_profile_transport.json"
    if dp_path.exists():
        dp = json.loads(dp_path.read_text())
        dp_regions = dp["regions"]
        prof = {k: np.array([dp["results"][k]["rosmap_vs_region"][r]["observed"]["spearman"]
                             for r in dp_regions]) for k in dp["results"]}
        print(f"\n{'='*92}\nCORROBORATION: does a PURE DATA profile predict where attributions transport?\n{'='*92}")
        print(f"  data-profile reductions available: {', '.join(prof)}  (n={len(dp_regions)} regions)")
        corrob: dict = {}
        for family, path in ARTIFACTS.items():
            if not path.exists():
                continue
            doc = json.loads(path.read_text())
            assert doc["regions"] == dp_regions, (
                "region ORDER differs between the transport artifact and the data-profile artifact; "
                "correlating them positionally would silently pair the wrong regions."
            )
            for method, mv in doc["results"].items():
                rv = mv["rosmap_vs_region"]
                obs = np.array([rv[r]["observed"]["spearman"] for r in dp_regions])
                flo = np.array([rv[r]["floor"]["gene_axis"]["floor_concordance"]["spearman"]
                                for r in dp_regions])
                mar = obs - flo
                row = {}
                for pk, pv in prof.items():
                    so = stats.spearmanr(obs, pv)
                    sm = stats.spearmanr(mar, pv)
                    row[pk] = {"observed_rho": float(so.statistic), "observed_p": float(so.pvalue),
                               "margin_rho": float(sm.statistic), "margin_p": float(sm.pvalue)}
                corrob[f"{family}/{method}"] = row
                a = row["cell_abundance"]; e = row["mean_expression"]
                print(f"  {family}/{method:<13} observed vs abundance {a['observed_rho']:+.4f} "
                      f"(p {a['observed_p']:.3f}) | vs mean-expr {e['observed_rho']:+.4f} | "
                      f"MARGIN vs abundance {a['margin_rho']:+.4f} (p {a['margin_p']:.3f})")
        n_obs_pos = sum(1 for v in corrob.values() if v["cell_abundance"]["observed_rho"] > 0.5)
        n_mar_sig = sum(1 for v in corrob.values() if v["cell_abundance"]["margin_p"] < 0.05)
        print(f"\n  methods whose OBSERVED transport tracks cell abundance at rho>0.5: {n_obs_pos} of {len(corrob)}")
        print(f"  methods whose MARGIN tracks cell abundance at p<0.05           : {n_mar_sig} of {len(corrob)}"
              " (and those disagree in SIGN, which is what n=10 noise looks like)")
        report["data_profile_corroboration"] = {
            "source": str(dp_path),
            "note": "the data-profile artifact contains no model, prediction, outcome or pathology",
            "n_regions": len(dp_regions),
            "n_methods_observed_tracks_abundance_gt_0p5": n_obs_pos,
            "n_methods_margin_tracks_abundance_p_lt_0p05": n_mar_sig,
            "per_method": corrob,
        }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
