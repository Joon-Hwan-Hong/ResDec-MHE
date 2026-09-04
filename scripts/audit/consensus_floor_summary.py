"""Does structureless input reproduce the rank CONSENSUS, and does its top entry survive?

WHY IT HAD NO PRODUCER, AND WHY THAT WAS A FALSE ABSENCE. The reduction was written, ran, and
produced the numbers EXP-108 records. It then stopped working for two reasons that have nothing to
do with the analysis. It was archived two directories deeper, so its `parents[2]` stopped resolving
to the project root and every floor artifact read as missing; and the helpers it imported moved from
a figure module into the method registry. Every artifact it wants is on disk today.

THE TWO AGGREGATORS DISAGREE, AND THAT IS THE POINT. `top5_counts` over the ten rank-consensus
methods is what the deployed figure reports. An unweighted mean rank over the methods that have
floors is a RECONSTRUCTION. They track each other closely on the whole ordering and they do not
agree on the top cell type, because the deployed statistic returns a tie that a mean rank breaks.
Both are written here, side by side, so a claim about "the consensus top" has to name its
aggregator before it can be made.

RUN: .venv/bin/python scripts/audit/consensus_floor_summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from src.analysis.whole_model.method_registry import (  # noqa: E402
    RANK_CONSENSUS_METHODS,
    _load_all_rankings,
    _rank_dict,
    resolve_method_json_paths,
    score_attention,
    score_captum,
    score_wasserstein,
)

OUT = ROOT / "outputs/canonical/interpretability/whole_model/consensus_floor_summary.json"
INTERP = ROOT / "outputs/canonical/interpretability"
GRAD = INTERP / "whole_model/gradient_trio/rosmap"
ATTN = INTERP / "whole_model/attention_family/rosmap"
REFRESH = INTERP / "whole_model/consensus_refresh/rosmap"
FLOOR_LOCO = INTERP / "whole_model/structural_floor_loco/structural_floor.json"
SHUFFLES = ("gene_axis", "marginal_matched")

SEAAD = ROOT / "outputs/replication/seaad/interpretability"
SEAAD_REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")


def floor_paths(kind: str) -> dict[str, tuple[Path, str]]:
    """Each rank method's floored artifact under one shuffle kind, and how to score it."""
    attn = ATTN / f"attention_attribution_shuffle_{kind}/attention_attribution_summary.json"
    return {
        "IG": (GRAD / f"captum_ig_shuffle_{kind}/composite_attribution_summary.json", "captum"),
        "GradientSHAP": (GRAD / f"captum_robustness_shuffle_{kind}/"
                                "gradientshap_attribution_summary.json", "captum"),
        "SmoothGrad": (GRAD / f"captum_robustness_shuffle_{kind}/"
                              "smoothgrad_attribution_summary.json", "captum"),
        "AttnLRP": (attn, "attn:attnlrp"),
        "GMAR": (attn, "attn:gmar"),
        "GAF AF": (attn, "attn:gaf_af"),
        "GAF AGF": (attn, "attn:gaf_agf"),
        "GAF GF": (attn, "attn:gaf_gf"),
        "Wasserstein": (REFRESH / f"distributional_resilience_shuffle_{kind}/"
                                  "wasserstein_per_celltype_pseudobulk.json", "wass"),
    }


def score_one(path: Path, how: str) -> dict[str, float] | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if how == "captum":
        return score_captum(d)
    if how == "wass":
        return score_wasserstein(d)
    return score_attention(d, how.split(":", 1)[1])


def top5_counts(rankings: dict[str, dict[str, int]], roster: list[str]) -> dict[str, float]:
    """The DEPLOYED statistic: how many rank methods place each cell type in their top five."""
    return {ct: float(sum(1 for m, r in rankings.items()
                          if m in RANK_CONSENSUS_METHODS and r.get(ct, 10 ** 6) <= 5))
            for ct in roster}


def mean_rank(rankings: dict[str, dict[str, int]], roster: list[str]) -> dict[str, float]:
    """The RECONSTRUCTION: an unweighted mean rank, negated so larger means more important."""
    n = len(roster)
    return {ct: -float(np.mean([r.get(ct, n) for r in rankings.values()])) for ct in roster}


def leaders(score: dict[str, float], roster: list[str]) -> list[str]:
    top = max(score.values())
    return sorted(c for c in roster if score[c] == top)


def seaad_floor_paths(region: str, kind: str) -> dict[str, tuple[Path, str]]:
    """SEA-AD carries floors for the three gradient and five attention methods and no others.

    Wasserstein has no shuffled `distributional_resilience` arm there and the per-region
    structural floor holds no `floor_loco_per_ct`, so the deployed ten-method statistic cannot be
    formed in this cohort at all. That is a difference in what each cohort HAS, and the eight are
    reported as eight rather than compared against ROSMAP's ten.
    """
    base = SEAAD / region
    attn = base / f"attention_attribution_shuffle_{kind}/attention_attribution_summary.json"
    return {
        "IG": (base / f"captum_ig_shuffle_{kind}/composite_attribution_summary.json", "captum"),
        "GradientSHAP": (base / f"captum_robustness_shuffle_{kind}/"
                                "gradientshap_attribution_summary.json", "captum"),
        "SmoothGrad": (base / f"captum_robustness_shuffle_{kind}/"
                              "smoothgrad_attribution_summary.json", "captum"),
        "AttnLRP": (attn, "attn:attnlrp"),
        "GMAR": (attn, "attn:gmar"),
        "GAF AF": (attn, "attn:gaf_af"),
        "GAF AGF": (attn, "attn:gaf_agf"),
        "GAF GF": (attn, "attn:gaf_gf"),
    }


def compare(obs_sub, fl, roster) -> dict:
    """Both aggregators on one observed-against-floored pair."""
    entry = {}
    for name, agg in (("deployed_top5_counts", top5_counts),
                      ("reconstruction_mean_rank", mean_rank)):
        o, f = agg(obs_sub, roster), agg(fl, roster)
        ov = np.array([o[c] for c in roster], float)
        fv = np.array([f[c] for c in roster], float)
        t5o = set(sorted(roster, key=lambda c: -o[c])[:5])
        t5f = set(sorted(roster, key=lambda c: -f[c])[:5])
        lo, lf = leaders(o, roster), leaders(f, roster)
        entry[name] = {
            "observed_leaders": lo, "floored_leaders": lf,
            "observed_leader_is_unique": len(lo) == 1,
            "leaders_identical": lo == lf,
            "leaders_overlap": sorted(set(lo) & set(lf)),
            "spearman": float(spearmanr(ov, fv).statistic),
            "top5_overlap": len(t5o & t5f),
        }
    return entry


def seaad_section() -> dict:
    out = {"_note": "eight methods, the most this cohort carries a floor for",
           "per_region": {}, "summary": {}}
    for kind in SHUFFLES:
        rhos, same_top, overlap_any = [], 0, 0
        for region in SEAAD_REGIONS:
            obs = _load_all_rankings(resolve_method_json_paths("seaad", region), "seaad", region)
            roster = sorted({ct for r in obs.values() for ct in r})
            fl = {m: _rank_dict(sc) for m, (p, how) in seaad_floor_paths(region, kind).items()
                  if (sc := score_one(p, how)) is not None}
            shared = [m for m in RANK_CONSENSUS_METHODS if m in fl]
            if not shared:
                continue
            e = compare({m: obs[m] for m in shared}, fl, roster)
            e["n_methods"] = len(shared)
            e["n_cell_types"] = len(roster)
            out["per_region"].setdefault(region, {})[kind] = e
            r = e["reconstruction_mean_rank"]
            rhos.append(r["spearman"])
            same_top += int(r["leaders_identical"])
            overlap_any += int(bool(e["deployed_top5_counts"]["leaders_overlap"]))
            print(f"  seaad {region:<4} {kind:<17} recon rho {r['spearman']:+.4f}  "
                  f"top {'same' if r['leaders_identical'] else 'differs'}  "
                  f"deployed leaders overlap "
                  f"{len(e['deployed_top5_counts']['leaders_overlap'])}")
        out["summary"][kind] = {
            "n_regions": len(rhos),
            "reconstruction_mean_spearman": float(np.mean(rhos)) if rhos else None,
            "reconstruction_top_reproduced_regions": same_top,
            "deployed_leader_sets_overlapping_regions": overlap_any,
        }
    return out


def main() -> int:
    obs = _load_all_rankings(resolve_method_json_paths("rosmap"), "rosmap", None)
    roster = sorted({ct for r in obs.values() for ct in r})
    loco = json.loads(FLOOR_LOCO.read_text())
    floor_loco, cts = loco["floor_loco_per_ct"], loco["cell_types"]
    print(f"observed methods {len(obs)} | roster {len(roster)} cell types", flush=True)

    report = {"cohort": "rosmap", "n_cell_types": len(roster), "shuffles": {}}
    for kind in SHUFFLES:
        fl: dict[str, dict[str, int]] = {}
        for m, (p, how) in floor_paths(kind).items():
            sc = score_one(p, how)
            if sc is not None:
                fl[m] = _rank_dict(sc)
        vec = np.asarray(floor_loco[kind]["true_composite"], float)
        fl["LOCO"] = _rank_dict({c: float(v) for c, v in zip(cts, vec)})

        shared = [m for m in RANK_CONSENSUS_METHODS if m in fl]
        obs_sub = {m: obs[m] for m in shared}
        entry = {"n_methods": len(shared), "methods": shared}
        for agg_name, agg in (("deployed_top5_counts", top5_counts),
                              ("reconstruction_mean_rank", mean_rank)):
            o, f = agg(obs_sub, roster), agg(fl, roster)
            ov = np.array([o[c] for c in roster], float)
            fv = np.array([f[c] for c in roster], float)
            t5o = set(sorted(roster, key=lambda c: -o[c])[:5])
            t5f = set(sorted(roster, key=lambda c: -f[c])[:5])
            lo, lf = leaders(o, roster), leaders(f, roster)
            entry[agg_name] = {
                "observed_leaders": lo,
                "floored_leaders": lf,
                "observed_leader_is_unique": len(lo) == 1,
                "leaders_identical": lo == lf,
                "spearman": float(spearmanr(ov, fv).statistic),
                "top5_overlap": len(t5o & t5f),
            }
            print(f"  {kind:<18} {agg_name:<26} rho {entry[agg_name]['spearman']:+.4f}  "
                  f"top5 {len(t5o & t5f)}/5  observed leaders {lo}  floored {lf}")
        # Each method against its OWN floor, which is a different question from the consensus
        # and the one a sentence about "the attribution ranking" is actually about.
        per_method = {}
        for m in shared:
            ks = sorted(set(obs[m]) & set(fl[m]))
            top_o = min(obs[m], key=obs[m].get)
            top_f = min(fl[m], key=fl[m].get)
            per_method[m] = {
                "observed_top": top_o, "floored_top": top_f, "top_recovered": top_o == top_f,
                "spearman": float(spearmanr([obs[m][k] for k in ks],
                                            [fl[m][k] for k in ks]).statistic),
            }
        attribution = [m for m in per_method if m not in ("LOCO", "Wasserstein")]
        entry["per_method"] = per_method
        entry["per_method_summary"] = {
            "n_methods": len(per_method),
            "n_top_recovered": sum(v["top_recovered"] for v in per_method.values()),
            "n_attribution_methods": len(attribution),
            "n_attribution_top_recovered": sum(per_method[m]["top_recovered"]
                                               for m in attribution),
            "loco_spearman": per_method.get("LOCO", {}).get("spearman"),
        }
        pm = entry["per_method_summary"]
        print(f"  {kind:<18} per-method top recovered "
              f"{pm['n_top_recovered']}/{pm['n_methods']}, attribution alone "
              f"{pm['n_attribution_top_recovered']}/{pm['n_attribution_methods']}, "
              f"LOCO rho {pm['loco_spearman']:+.4f}")
        report["shuffles"][kind] = entry

    print()
    report["seaad"] = seaad_section()
    for kind, sm in report["seaad"]["summary"].items():
        print(f"  SEA-AD {kind:<17} mean recon rho "
              f"{sm['reconstruction_mean_spearman']:+.4f} over {sm['n_regions']} regions, "
              f"top reproduced {sm['reconstruction_top_reproduced_regions']}/{sm['n_regions']}, "
              f"deployed leader sets overlap "
              f"{sm['deployed_leader_sets_overlapping_regions']}/{sm['n_regions']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
