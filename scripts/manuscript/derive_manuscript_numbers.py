#!/usr/bin/env python
"""Materialise the manuscript's DERIVED numbers into one artifact the ledger can read.

WHY THIS EXISTS. `docx_edit.py` refuses to save prose carrying a number it cannot re-read
from a named artifact at a named key. Most numbers pass that gate because a producer stored
them. A few of the paper's most important ones never were: the deployable R2, the fold-mean
it is compared against and the selection premium between them are all computed FROM the
per-fold prediction caches and stored nowhere, so no key lookup could ever verify them. The
results provenance index says so in its own rows, marking them DERIVED.

A number that cannot be checked is a number that drifts. This recomputes each one from the
primary caches and writes it down, so the chain from cache to prose is inspectable at every
step and re-runnable when a cache changes.

WHAT IT DOES NOT DO. It computes nothing new and decides nothing. Every construction below
was chosen by reproducing the value already on record, and where two plausible constructions
disagree the alternative is recorded beside the adopted one rather than dropped. Averaging
the two seeds' per-donor predictions, for instance, gives a HIGHER figure than the one
reported, because it is a seed ensemble and a different estimand.
"""
from __future__ import annotations

import argparse
import ast
import json
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
OUT = ROOT / "docs/manuscript/derived_numbers.json"
NESTED = ROOT / "outputs/audit_nested_v2"
CANON = ROOT / "outputs/canonical"
ROW_CONTENT = CANON / "interpretability/row_content_transport_restriction.json"


def fold_r2(run_dir: Path) -> list[float]:
    out = []
    for k in range(5):
        f = run_dir / f"fold{k}" / "val_predictions_best.npz"
        if f.exists():
            out.append(float(np.load(f, allow_pickle=True)["r2"]))
    return out


def oof_pairs(run_dir: Path) -> dict[str, tuple[float, float]]:
    pairs = {}
    for k in range(5):
        f = run_dir / f"fold{k}" / "val_predictions_best.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        for sid, p, t in zip(z["subject_ids"], z["predictions"], z["targets"]):
            pairs[str(sid)] = (float(p), float(t))
    return pairs


def r2(pairs) -> float:
    p = np.array([a for a, _ in pairs], dtype=float)
    t = np.array([b for _, b in pairs], dtype=float)
    return float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def base_pairs() -> dict[str, tuple[float, float]]:
    """The tabular base's own out-of-fold prediction and truth, per donor.

    The base carries no seed: TabPFN predictions are read from a cache rather than trained, so its
    five folds cover the 516 donors once where the model's nested arm covers them twice, once per
    seed. That is why the base is compared POOLED against POOLED, and never a fold-mean of one
    against a pooled figure of the other.
    """
    pairs = {}
    for k in range(5):
        f = ROOT / f"data/canonical/tabpfn_outer_fold{k}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        for sid, pr, tr in zip(z["val_subject_ids"], z["y_tabpfn"], z["y_true"]):
            pairs[str(sid)] = (float(pr), float(tr))
    return pairs


def base_fold_r2() -> list[float]:
    out = []
    for k in range(5):
        f = ROOT / f"data/canonical/tabpfn_outer_fold{k}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        out.append(r2(list(zip(z["y_tabpfn"].astype(float), z["y_true"].astype(float)))))
    return out


def efficacy() -> dict:
    """The nested and oracle figures, and the premium between them."""
    n21, n42 = NESTED / "seed21", NESTED / "seed42"
    f21, f42 = fold_r2(n21), fold_r2(n42)
    p21, p42 = oof_pairs(n21), oof_pairs(n42)
    nested_fold_mean = st.mean(f21 + f42)
    nested_pooled = r2(list(p21.values()) + list(p42.values()))

    shared = sorted(set(p21) & set(p42))
    seed_ensemble = r2([((p21[s][0] + p42[s][0]) / 2, p21[s][1]) for s in shared])

    canonical = {s: fold_r2(CANON / f"p5_canonical_{s}") for s in ("seed21", "seed42")}
    canon_fold_mean = st.mean([st.mean(v) for v in canonical.values() if v])

    return {
        "oracle_ceiling_seed42_fold_mean": {
            "value": st.mean(canonical["seed42"]),
            "how": "mean of the five per-fold R2 in outputs/canonical/p5_canonical_seed42",
            "note": "scoring-fold-selected seed-42 accuracy; the epoch is chosen on the scored fold",
        },
        "canonical_two_seed_fold_mean": {
            "value": canon_fold_mean,
            "how": "mean over seeds of each seed's five-fold mean R2, seeds 21 and 42",
            "note": "scoring-fold-selected comparator for the matched stopping-rule contrast",
        },
        "nested_fold_mean": {
            "value": nested_fold_mean,
            "how": "mean of the ten per-fold R2 across seeds 21 and 42 under nested selection",
            "note": "margins against baselines are fold-paired on this figure, not on the pooled one",
        },
        "nested_pooled_oof": {
            "value": nested_pooled,
            "how": "R2 over both seeds' out-of-fold predictions concatenated, 1032 rows over 516 donors",
            "note": "nested out-of-fold headline; each donor appears twice, once per seed",
        },
        "nested_prediction_rows": {
            "value": len(p21) + len(p42),
            "how": "sum of the two stored nested out-of-fold donor prediction counts",
            "note": "technical reruns of the same donors, not independent donor observations",
        },
        "nested_seeds": [int(p.name.removeprefix("seed")) for p in (n21, n42)],
        "selection_premium": {
            "value": canon_fold_mean - nested_fold_mean,
            "how": "canonical_two_seed_fold_mean minus nested_fold_mean",
            "note": "the amount choosing the epoch on the scored fold adds",
        },
        "not_adopted_seed_ensemble_pooled_oof": {
            "value": seed_ensemble,
            "how": "R2 after averaging the two seeds' predictions per donor, 516 rows",
            "note": "HIGHER than the reported figure and a different estimand, recorded so the "
                    "adopted construction is visible as a choice rather than an accident",
        },
        "tabular_base_pooled_oof": {
            "value": r2(list(base_pairs().values())),
            "how": "R2 over the five data/canonical/tabpfn_outer_fold*.npz caches concatenated, "
                   "516 rows, y_tabpfn against y_true",
            "note": "the base carries no seed, so this is the matched comparator for "
                    "nested_pooled_oof: pooled against pooled, 516 rows against 1032",
        },
        "tabular_base_fold_mean": {
            "value": st.mean(base_fold_r2()),
            "how": "mean of the five per-fold R2 computed inside each base cache",
            "note": "the fold-paired comparator for nested_fold_mean",
        },
        "per_fold_r2": {"nested_seed21": f21, "nested_seed42": f42,
                        "tabular_base": base_fold_r2(),
                        "canonical_seed21": canonical["seed21"],
                        "canonical_seed42": canonical["seed42"]},
    }


def prognostic() -> dict:
    """Residual prediction versus association with the shared retrospective slope window.

    Five arms fall on a line, and no producer stores the fit: `prognostic_one_outcome.json`
    holds the ten coordinates and nothing else, so the Pearson and its p had no artifact and
    the claim had no way to be checked.
    """
    d = json.loads((CANON / "modalities_snapshot/prognostic_one_outcome.json").read_text())
    arms = sorted(d)
    x = np.array([d[a]["r_vs_residual"] for a in arms], float)
    y = np.array([d[a]["r_vs_slope"] for a in arms], float)
    r = st.correlation(x.tolist(), y.tolist())
    n = len(arms)
    t = r * np.sqrt((n - 2) / (1 - r * r))
    from scipy import stats as sps
    pval = float(2 * sps.t.sf(abs(t), n - 2))
    slope, intercept = np.polyfit(x, y, 1)
    return {
        "arms": arms,
        "inheritance_pearson": {
            "value": float(r),
            "how": "Pearson over the five (r_vs_residual, r_vs_slope) pairs in "
                   "outputs/canonical/modalities_snapshot/prognostic_one_outcome.json",
            "note": "five assay-level points; slope uses the whole cognitive history with the "
                    "final assessment removed, not a post-draw forecast window",
        },
        "inheritance_p": {
            "value": pval,
            "how": "two-sided t on that Pearson with three degrees of freedom",
            "note": "five points, so the p is bounded by the sample it was computed on",
        },
        "inheritance_slope": {"value": float(slope), "how": "least squares over the same pairs"},
        "inheritance_intercept": {"value": float(intercept), "how": "same fit"},
    }


def vgf_against_removal() -> dict:
    """Whether VGF's per-cell-type signal tracks the removal ordering.

    THE TWO ARTIFACTS CARRY DIFFERENT ROSTERS. VGF is scored on 27 cell types and removal on 31,
    of which 15 hold no nucleus in the median donor. A correlation across their intersection is
    therefore taken mostly across cell types the median donor does not have, so it is reported
    here on the 16 present as well, the roster every other per-cell-type claim in the paper uses.

    THE SIGN NEEDS A STATED CONVENTION, because `delta_r2_full` runs the other way: it is the
    change in accuracy, so removing the cell type the model needs most makes it most NEGATIVE.
    The ordering correlated here is the ablation COST, its negation.

    THE ROSTER IS THE FIVE-SEED MEAN, NOT ONE SEED. This read `coverage_stratified_loco.json`,
    which is a single seed over all 31 cell types. Figure 3A, Supplementary Table 2 and every
    other removal claim use `loco_reporting_table.json`, the mean over five seeds across the 16
    present. The two orderings put CGE interneuron 6th and 14th, so the manuscript quoted a
    comparison against an ordering it never reports. Both arms are kept below and the single-seed
    one is named as such.
    """
    from scipy import stats as sps
    v = json.loads((CANON / "cogn_residual/vgf_celltype_resolved.json").read_text())
    c = json.loads((CANON / "interpretability/coverage_stratified_loco.json").read_text())
    f = json.loads((CANON / "interpretability/loco_reporting_table.json").read_text())
    vgf = {r["cell_type"]: r["vgf_rho"] for r in v["per_cell_type"]}
    loco = {r["cell_type"]: r for r in c["per_cell_type"]}
    cost = {k: -r["delta_r2_full"] for k, r in loco.items()}
    five = {r["cell_type"]: r["loco_mean_5seeds"] for r in f["per_cell_type"]}

    shared = sorted(set(vgf) & set(loco))
    present = sorted(k for k in shared if loco[k]["median_cells"] >= 1)
    out = {}
    for name, keys in (("all_scored", shared), ("present_roster", present)):
        r = sps.spearmanr([vgf[k] for k in keys], [cost[k] for k in keys])
        out[name] = {
            "n_cell_types": len(keys),
            "spearman": {"value": float(r.statistic),
                         "how": "Spearman of each cell type's VGF correlation against its "
                                "ablation cost, over the cell types both artifacts score"},
            "p": {"value": float(r.pvalue), "how": "the same Spearman's two-sided p"},
        }
    by_cost = sorted((k for k in loco if loco[k]["median_cells"] >= 1), key=lambda k: -cost[k])
    by_vgf = sorted(v["per_cell_type"], key=lambda r: -abs(r["vgf_rho"]))
    out["cge_removal_rank_present"] = {
        "value": 1 + by_cost.index("CGE interneuron"),
        "how": f"position of CGE interneuron by ablation cost among the "
               f"{len(by_cost)} cell types present in the median donor",
        "note": f"its full_rank over all 31 is {loco['CGE interneuron']['full_rank']}, and 15 of "
                f"those 31 hold no nucleus in the median donor",
    }
    out["cge_vgf_rank"] = {
        "value": 1 + [r["cell_type"] for r in by_vgf].index("CGE interneuron"),
        "how": f"position of CGE interneuron by absolute VGF correlation among the "
               f"{len(by_vgf)} cell types VGF was scored on",
    }

    keys = sorted(k for k in five if k in vgf)
    r5 = sps.spearmanr([vgf[k] for k in keys], [five[k] for k in keys])
    by5 = sorted(keys, key=lambda k: -five[k])
    out["present_roster_five_seed"] = {
        "n_cell_types": len(keys),
        "spearman": {"value": float(r5.statistic),
                     "how": "Spearman of each cell type's VGF correlation against its five-seed "
                            "mean ablation cost, the ordering the manuscript reports"},
        "p": {"value": float(r5.pvalue), "how": "the same Spearman's two-sided p"},
        "cge_removal_rank": {"value": 1 + by5.index("CGE interneuron"),
                             "how": "position of CGE interneuron in that five-seed ordering"},
    }
    return out


def label_purity_by_class() -> dict:
    """Label purity aggregated by cell class, with the class membership written down.

    WHY THE AGGREGATE NEEDS A PRODUCER. The obvious grouping puts Vascular and Fibroblast on the
    glial side and drops the mean from 0.9955 to 0.9317, and neither is glia. A class aggregate
    with no recorded membership is a number whose subject a reader cannot check.
    """
    p = json.loads((CANON / "interpretability/_abc_purity_16.json").read_text())["purity"]
    glia = ["Astrocyte", "Oligodendrocyte", "Oligodendrocyte precursor",
            "Committed oligodendrocyte precursor", "Microglia"]
    non_neural = ["Vascular", "Fibroblast"]
    neuron = sorted(k for k in p if k not in glia + non_neural)
    out = {}
    for name, keys in (("glia", glia), ("neuron", neuron), ("non_neural", non_neural)):
        v = [p[k] for k in keys]
        how = (f"unweighted mean of the {len(keys)} listed superclusters' purity against "
               "SEA-AD subclass")
        out[name] = {
            "members": sorted(keys),
            "mean_purity": {"value": float(st.fmean(v)), "how": how},
            # The prose in this section is written in percent, and the ledger's hand-declared
            # path compares a stored value to the written token without a unit conversion.
            "mean_purity_percent": {"value": 100 * float(st.fmean(v)), "how": how + ", in percent"},
            "min_purity": {"value": float(min(v)), "how": "the worst-described member"},
            "max_purity": {"value": float(max(v)), "how": "the best-described member"},
        }
    hi = max(neuron, key=lambda k: p[k])
    how_hi = ("the one neuronal supercluster whose purity sits in the glial range, so the split "
              "by class is a tendency rather than a partition")
    out["neuron_exception"] = {
        "cell_type": hi,
        "purity": {"value": float(p[hi]), "how": how_hi},
        "purity_percent": {"value": 100 * float(p[hi]), "how": how_hi + ", in percent"},
    }
    return out


def native_class_of_the_moderating_seven() -> dict:
    """What ROSMAP's own annotation calls the cell types the moderation result rests on.

    THE JOIN THIS ANSWERS. Figure 5C splits the abundance-preserving comparison by cell class, and
    that split is asserted in the ABC vocabulary this project mapped into. ROSMAP annotated the
    same nuclei independently, in both components, so its class column is a check on the split
    that owes nothing to the mapping. Reported in percent, which is the unit the label section
    of the Methods is written in.
    """
    nat = json.loads((CANON / "interpretability/native_class_crosswalk.json").read_text())
    mod = json.loads((CANON / "interpretability/moderation_abundance_floor_report.json").read_text())
    clears = mod["floor"]["clears_its_own_floor"]["cell_types"]
    lead = "Splatter"
    shares = {ct: nat["per_cell_type"][ct]["pooled_neuronal_share"] for ct in clears}
    how = ("share of that supercluster's nuclei whose native class is neuronal, from each "
           "component's own class column, pooled over nuclei")
    return {
        "n_clearing": len(clears),
        "clearing_cell_types": sorted(clears),
        "min_neuronal_share_percent": {
            "value": 100 * min(shares.values()),
            "how": f"lowest of the {len(clears)} clearing cell types, {how}",
            "note": f"held by {min(shares, key=shares.get)}",
        },
        "max_neuronal_share_percent": {
            "value": 100 * max(shares.values()),
            "how": f"highest of the {len(clears)} clearing cell types, {how}",
        },
        "lead_population_neuronal_share_percent": {
            "value": 100 * nat["per_cell_type"][lead]["pooled_neuronal_share"],
            "how": f"the same share for the cell type single-cell-type removal ranks first, {how}",
            "note": "its multiregion side is the lower of the two and holds most of its nuclei",
        },
    }


def diagnosis_stratification() -> dict:
    """Does the brain-protein panel survive stratification on clinical diagnosis?

    THE TWO STRATIFICATIONS ANSWER DIFFERENT QUESTIONS, and that is the finding. `cogdx` is
    recorded at the last visit, alongside the cognitive composite the residual is built from, so
    conditioning on it removes part of the outcome: the two unimpaired strata lose a fifth of the
    outcome's spread. `dcfdx` is the same clinical judgement taken about three years earlier, and
    conditioning on it leaves the spread intact.

    Neither artifact stores the roster total or the paired spreads, so both are derived here.
    """
    at_death = json.loads((CANON / "modalities_snapshot/srm_by_diagnosis.json").read_text())
    pre = json.loads((CANON / "modalities_snapshot/srm_by_diagnosis_predeath.json").read_text())
    key = "SRM_round1_67prot|strata"
    ad, pd_ = at_death[key], pre[key]
    # Matched on the diagnostic CODE rather than the prose label, because the two blocks label
    # the same stratum differently ("AD/dementia (cogdx >=4)" against "dementia ~3y pre-death
    # (dcfdx >=4)") and a prefix match silently found nothing for one of them.
    order = ("1)", "2-3)", ">=4)")

    def by_order(block: dict) -> list[tuple[str, dict]]:
        out = []
        for code in order:
            hit = [k for k in block if code in k]
            if len(hit) != 1:
                raise ValueError(f"{code!r} matches {len(hit)} strata in {sorted(block)}")
            out.append((hit[0], block[hit[0]]))
        return out

    pre_rows, ad_rows = by_order(pd_), by_order(ad)
    total = sum(v["n"] for _, v in pre_rows)
    return {
        "panel": "SRM round 1, 67 brain proteins",
        "pre_death": {
            "strata": [{"stratum": k, "n": v["n"], "r": v["r"], "p": v["p"],
                        "outcome_sd": v["target_sd"]} for k, v in pre_rows],
            "n_total": {"value": total,
                        "how": "donors carrying a clinical diagnosis about three years before "
                               "death, summed over its three strata"},
            "r_min": {"value": min(v["r"] for _, v in pre_rows),
                      "how": "smallest of the three stratum correlations"},
            "r_max": {"value": max(v["r"] for _, v in pre_rows),
                      "how": "largest of the three stratum correlations"},
        },
        "at_death": {
            "strata": [{"stratum": k, "n": v["n"], "r": v["r"], "p": v["p"],
                        "outcome_sd": v["target_sd"]} for k, v in ad_rows],
        },
        "outcome_sd_unimpaired": {
            "pre_death": {"value": pre_rows[0][1]["target_sd"],
                          "how": "spread of the resilience residual among donors unimpaired "
                                 "three years before death"},
            "at_death": {"value": ad_rows[0][1]["target_sd"],
                         "how": "the same spread among donors unimpaired at the last visit"},
        },
    }


def attribution_stability() -> dict:
    """Mean inclusion frequency of each cell type's attribution leaderboard under bootstrap.

    The artifact stores one frequency per gene per cell type and no aggregate, so the roster mean
    the Results contrast against had no key. Reported over all 31 cell types, which is the roster
    the bootstrap ran on.
    """
    d = json.loads((CANON / "interpretability/captum_stability_bootstrap.json").read_text())
    pc = d["per_cell_type"]
    rows = list(pc.values()) if isinstance(pc, dict) else pc
    means = [st.fmean([g["inclusion_frequency"] for g in r["top_genes"]]) for r in rows]
    return {
        "n_cell_types": len(means),
        "roster_mean": {"value": float(st.fmean(means)),
                        "how": "mean over cell types of the mean inclusion frequency of that "
                               "cell type's top genes"},
    }


def composition_only_baselines() -> dict:
    """What the five learners reach when composition is the whole input.

    The baseline table's three feature sets are not nested: [A] is expression, [C] is the 31
    cell-type proportions ON THEIR OWN, and [A+C+E] concatenates both with the communication
    summaries. The [C] arm is therefore an abundance-only baseline, and no producer aggregated it,
    so the range the Results quote had no key.

    THE TARGET IS THE GLOBAL COGNITIVE COMPOSITE, which is what this panel was run against. It is
    a different quantity from the resilience residual the later arms use, so this range bounds what
    abundance carries of cognition and says nothing about what it carries of the residual.
    """
    import csv
    rows = [r for r in csv.DictReader((ROOT / "tables/baseline_table.csv").open())
            if "[C]" in r.get("display_name", "")]
    vals = sorted(float(r["r2_mean"]) for r in rows)
    how = ("held-out R2 of a learner given the 31 cell-type proportions alone, against the global "
           "cognitive composite")
    return {
        "n_methods": len(vals),
        "methods": sorted(r["display_name"] for r in rows),
        "worst": {"value": vals[0], "how": f"lowest {how}"},
        "best": {"value": vals[-1], "how": f"highest {how}"},
        "mean": {"value": float(st.fmean(vals)), "how": f"mean {how}, over the five"},
    }


def row_content() -> dict:
    """Cross-cohort agreement of each deployed row's expression profile.

    The scores are stored per region and per cell type. The figure the manuscript quotes is
    the median ACROSS REGIONS for each cell type, which is a different aggregation from the
    median across cell types for each region and gives a different range.
    """
    blob = json.loads(ROW_CONTENT.read_text())["row_content_scores"]
    regions = list(blob)
    types = sorted({t for r in regions for t in blob[r]})
    per_ct = {}
    for t in types:
        vals = [blob[r][t]["centred_spearman"] for r in regions
                if t in blob[r] and blob[r][t].get("centred_spearman") is not None]
        if vals:
            per_ct[t] = st.median(vals)
    per_region = {r: st.median([v["centred_spearman"] for v in blob[r].values()
                                if v.get("centred_spearman") is not None]) for r in regions}
    return {
        "median_over_regions_per_cell_type": per_ct,
        "min_over_cell_types": {"value": min(per_ct.values()),
                                "cell_type": min(per_ct, key=per_ct.get)},
        "max_over_cell_types": {"value": max(per_ct.values()),
                                "cell_type": max(per_ct, key=per_ct.get)},
        "headline_row": {"value": per_ct.get("Splatter"),
                         "note": "the roster entry carrying the occlusion claim"},
        "headline_row_rank_descending": {
            "value": sorted(per_ct, key=per_ct.get, reverse=True).index("Splatter") + 1,
            "note": "its position when the sixteen are ranked best-agreeing first, which is why "
                    "every label restriction that lifts the R2 field drops this row",
        },
        "n_regions": len(regions),
        "n_cell_types": len(per_ct),
        "not_this_aggregation_median_over_cell_types_per_region": per_region,
    }


def _checkpoint_parameter_count() -> int:
    """Parameters in the deployed encoder, counted from a checkpoint.

    A parameter count typed from an architecture diagram drifts the moment a layer changes.
    Counting the tensors the run actually saved cannot.
    """
    import glob
    import torch

    f = sorted(glob.glob(str(CANON / "p5_canonical_seed42/fold0/checkpoints/best-*.ckpt")))
    if not f:
        return None
    sd = torch.load(f[0], map_location="cpu", weights_only=False).get("state_dict", {})
    return int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))


def configuration() -> dict:
    """Pipeline settings the Methods reports, read from the files that actually set them.

    A Methods section states thresholds, panel sizes and optimiser settings, and none of them
    is a result, so no producer stores them. The alternative to reading them here is quoting a
    config from memory, which is how a stated threshold drifts from the one that ran.

    The gene panel is read from the deployed artifact rather than from the config, because the
    config's `n_genes` is a declaration the tensors could in principle contradict.
    """
    import yaml

    canonical = yaml.safe_load((ROOT / "configs/resdec_mhe/canonical.yaml").read_text())
    default = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    genes = np.load(ROOT / "data/precomputed/gene_names.npy", allow_pickle=True)
    tensors = sorted((ROOT / "data/precomputed").glob("R*.pt"))

    pre, samp = default["data"]["preprocessing"], default["data"]["cell_sampling"]
    tr = canonical["training"]
    val_sizes = sorted({len(f["val"]) for f in splits["folds"]})
    return {
        "gene_panel_deployed": {
            "value": int(len(genes)),
            "how": "length of data/precomputed/gene_names.npy, the panel every tensor carries",
        },
        "hvg_per_population": {"value": int(pre["n_hvg"]),
                               "how": "data.preprocessing.n_hvg in configs/default.yaml"},
        "counts_per_nucleus": {"value": float(pre["target_sum"]),
                               "how": "data.preprocessing.target_sum, the normalisation target"},
        "min_cells_per_gene": {"value": int(pre["min_cells_per_gene"]),
                               "how": "data.preprocessing.min_cells_per_gene"},
        "max_nuclei_per_cell_type": {"value": int(samp["max_cells_per_type"]),
                                     "how": "data.cell_sampling.max_cells_per_type"},
        "learning_rate": {"value": float(tr["lr"]),
                          "how": "training.lr in configs/resdec_mhe/canonical.yaml"},
        "weight_decay": {"value": float(tr["weight_decay"]), "how": "training.weight_decay"},
        "max_epochs": {"value": int(tr["max_epochs"]), "how": "training.max_epochs, canonical"},
        "early_stopping_patience": {"value": int(tr["early_stopping"]["patience"]),
                                    "how": "training.early_stopping.patience, canonical"},
        "batch_size": {"value": int(canonical["data"]["dataloader"]["batch_size"]),
                       "how": "data.dataloader.batch_size, canonical"},
        "d_embed": {"value": int(default["model"]["d_embed"]),
                    "how": "model.d_embed, the per-branch embedding width"},
        "inducing_points": {"value": int(default["model"]["set_transformer"]["n_inducing_points"]),
                            "how": "model.set_transformer.n_inducing_points"},
        "n_donors_with_a_tensor": {"value": len(tensors),
                                   "how": "count of R*.pt files in data/precomputed"},
        "fold_val_min": {"value": min(val_sizes), "how": "smallest validation fold in splits.json"},
        "fold_val_max": {"value": max(val_sizes), "how": "largest validation fold in splits.json"},
        "split_seed": {"value": int(splits["metadata"]["random_state"]),
                       "how": "metadata.random_state in outputs/splits.json"},
        "dropout": {"value": float(default["model"]["dropout"]),
                    "how": "model.dropout, shared across both encoder branches"},
        "gradient_clip": {"value": float(default["training"].get("gradient_clip_val")),
                          "how": "training.gradient_clip_val"},
        "warmup_epochs": {"value": int(default["training"]["scheduler"]["warmup_epochs"]),
                          "how": "training.scheduler.warmup_epochs, linear warmup before cosine"},
        "trainable_parameters": {
            "value": _checkpoint_parameter_count(),
            "how": "summed numel over the seed-42 fold-0 best checkpoint's state dict",
        },
        "n_batch_indicators": {
            "value": int(json.loads(
                (ROOT / "outputs/canonical/interpretability/nuisance_explains_prediction.json"
                 ).read_text())["n_nuisance_columns"]) - 36,
            "how": "the 92-column nuisance block minus its 36 named columns, namely three "
                   "scalars, 31 composition fractions, post-mortem interval and the batch "
                   "count; the remainder are one-hot snRNA library batches",
        },
        "baseline_fdr_alpha": {
            "value": 0.05,
            "how": "DEFAULT_ALPHA in scripts/resdec_mhe/interpretability/"
                   "run_baseline_fdr_correction.py, the level the 22 Stouffer p-values are "
                   "corrected at",
        },
        "n_tests_per_moderation_method": {
            "value": int(len(genes)) * int(canonical["model"]["n_cell_types"]),
            "how": "cell types times genes, the number of (cell type, gene) pairs each "
                   "moderation method fits",
        },
    }


def differential_expression() -> dict:
    """How far the best single gene fell short, per method.

    The per-cell-type summaries are CSV and the checker reads JSON, so the two figures the
    manuscript needs are lifted here. The count of significant genes is zero under both methods,
    and a zero is uninformative on its own; the SMALLEST adjusted p says how far zero was from
    one, which is what RES-08 asks a null result to report.
    """
    import csv

    out = {}
    for name, sub in (("wilcoxon", ""), ("deseq2", "_deseq2")):
        p = CANON / f"interpretability/de_resilient_vs_vulnerable{sub}/per_ct_summary.csv"
        rows = list(csv.DictReader(p.read_text().splitlines()))
        out[name] = {
            "n_significant": {"value": sum(int(r["n_sig_padj005"]) for r in rows),
                              "how": f"sum of n_sig_padj005 over {len(rows)} cell types in {p.name}"},
            "min_padj": {"value": min(float(r["min_padj"]) for r in rows),
                         "how": "smallest Benjamini-Hochberg adjusted p over every cell type "
                                "and gene"},
            "n_tests": {"value": sum(int(r["n_genes_tested"]) for r in rows),
                        "how": "sum of n_genes_tested, the cell-type by gene grid actually fitted"},
        }
    return out


def versions() -> dict:
    """Installed versions in the reporting interpreter, not reconstructed historical versions."""
    import importlib.metadata as md
    import sys as _sys

    out = {"python": {"value": ".".join(str(x) for x in _sys.version_info[:3]),
                      "how": "sys.version_info of the project interpreter"}}
    for pkg in ("scanpy", "anndata", "liana", "torch", "torch-geometric", "captum",
                "scikit-learn", "statsmodels", "scipy", "numpy", "pandas", "pydeseq2",
                "tabpfn", "pytorch-lightning", "xgboost"):
        try:
            full = md.version(pkg)
            out[pkg.replace("-", "_")] = {
                "value": full,
                # torch reports "2.8.0+cu129". The prose keeps the build tag, since the CUDA
                # build is part of what reproduces, but a number token stops at the plus, so
                # the ledger needs the base on its own key.
                "base": full.split("+")[0],
                "how": f"importlib.metadata.version({pkg!r})"}
        except Exception:                                     # noqa: BLE001
            out[pkg.replace("-", "_")] = {"value": None, "how": "not installed in this venv"}
    records = sorted(ROOT.glob("outputs/monocyte_quant/*/cmd_info.json"))
    salmon = {json.loads(r.read_text()).get("salmon_version") for r in records}
    if len(salmon) != 1:
        raise ValueError(f"monocyte quantification records disagree on the salmon version: {salmon}")
    out["salmon"] = {"value": salmon.pop(), "n_records": len(records),
                     "how": "salmon_version in every outputs/monocyte_quant/*/cmd_info.json"}
    return out


def blood_encoder_population() -> dict:
    """Count donors retained by the encoder's observed-platform eligibility rule."""
    source = CANON / "coverage_selection_by_platform.json"
    histogram = json.loads(source.read_text())["donors_by_n_platforms"]
    count = sum(int(n) for platforms, n in histogram.items() if int(platforms) >= 2)
    return {
        "effective_donors": {
            "value": count,
            "how": "sum donors_by_n_platforms entries with at least two platforms in "
                   "outputs/canonical/coverage_selection_by_platform.json",
            "note": "effective population of the blood-panel encoder; the loader retains "
                    "donors with at least two observed platforms",
        }
    }


def temporal_and_clinical_reporting() -> dict:
    """Source-bound counts and exact arithmetic for the promoted existing comparisons.

    The serum artifact rounds its add-one permutation p to four decimals. Recover the
    unique integer exceedance count compatible with that precision and the producer's
    literal N_NULL, then apply the original three-assay Bonferroni family. No target,
    prediction, null draw or fit is recomputed.
    """
    serum_rel = "outputs/canonical/modalities_snapshot/resilience_pred_vs_decline.json"
    producer_rel = "scripts/connection/modalities/resilience_pred_vs_decline.py"
    serum = json.loads((ROOT / serum_rel).read_text())
    tree = ast.parse((ROOT / producer_rel).read_text())
    counts = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "N_NULL" for t in node.targets)
              and isinstance(node.value, ast.Constant) and isinstance(node.value.value, int)]
    if len(counts) != 1:
        raise ValueError("Serum producer must declare one literal N_NULL for this binding")
    n_null = counts[0]
    reported_p = float(serum["p"])
    compatible = [n for n in range(n_null + 1)
                  if round((n + 1) / (n_null + 1), 4) == round(reported_p, 4)]
    if len(compatible) != 1:
        raise ValueError("Rounded serum p does not identify a unique add-one exceedance count")
    n_ge = compatible[0]
    exact_p = (n_ge + 1) / (n_null + 1)
    family_size = 3  # EXP-155 addendum 2: serum metabolome, plasma proteome, lipidome.
    matched_rel = "outputs/canonical/cogn_residual/matched_clinical_vs_composite.json"
    matched = json.loads((ROOT / matched_rel).read_text())
    slope_rel = ("outputs/canonical/cogn_residual/panel_slope_cogn_global/"
                 "p5_seed42/best_vs_tabpfn_summary.json")
    slope = json.loads((ROOT / slope_rel).read_text())
    expected_counts = [row["n"] for row in slope["per_fold"]]
    direct = json.loads((CANON / "decline_arm_two_seed_score.json").read_text())
    coverage_sources = []
    for seed, record in direct["per_seed"].items():
        source = json.loads((ROOT / record["source"]).read_text())
        scored = source["provenance"]["scored_donors_per_fold"]
        if [row[0] for row in scored] != expected_counts:
            raise ValueError(f"Direct decline seed {seed} has different scored-fold donor counts")
        coverage_sources.append(record["source"])
    split_rel = "outputs/splits_slope468.json"
    split = json.loads((ROOT / split_rel).read_text())
    if [len(fold["val"]) for fold in split["folds"]] != expected_counts:
        raise ValueError("Direct decline counts do not match its frozen validation folds")
    return {
        "serum_post_draw": {
            "source": serum_rel,
            "producer": producer_rel,
            "n_null": n_null,
            "n_null_at_or_above": n_ge,
            "add_one_denominator": n_null + 1,
            "bonferroni_numerator": family_size * (n_ge + 1),
            "reported_uncorrected_p": reported_p,
            "exact_uncorrected_p": exact_p,
            "family_size": family_size,
            "family_source": "docs/MASTER-INFO.md, EXP-155 addendum 2; original three assay tests",
            "bonferroni_p": {
                "value": family_size * exact_p,
                "how": "three-assay family times the exact add-one p; exceedance count uniquely "
                       "recovered from the stored four-decimal p and producer N_NULL",
                "note": "3 * (2 + 1) / (200 + 1) = 9/201; rounds to 0.0448, not 3 * 0.0149",
            },
        },
        "matched_cognitive_benchmark": {
            "source": matched_rel,
            "scoring_donors": {
                "value": sum(matched["per_fold"]["n_val_cog"]),
                "how": "sum of the five disjoint n_val_cog counts",
            },
            "visit_selection": "cogn_global visit closest to three years before death, "
                               "with a minimum one-year gap; actual producer rule",
            "producer": "scripts/connection/benchmark/matched_clinical_vs_composite.py",
        },
        "direct_decline": {
            "scoring_donors": {
                "value": sum(row["n"] for row in slope["per_fold"]),
                "how": "sum of disjoint scored-fold donor counts in " + slope_rel,
            },
            "source": slope_rel,
            "coverage_sources": coverage_sources + [split_rel],
            "stopping": "checkpoint selected on its scored fold; retrospective slope target",
        },
    }


def reporting_parameters() -> dict:
    """Expose source-defined display parameters and counts without fitting an estimator."""
    ci_producer = "scripts/connection/benchmark/clinical_discrimination_model_vs_blood.py"
    tree = ast.parse((ROOT / ci_producer).read_text())
    auc_ci = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "auc_ci")
    bounds = [ast.literal_eval(node.args[1]) for node in ast.walk(auc_ci)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "percentile" and len(node.args) > 1
              and isinstance(node.args[1], ast.List)]
    if len(bounds) != 1 or len(bounds[0]) != 2:
        raise ValueError("Clinical interval producer must declare one percentile pair")
    low, high = bounds[0]
    bootstrap_producer = "scripts/resdec_mhe/resilience_ops/score_serum_fused_arms.py"
    bootstrap_tree = ast.parse((ROOT / bootstrap_producer).read_text())
    bootstrap_ci = next(node for node in bootstrap_tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "_ci95")
    bootstrap_bounds = sorted({node.args[1].value for node in ast.walk(bootstrap_ci)
                              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                              and node.func.attr == "percentile" and len(node.args) > 1
                              and isinstance(node.args[1], ast.Constant)})
    if len(bootstrap_bounds) != 2:
        raise ValueError("Fold/donor interval producer must declare two percentile bounds")
    cox_producer = "scripts/connection/benchmark/prognostic_resilience_signature_cox.py"
    cox_tree = ast.parse((ROOT / cox_producer).read_text())
    critical = {node.left.value for node in ast.walk(cox_tree)
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)
                and isinstance(node.left, ast.Constant)
                and isinstance(node.right, ast.Subscript)
                and isinstance(node.right.value, ast.Attribute)
                and node.right.value.attr == "bse"}
    if len(critical) != 1:
        raise ValueError("Cox Wald interval producer must have one literal critical value")
    z_wald = next(iter(critical))
    quality = json.loads((CANON / "interpretability/rna_quality_nuisance.json").read_text())
    proxies = sorted(quality["quality_vs_target_and_prediction"])
    if proxies != ["mito_frac", "ribo_frac"]:
        raise ValueError("RNA quality binding requires the two recorded mito/ribo proxies")
    columns = json.loads((CANON / "interpretability/celltype_row_vs_technical.json").read_text())
    split = json.loads((ROOT / "outputs/splits.json").read_text())
    classifier_producers = [
        "scripts/connection/benchmark/clinical_discrimination_resilient.py",
        ci_producer,
    ]
    classifier_recipes = []
    for producer in classifier_producers:
        source_tree = ast.parse((ROOT / producer).read_text())
        constants = {target.id: ast.literal_eval(node.value)
                     for node in source_tree.body if isinstance(node, ast.Assign)
                     for target in node.targets if isinstance(target, ast.Name)
                     and target.id in {"SEED", "N_FOLDS"}}
        serum_c = []
        if producer == classifier_producers[0]:
            for node in ast.walk(source_tree):
                if (isinstance(node, ast.Assign)
                        and any(isinstance(target, ast.Name) and target.id == "C"
                                for target in node.targets)
                        and isinstance(node.value, ast.IfExp)):
                    test = node.value.test
                    if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                            and test.left.id == "name" and len(test.ops) == 1
                            and isinstance(test.ops[0], ast.NotEq)
                            and len(test.comparators) == 1
                            and isinstance(test.comparators[0], ast.Constant)
                            and test.comparators[0].value == "base"):
                        serum_c.append(ast.literal_eval(node.value.body))
        else:
            for node in ast.walk(source_tree):
                if (isinstance(node, ast.For) and isinstance(node.target, ast.Tuple)
                        and [target.id for target in node.target.elts if isinstance(target, ast.Name)]
                        == ["key", "X", "C"] and isinstance(node.iter, ast.Tuple)):
                    serum_c.extend(ast.literal_eval(entry.elts[2]) for entry in node.iter.elts
                                   if isinstance(entry, ast.Tuple) and len(entry.elts) == 3
                                   and isinstance(entry.elts[0], ast.Constant)
                                   and entry.elts[0].value == "serum")
        split_calls = [node for node in ast.walk(source_tree)
                       if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                       and node.func.id == "StratifiedKFold"]
        log_floors = [ast.literal_eval(node.args[0].args[1]) for node in ast.walk(source_tree)
                      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and node.func.attr == "log" and len(node.args) == 1
                      and isinstance(node.args[0], ast.Call)
                      and isinstance(node.args[0].func, ast.Attribute)
                      and node.args[0].func.attr == "clip" and len(node.args[0].args) == 3
                      and isinstance(node.args[0].args[1], ast.Constant)]
        if len(serum_c) != 1 or len(split_calls) != 1 or len(log_floors) != 1:
            raise ValueError(f"One serum C, log floor and stratified outer split required in {producer}")
        call = split_calls[0]
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        if (len(call.args) != 1 or not isinstance(call.args[0], ast.Name)
                or call.args[0].id != "N_FOLDS"
                or not isinstance(keywords.get("shuffle"), ast.Constant)
                or keywords["shuffle"].value is not True
                or not isinstance(keywords.get("random_state"), ast.Name)
                or keywords["random_state"].id != "SEED"):
            raise ValueError(f"Unexpected clinical classifier split contract in {producer}")
        classifier_recipes.append({"C": serum_c[0], "log_floor": log_floors[0], **constants})
    if classifier_recipes[0] != classifier_recipes[1]:
        raise ValueError("The wider and donor-matched serum classifier recipes disagree")
    classifier_recipe = classifier_recipes[0]
    return {
        "clinical_classifier_recipe": {
            "positive_log_floor": {"value": classifier_recipe["log_floor"],
                                   "sources": classifier_producers,
                                   "how": "existing literal lower clipping bound before logarithmic transformation"},
            "serum_C": {"value": classifier_recipe["C"], "sources": classifier_producers,
                        "how": "literal serum inverse regularization parameter in both producers"},
            "outer_folds": {"value": classifier_recipe["N_FOLDS"], "sources": classifier_producers,
                            "how": "N_FOLDS supplied to the diagnosis-stratified outer split"},
            "split_seed": {"value": classifier_recipe["SEED"], "sources": classifier_producers,
                           "how": "SEED supplied to the shuffled StratifiedKFold"},
        },
        "interval_level_percent": {
            "value": high - low,
            "source": ci_producer,
            "how": "width of the auc_ci producer's literal bootstrap percentile bounds",
            "bounds": bounds[0],
            "note": "nominal interval level; other intervals retain their own estimators",
        },
        "fold_donor_bootstrap_level_percent": {
            "value": bootstrap_bounds[1] - bootstrap_bounds[0],
            "source": bootstrap_producer,
            "how": "width of the producer's literal _ci95 percentile bounds",
            "bounds": bootstrap_bounds,
        },
        "cox_wald_level_percent": {
            "value": 100 * (st.NormalDist().cdf(z_wald) - st.NormalDist().cdf(-z_wald)),
            "source": cox_producer,
            "how": "nominal normal probability between the source Wald critical values",
            "critical_value": z_wald,
            "note": "the producer's 1.96 critical value implements the nominal95% Wald interval; "
                    "no confidence bounds are re-estimated",
        },
        "technical_columns_before_quality": {
            "value": columns["n_technical_columns"] - len(proxies),
            "how": "stored 63-column technical-plus-quality block minus the two named quality "
                   "proxies; celltype_row_vs_technical.build_technical documents the same block "
                   "as rna_quality_nuisance and adds only mito/ribo fractions",
            "sources": ["outputs/canonical/interpretability/celltype_row_vs_technical.json",
                        "outputs/canonical/interpretability/rna_quality_nuisance.json",
                        "scripts/audit/celltype_row_vs_technical.py",
                        "scripts/audit/rna_quality_nuisance.py"],
            "note": "separate technical block; excludes the 31 composition fractions",
        },
        "full_cohort_max_training_donors": {
            "value": max(len(fold["train"]) for fold in split["folds"]),
            "how": "maximum original training roster count over outputs/splits.json folds",
            "per_fold": [len(fold["train"]) for fold in split["folds"]],
        },
    }


def association_consensus_parameters() -> dict:
    """Read the executed producer's missing-method encoding without running its tests."""
    import hashlib

    relative = "scripts/resdec_mhe/resilience_ops/run_moderation_only_consensus.py"
    path = ROOT / relative
    source = path.read_bytes()
    tree = ast.parse(source)
    calls = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "np"
                and node.func.attr == "where" and len(node.args) == 3):
            continue
        condition, value, otherwise = node.args
        if (isinstance(condition, ast.Call) and isinstance(condition.func, ast.Attribute)
                and isinstance(condition.func.value, ast.Name)
                and condition.func.value.id == "np" and condition.func.attr == "isnan"
                and len(condition.args) == 1 and isinstance(condition.args[0], ast.Name)
                and condition.args[0].id == "p_matrix" and isinstance(otherwise, ast.Name)
                and otherwise.id == "p_matrix" and isinstance(value, ast.Constant)):
            calls.append((node.lineno, ast.literal_eval(value)))
    if len(calls) != 1:
        raise ValueError("Consensus producer must have one explicit missing-p encoding")
    line, value = calls[0]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError("Missing-method p encoding must be a source numeric literal")
    return {
        "missing_method_p_fill": {
            "value": value, "source": relative, "source_line": line,
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "how": "AST literal in np.where(np.isnan(p_matrix), value, p_matrix); "
                   "n_methods_used is counted before this existing producer step",
        }
    }


def assay_ridge_parameters() -> dict:
    """Bind the standalone assay ridges' penalty grid to the ALPHAS constant both producers execute."""
    import hashlib

    producers = ("scripts/connection/modalities/serum_heldout_corrected.py",
                 "scripts/connection/monocyte/run_resilience_arm.py")
    grids, hashes = {}, {}
    for rel in producers:
        source = (ROOT / rel).read_bytes()
        tree = ast.parse(source)
        calls = [node.value for node in tree.body if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "ALPHAS" for t in node.targets)]
        if len(calls) != 1 or not (isinstance(calls[0], ast.Call)
                                   and getattr(calls[0].func, "attr", "") == "logspace"):
            raise ValueError(f"{rel}: ALPHAS must be one np.logspace call")
        grids[rel] = tuple(ast.literal_eval(a) for a in calls[0].args)
        hashes[rel] = hashlib.sha256(source).hexdigest()
    if len(set(grids.values())) != 1:
        raise ValueError(f"assay ridges use different penalty grids: {grids}")
    low, high, count = next(iter(grids.values()))
    return {"penalty_grid_count": {"value": count, "log10_low": low, "log10_high": high,
                                   "sources": list(producers), "source_sha256": hashes,
                                   "how": "ALPHAS = np.logspace(low, high, count) in each producer"}}


def plotting_parameters() -> dict:
    """Bind the existing learning-curve boxplot to its executed whisker setting."""
    import hashlib
    import inspect

    import matplotlib as mpl
    from matplotlib.axes import Axes

    relative = "scripts/manuscript/figures/build_portfolio.py"
    source = (ROOT / relative).read_bytes()
    tree = ast.parse(source)
    learning = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "learning")
    calls = [n for n in ast.walk(learning)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "boxplot"]
    if len(calls) != 1:
        raise ValueError("Learning display must have one explicit boxplot call")
    explicit = [n.value for n in calls[0].keywords if n.arg == "whis"]
    value = ast.literal_eval(explicit[0]) if explicit else mpl.rcParams['boxplot.whiskers']
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError("The stated IQR whisker definition needs the executed numeric multiplier")
    implementation = inspect.getsource(Axes.boxplot)
    if not explicit and "mpl.rcParams['boxplot.whiskers']" not in implementation:
        raise ValueError("Inspect the installed boxplot's actual default resolution")
    return {
        "learning_boxplot_whisker_iqr_multiplier": {
            "value": value, "source": relative, "source_line": calls[0].lineno,
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "matplotlib_version": mpl.__version__,
            "how": "learning() leaves whis unset; installed Axes.boxplot reads "
                   "matplotlib.rcParams['boxplot.whiskers']" if not explicit else
                   "literal whis keyword in the executed learning boxplot",
            "implementation": inspect.getsourcefile(inspect.unwrap(Axes.boxplot)),
            "documentation": "https://matplotlib.org/3.10.8/api/_as_gen/matplotlib.axes.Axes.boxplot.html",
        }
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write the artifact; otherwise report only")
    ap.add_argument("--only", choices=["association_consensus_parameters", "plotting_parameters"],
                    help="refresh only source-parameter metadata, preserving all stored result derivations")
    a = ap.parse_args()

    if a.only:
        result = globals()[a.only]()
        print(json.dumps(result, indent=2))
        if a.write:
            existing = json.loads(OUT.read_text())
            existing[a.only] = result
            OUT.write_text(json.dumps(existing, indent=1) + "\n")
            print(f"wrote only {a.only} in {OUT}")
        return 0

    derived = {
        "_what": "Numbers the manuscript reports that no producer stores, recomputed here from "
                 "the primary caches so every one traces to a re-runnable derivation.",
        "_rerun": "scripts/manuscript/derive_manuscript_numbers.py --write, whenever a "
                  "prediction cache or a source artifact changes.",
        "efficacy": efficacy(),
        "prognostic": prognostic(),
        "row_content_transport": row_content(),
        "vgf_against_removal": vgf_against_removal(),
        "label_purity_by_class": label_purity_by_class(),
        "native_class_of_the_moderating_seven": native_class_of_the_moderating_seven(),
        "diagnosis_stratification": diagnosis_stratification(),
        "attribution_stability": attribution_stability(),
        "composition_only_baselines": composition_only_baselines(),
        "configuration": configuration(),
        "differential_expression": differential_expression(),
        "versions": versions(),
        "blood_encoder_population": blood_encoder_population(),
        "temporal_and_clinical_reporting": temporal_and_clinical_reporting(),
        "reporting_parameters": reporting_parameters(),
        "association_consensus_parameters": association_consensus_parameters(),
        "plotting_parameters": plotting_parameters(),
        "assay_ridge_parameters": assay_ridge_parameters(),
    }

    def show(node, at=""):
        if isinstance(node, dict):
            if "value" in node and not isinstance(node["value"], (dict, list)):
                print(f"  {at:52} {node['value']}")
                return
            for k, v in node.items():
                if not k.startswith("_"):
                    show(v, f"{at}.{k}" if at else k)
    show(derived)

    if a.write:
        OUT.write_text(json.dumps(derived, indent=1) + "\n")
        print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
