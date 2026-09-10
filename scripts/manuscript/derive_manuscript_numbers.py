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
            "note": "the labelled oracle-epoch ceiling; the epoch is chosen on the scored fold",
        },
        "canonical_two_seed_fold_mean": {
            "value": canon_fold_mean,
            "how": "mean over seeds of each seed's five-fold mean R2, seeds 21 and 42",
            "note": "the oracle-epoch comparator the selection premium is measured against",
        },
        "nested_fold_mean": {
            "value": nested_fold_mean,
            "how": "mean of the ten per-fold R2 across seeds 21 and 42 under nested selection",
            "note": "margins against baselines are fold-paired on this figure, not on the pooled one",
        },
        "nested_pooled_oof": {
            "value": nested_pooled,
            "how": "R2 over both seeds' out-of-fold predictions concatenated, 1032 rows over 516 donors",
            "note": "the deployable headline; each donor appears twice, once per seed",
        },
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
    """How well each arm predicts the residual against how well it predicts later decline.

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
            "note": "the line is fitted on five points and describes the series; it is not an "
                    "estimate to extrapolate from",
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
    """Installed versions of the result-critical packages, read from the environment.

    MET-07 asks for versions of result-critical tools and its exception allows a manifest to
    live in supplementary material. Both are served by reading them here: the prose can name a
    version that the ledger re-reads from the interpreter that ran the analysis, so a number in
    the Methods cannot drift from the environment the way a hand-typed one does.
    """
    import importlib.metadata as md
    import sys as _sys

    out = {"python": {"value": ".".join(str(x) for x in _sys.version_info[:3]),
                      "how": "sys.version_info of the project interpreter"}}
    for pkg in ("scanpy", "anndata", "liana", "torch", "torch-geometric", "captum",
                "scikit-learn", "statsmodels", "scipy", "numpy", "pandas", "pydeseq2",
                "tabpfn", "pytorch-lightning"):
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
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write the artifact; otherwise report only")
    a = ap.parse_args()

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
