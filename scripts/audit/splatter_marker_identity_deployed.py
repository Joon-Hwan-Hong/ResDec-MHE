"""Does the cell type the model actually SAW as Splatter carry the long-range SST signature?

WHY THIS EXISTS. EXP-309 and EXP-310 found that the ABC label `Splatter` collects a four-class mixture
in the multiregion component, which holds 95.1 percent of its cells, and that it is the worst-agreeing
of all 16 present types there. That put H2's biological identity in doubt and it was dropped from the
claim text.

BUT THAT IS A QUESTION ABOUT THE SOURCE ANNOTATION, NOT ABOUT WHAT THE MODEL READ. The model does not
see labels. It sees a per-cell-type pseudobulk row, and LOCO occludes exactly that row. So the identity
question that matters for H2 is: does the SPLATTER ROW carry the long-range SST/NPY/NOS1 signature,
relative to the other rows the same donor has? That owes nothing to either label system.

THE TEST. Per donor, rank the present cell types by expression of each marker in the deployed 4,785-gene
panel. Report where the Splatter row lands. A long-range projecting SST interneuron population should
lead on SST, NPY and NOS1 and NOT on PVALB, VIP or LAMP5, which mark the other interneuron classes.

THE CONTROL, without which the ranking means nothing. The same instrument is run on cell types whose
identity is not in question: MGE interneuron should lead on PVALB, CGE interneuron on VIP,
Oligodendrocyte on PLP1, Microglia on CSF1R.  If it cannot recover those, it cannot be trusted here.

WHAT `--by-component` ADDS, AND WHY THE POOLED NUMBER NEEDED IT. The cohort is a harmonization of two
independently sequenced components that sample this cell type on completely different scales. The DLPFC
component contributes 912 Splatter cells over 445 donors, roughly two per donor; the multiregion
component contributes 17,715 over 111 donors across six brain regions, median 99 per donor. So one
donor's Splatter row is a mean over two nuclei from one region and another's is a mean over hundreds
spanning six, and the pooled statistic averages the two without saying so. `--by-component` reports the
SAME rank statistic separately for donors whose cells come only from the DLPFC component, only from the
multiregion component, and from both, with a permutation test OF THE DIFFERENCE rather than two
separately-significant numbers. It writes a new artifact and leaves the pooled one alone.

THE ROSTER-SIZE CONFOUND THIS EXPOSES, which is why the adjusted block exists. The rank is taken among
the cell types a donor actually has, so a donor with more present types is ranking against more
competitors and share_rank_1 is mechanically harder for them. Any stratum comparison on the raw share
is therefore partly a comparison of roster sizes, and the percentile-rank block divides that out.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
PRE = ROOT / "data/precomputed"
OUT = ROOT / "outputs/canonical/interpretability/splatter_marker_identity_deployed.json"
OUT_BY_COMPONENT = (ROOT / "outputs/canonical/interpretability"
                    / "splatter_marker_identity_deployed_by_component.json")
# the harmonized object the deployed tensors were built from; its obs carries the component label
MERGED = ROOT / "data/snRNAseq/adata_ROSMAP_merged.h5ad"

# the canonical long-range projecting GABAergic signature, plus the other interneuron classes as
# NEGATIVES: a population that leads on all six would just be "the interneuron row".
TARGET = ["SST", "NPY", "NOS1", "CHODL"]
NEGATIVE = ["PVALB", "VIP", "LAMP5"]
CONTEXT = ["GAD1", "SLC17A7", "PLP1"]
# each control pairs a cell type with a marker whose identity nobody disputes
CONTROLS = {"MGE interneuron": "PVALB", "CGE interneuron": "VIP",
            "Oligodendrocyte": "PLP1", "Microglia": "CSF1R"}

STRATA = ("dlpfc_only", "multiregion_only", "both")
N_PERM = 20000
PERM_SEED = 0


def read_cat(obs, name):
    """Return (categories as object array, integer codes) for an obs column, categorical or not."""
    g = obs[name]
    if isinstance(g, h5py.Group):
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c)
                         for c in g["categories"][:]], dtype=object)
        return cats, g["codes"][:]
    v = g[:]
    a = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in v], dtype=object)
    cats, codes = np.unique(a, return_inverse=True)
    return cats, codes


def donor_components(deployed: set[str]) -> tuple[dict[str, str], dict]:
    """Assign every deployed donor to a cohort component from the merged object's own `dataset` column.

    Reads obs only. The matrix is 73 GB and is never touched. Also measures the two other cohort
    partitions that circulate in the docs so they can be told apart rather than conflated: the
    per-donor BRAIN REGION set is not the same partition as the component label, because the
    multiregion component also sampled PFC.
    """
    with h5py.File(MERGED, "r") as f:
        o = f["obs"]
        dcats, dcodes = read_cat(o, "dataset")
        icats, icodes = read_cat(o, "ROSMAP_IndividualID")
        rcats, rcodes = read_cat(o, "BrainRegion")
    dl = int(np.flatnonzero(dcats == "DLPFC")[0])
    mr = int(np.flatnonzero(dcats == "multiregion")[0])

    n_donor = len(icats)
    tab = np.zeros((n_donor, 2), dtype=np.int64)
    np.add.at(tab, (icodes, np.where(dcodes == mr, 1, 0)), 1)
    regions: dict[int, set] = collections.defaultdict(set)
    for r, i in zip(rcodes, icodes):
        regions[int(i)].add(int(r))

    assign: dict[str, str] = {}
    region_sets: dict[str, list[str]] = {}
    for i, name in enumerate(icats):
        d = str(name)
        if d not in deployed:
            continue
        has_dl, has_mr = tab[i, 0] > 0, tab[i, 1] > 0
        assign[d] = ("both" if has_dl and has_mr else "dlpfc_only" if has_dl else "multiregion_only")
        region_sets[d] = sorted(str(rcats[r]) for r in regions[i])

    counts = collections.Counter(assign.values())
    span = {d: len(v) for d, v in region_sets.items()}
    pfc1 = {d for d, v in region_sets.items() if v == ["PFC"]}
    pfc_only = sum(1 for v in region_sets.values() if v == ["PFC"])
    one_region = sum(1 for v in region_sets.values() if len(v) == 1)
    meta = {
        "source": f"{MERGED.name} obs `dataset` crossed with `ROSMAP_IndividualID` (obs only, no matrix)",
        "n_donors_in_merged_object": int(n_donor),
        "n_donors_with_a_deployed_tensor": len(assign),
        "n_merged_donors_without_a_deployed_tensor": int(n_donor - len(assign)),
        "strata": {s: int(counts.get(s, 0)) for s in STRATA},
        "dlpfc_component_any_cells": int(counts.get("dlpfc_only", 0) + counts.get("both", 0)),
        "multiregion_component_any_cells": int(counts.get("multiregion_only", 0)
                                               + counts.get("both", 0)),
        "donors_whose_only_brain_region_is_PFC": int(pfc_only),
        "donors_with_exactly_one_brain_region": int(one_region),
        "region_set_histogram": {"/".join(k): v for k, v in
                                 collections.Counter(tuple(v) for v in region_sets.values()
                                                     ).most_common()},
        "partitions_are_not_the_same_cut": (
            "The component label and the brain-region set are different partitions and the docs quote "
            "one figure from each. `dataset` splits the deployed roster into DLPFC-only, "
            "multiregion-only and both; the count of donors contributing ANY DLPFC-component cell is "
            "the complement of multiregion-only and hides the donors that carry both. The "
            "single-region count is larger than the PFC-only count because some single-region donors "
            "were sampled in a region other than PFC, and some PFC-sampled donors come from the "
            "multiregion component."),
    }
    return assign, meta, span, pfc1


def summarise(rs) -> dict:
    rs = np.asarray(rs)
    return {"n": int(rs.size), "median_rank": float(np.median(rs)),
            "share_rank_1": float((rs == 1).mean()), "share_top_3": float((rs <= 3).mean())}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score interval for a binomial share; behaves at 0 and 1 where the normal one does not."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = p.size
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)


def perm_diff(a: np.ndarray, b: np.ndarray, stat, rng, chunk: int = 2000) -> dict:
    """Two-sided permutation test OF THE DIFFERENCE in `stat` between two independent donor groups.

    The stratum label is what gets shuffled, so the null is "these donors are exchangeable between
    components", which is the hypothesis the strata comparison is actually making. Reporting that one
    stratum's share is high and the other's is not would not test this.

    `stat` takes a 2-D array and reduces along the LAST axis, so the whole null is built without a
    Python loop over permutations.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.size == 0 or b.size == 0:
        return {"n_a": int(a.size), "n_b": int(b.size), "note": "a stratum is empty"}
    obs = float(stat(a[None, :])[0] - stat(b[None, :])[0])
    pool = np.concatenate([a, b])
    na, n = a.size, pool.size
    null = np.empty(N_PERM)
    done = 0
    while done < N_PERM:
        k = min(chunk, N_PERM - done)
        idx = np.argsort(rng.random((k, n)), axis=1)
        perm = pool[idx]
        null[done:done + k] = stat(perm[:, :na]) - stat(perm[:, na:])
        done += k
    p = float((np.abs(null) >= abs(obs) - 1e-12).sum() + 1) / (N_PERM + 1)
    return {"n_a": int(na), "n_b": int(b.size), "stat_a": float(stat(a[None, :])[0]),
            "stat_b": float(stat(b[None, :])[0]), "difference": obs, "p_perm": p, "n_perm": N_PERM,
            "null_mean": float(null.mean()), "null_sd": float(null.std())}


# permutation statistics, each reducing along the LAST axis so the null builds in one vectorised pass
def s_rank1(x):
    return (x == 1).mean(-1)


def s_top3(x):
    return (x <= 3).mean(-1)


def s_median(x):
    return np.median(x, -1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-type", default="Splatter")
    ap.add_argument("--n-donors", type=int, default=0, help="0 = every donor (default)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the CONTROL cell types fail to lead on their own markers")
    ap.add_argument("--by-component", action="store_true",
                    help="also report the same statistic split by cohort component, to a new artifact")
    ap.add_argument("--out", default=None,
                    help="override the output path; default depends on --by-component")
    args = ap.parse_args()

    genes = [str(x) for x in np.load(PRE / "gene_names.npy", allow_pickle=True)]
    want = [m for m in TARGET + NEGATIVE + CONTEXT + list(CONTROLS.values()) if m in genes]
    gi = {m: genes.index(m) for m in want}

    files = sorted(glob.glob(str(PRE / "*.pt")))
    if args.n_donors:
        files = list(np.random.default_rng(0).choice(files, size=min(args.n_donors, len(files)),
                                                     replace=False))
    ranks: dict[str, list[int]] = {m: [] for m in gi}
    ctrl: dict[str, list[int]] = {c: [] for c in CONTROLS}
    n_present, order, absent = [], None, 0
    # per-donor detail, kept so the pooled block can be re-cut by stratum in one pass over 11 GB
    donors_scored: list[str] = []
    donors_absent: list[str] = []
    n_cells_backing: list[int] = []
    row_values: dict[str, list[float]] = {m: [] for m in gi}
    n_tied: dict[str, list[int]] = {m: [] for m in gi}
    ctrl_donors: dict[str, list[str]] = {c: [] for c in CONTROLS}

    for f in files:
        sid = Path(f).stem
        d = torch.load(f, map_location="cpu", weights_only=False)
        order = order or list(d["cell_type_order"])
        if list(d["cell_type_order"]) != order:
            raise RuntimeError(f"{sid}: cell_type_order differs from the first donor's; the rank "
                               f"index would not mean the same thing across donors")
        pb, cnt = d["pseudobulk"].numpy(), d["cell_counts"].numpy()
        present = np.flatnonzero(cnt > 0)
        ti = order.index(args.cell_type)
        if cnt[ti] == 0:
            absent += 1
            donors_absent.append(sid)
        else:
            n_present.append(len(present))
            donors_scored.append(sid)
            n_cells_backing.append(int(cnt[ti]))
            for m, idx in gi.items():
                ranks[m].append(int((pb[present, idx] > pb[ti, idx]).sum()) + 1)
                row_values[m].append(float(pb[ti, idx]))
                n_tied[m].append(int((pb[present, idx] == pb[ti, idx]).sum()))
        for ct, m in CONTROLS.items():
            if ct in order and cnt[order.index(ct)] > 0 and m in gi:
                ci = order.index(ct)
                ctrl[ct].append(int((pb[present, gi[m]] > pb[ci, gi[m]]).sum()) + 1)
                ctrl_donors[ct].append(sid)

    payload = {
        "cell_type": args.cell_type,
        "n_donors_scored": len(n_present),
        "n_donors_with_none": absent,
        "median_present_cell_types": float(np.median(n_present)),
        "target_markers": {m: summarise(ranks[m]) for m in TARGET if m in ranks},
        "negative_markers": {m: summarise(ranks[m]) for m in NEGATIVE if m in ranks},
        "context_markers": {m: summarise(ranks[m]) for m in CONTEXT if m in ranks},
        "positive_controls": {ct: {"marker": CONTROLS[ct], **summarise(v)}
                              for ct, v in ctrl.items() if v},
        "estimand": ("Rank of this cell type's DEPLOYED pseudobulk row among the rows the same donor "
                     "actually has, by single-marker expression, in the 4,785-gene panel the model "
                     "reads. 1 = highest. This is the row LOCO occludes."),
        "bounds": ("A leading RANK is not a purity measure: a row can lead on SST while containing "
                   "cells that are not SST, because the row is a mean. It says the population the "
                   "model reads under this name is dominated by that signature, which is what an "
                   "identity claim about the LOCO result needs, and not that every cell is one type. "
                   "Says nothing about the SOURCE annotation, which EXP-309/EXP-310 measured "
                   "separately and found mixed."),
    }

    if args.by_component:
        payload = add_component_strata(payload, args, order, gi, ranks, ctrl, n_present,
                                       donors_scored, donors_absent, n_cells_backing,
                                       row_values, n_tied, ctrl_donors)

    out_path = Path(args.out) if args.out else (OUT_BY_COMPONENT if args.by_component else OUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))

    print(f"{args.cell_type}: {payload['n_donors_scored']} donors scored, "
          f"{absent} with none, median {payload['median_present_cell_types']:.0f} present types\n")
    for label, block in (("TARGET (should LEAD)", "target_markers"),
                         ("NEGATIVE (should NOT lead)", "negative_markers"),
                         ("context", "context_markers")):
        print(f"  {label}")
        for m, v in payload[block].items():
            print(f"    {m:9s} median rank {v['median_rank']:>4.0f}   rank-1 {v['share_rank_1']:>6.1%}"
                  f"   top-3 {v['share_top_3']:>6.1%}")
    print("\n  POSITIVE CONTROLS, cell types whose identity nobody disputes")
    for ct, v in payload["positive_controls"].items():
        print(f"    {ct:22s} on {v['marker']:7s} median rank {v['median_rank']:>4.0f}"
              f"   rank-1 {v['share_rank_1']:>6.1%}")
    if args.by_component:
        report_component_strata(payload)
    print(f"\nwrote {out_path}")
    bad = [c for c, v in payload["positive_controls"].items() if v["median_rank"] > 3]
    if args.strict and bad:
        print(f"STRICT: control cell types failed to lead on their own marker: {bad}")
        return 1
    return 0


def add_component_strata(payload, args, order, gi, ranks, ctrl, n_present, donors_scored,
                         donors_absent, n_cells_backing, row_values, n_tied, ctrl_donors) -> dict:
    """Re-cut the pooled block by cohort component. Same estimand, same code path, new artifact."""
    deployed = set(donors_scored) | set(donors_absent)
    assign, part, span, pfc_only_donors = donor_components(deployed)
    missing = sorted(deployed - set(assign))
    if missing:
        raise RuntimeError(f"{len(missing)} deployed donors carry no component label: {missing[:5]}")

    scored = np.array(donors_scored, dtype=object)
    lab = np.array([assign[s] for s in scored], dtype=object)
    cells = np.asarray(n_cells_backing, float)
    npres = np.asarray(n_present, float)
    R = {m: np.asarray(v, float) for m, v in ranks.items()}
    V = {m: np.asarray(v, float) for m, v in row_values.items()}
    T = {m: np.asarray(v, float) for m, v in n_tied.items()}
    absent_by = collections.Counter(assign[s] for s in donors_absent)

    def block(mask, stratum: str) -> dict:
        if not mask.any():
            return {"n_donors_scored": 0, "median_present_cell_types": None,
                    "present_cell_types_q25_q75": None, "splatter_cells_backing_the_row": None,
                    "target_markers": {}, "negative_markers": {}, "context_markers": {},
                    "positive_controls": {},
                    "note": "no donor in this stratum has a cell of this type in the deployed tensor"}
        r: dict = {
            "n_donors_scored": int(mask.sum()),
            "median_present_cell_types": float(np.median(npres[mask])) if mask.any() else None,
            "present_cell_types_q25_q75": [float(np.percentile(npres[mask], 25)),
                                           float(np.percentile(npres[mask], 75))] if mask.any() else None,
            "splatter_cells_backing_the_row": {
                "median": float(np.median(cells[mask])), "q25": float(np.percentile(cells[mask], 25)),
                "q75": float(np.percentile(cells[mask], 75)), "min": float(cells[mask].min()),
                "max": float(cells[mask].max()), "total": float(cells[mask].sum())} if mask.any() else None,
        }
        for name, ms in (("target_markers", TARGET), ("negative_markers", NEGATIVE),
                         ("context_markers", CONTEXT)):
            r[name] = {}
            for m in ms:
                if m not in R:
                    continue
                rr = R[m][mask]
                s = summarise(rr)
                s["share_rank_1_ci95_wilson"] = wilson(int((rr == 1).sum()), rr.size)
                s["share_top_3_ci95_wilson"] = wilson(int((rr <= 3).sum()), rr.size)
                # detection diagnostic: a row value of exactly zero cannot lead unless everything ties
                z = V[m][mask] == 0
                s["share_row_value_exactly_zero"] = float(z.mean()) if rr.size else None
                s["share_rank_1_among_nonzero_rows"] = (float((rr[~z] == 1).mean())
                                                        if (~z).any() else None)
                s["share_rank_1_among_zero_rows"] = float((rr[z] == 1).mean()) if z.any() else None
                s["median_rows_tied_with_this_one"] = float(np.median(T[m][mask])) if rr.size else None
                # roster-size-adjusted position, 0 = top of the donor's own roster, 1 = bottom
                den = np.maximum(npres[mask] - 1.0, 1.0)
                s["median_rank_percentile"] = float(np.median((rr - 1.0) / den)) if rr.size else None
                r[name][m] = s
        r["positive_controls"] = {}
        for ct, m in CONTROLS.items():
            if not ctrl[ct]:
                continue
            cm = np.array([assign[s] for s in ctrl_donors[ct]], dtype=object)
            sub = np.asarray(ctrl[ct], float)[cm == stratum]
            if sub.size:
                r["positive_controls"][ct] = {"marker": m, **summarise(sub)}
        return r

    by = {}
    for s in STRATA:
        mask = lab == s
        b = block(mask, s)
        b["n_donors_with_none"] = int(absent_by.get(s, 0))
        b["n_donors_in_stratum"] = int(b["n_donors_scored"] + b["n_donors_with_none"])
        by[s] = b

    # ---- tests OF THE DIFFERENCE, not two separately-reported point estimates ----
    rng = np.random.default_rng(PERM_SEED)
    contrasts = {
        "dlpfc_only_vs_multiregion_only": (lab == "dlpfc_only", lab == "multiregion_only"),
        "dlpfc_only_vs_any_multiregion_cells": (lab == "dlpfc_only",
                                                (lab == "multiregion_only") | (lab == "both")),
    }
    tests: dict = {}
    for cname, (ma, mb) in contrasts.items():
        rec: dict = {"group_a": cname.split("_vs_")[0], "group_b": cname.split("_vs_")[1],
                     "per_marker": {}}
        markers = [m for m in TARGET + NEGATIVE if m in R]
        for m in markers:
            a, b = R[m][ma], R[m][mb]
            rec["per_marker"][m] = {
                "share_rank_1": perm_diff(a, b, s_rank1, rng),
                "share_top_3": perm_diff(a, b, s_top3, rng),
                "median_rank": perm_diff(a, b, s_median, rng),
                "median_rank_percentile": perm_diff(
                    (R[m][ma] - 1.0) / np.maximum(npres[ma] - 1.0, 1.0),
                    (R[m][mb] - 1.0) / np.maximum(npres[mb] - 1.0, 1.0),
                    s_median, rng),
            }
        for stat in ("share_rank_1", "share_top_3", "median_rank", "median_rank_percentile"):
            ps = np.array([rec["per_marker"][m][stat]["p_perm"] for m in markers])
            for m, q in zip(markers, bh(ps)):
                rec["per_marker"][m][stat]["q_bh_across_7_markers"] = float(q)
        # the roster size is itself different between strata, which is the confound the percentile
        # block divides out; measure it rather than assume it
        rec["present_cell_types"] = perm_diff(npres[ma], npres[mb], s_median, rng)
        rec["splatter_cells_backing_the_row"] = perm_diff(cells[ma], cells[mb], s_median, rng)
        # THE DISCRIMINATING CONTROL. If the target cell type's rank drops between components but the
        # cell types whose identity nobody disputes hold their own marker in both, the drop is about
        # THIS row. If the controls drop too, the drop is about the component or the roster size and
        # says nothing specific about this cell type. Same contrast, same instrument, same statistic.
        rec["positive_controls"] = {}
        for ct, mk in CONTROLS.items():
            if not ctrl[ct]:
                continue
            cm = np.array([assign[s] for s in ctrl_donors[ct]], dtype=object)
            cr = np.asarray(ctrl[ct], float)
            ga = np.isin(cm, np.unique(lab[ma]))
            gb = np.isin(cm, np.unique(lab[mb]))
            rec["positive_controls"][ct] = {
                "marker": mk,
                "share_rank_1": perm_diff(cr[ga], cr[gb], s_rank1, rng),
                "median_rank": perm_diff(cr[ga], cr[gb], s_median, rng),
            }
        tests[cname] = rec

    # ---- THE CUT THAT SEPARATES REGION SPAN FROM THE COMPONENT ITSELF ----
    #
    # The obvious reading of a component difference is that multiregion donors mix six brain regions
    # while DLPFC donors have one, so the row is a mixture of regional populations. That is a guess
    # until it is cut. Some multiregion-component donors were sampled in PFC ONLY, so they carry the
    # component's assay, mapping run and sequencing depth with the SAME region span as a DLPFC donor.
    # If they behave like the rest of their component, region span is not the mechanism.
    in_pfc1 = np.array([s in pfc_only_donors for s in scored])
    nspan = np.array([span[s] for s in scored], float)
    mr = lab == "multiregion_only"
    sub = {}
    for nm, mask in (("multiregion_only_PFC_region_only", mr & in_pfc1),
                     ("multiregion_only_more_than_one_region", mr & (nspan > 1)),
                     ("dlpfc_only_for_reference", lab == "dlpfc_only")):
        if not mask.any():
            sub[nm] = {"n_donors_scored": 0}
            continue
        rec = {"n_donors_scored": int(mask.sum()),
               "median_present_cell_types": float(np.median(npres[mask])),
               "median_cells_backing_the_row": float(np.median(cells[mask])),
               "markers": {}}
        for m in [x for x in TARGET + NEGATIVE if x in R]:
            rr = R[m][mask]
            rec["markers"][m] = {**summarise(rr),
                                 "share_rank_1_ci95_wilson": wilson(int((rr == 1).sum()), rr.size)}
        sub[nm] = rec
    span_tests = {}
    for a_name, b_name in (("multiregion_only_PFC_region_only", "multiregion_only_more_than_one_region"),
                           ("multiregion_only_PFC_region_only", "dlpfc_only_for_reference")):
        ma2 = {"multiregion_only_PFC_region_only": mr & in_pfc1,
               "multiregion_only_more_than_one_region": mr & (nspan > 1),
               "dlpfc_only_for_reference": lab == "dlpfc_only"}
        if not (ma2[a_name].any() and ma2[b_name].any()):
            continue
        span_tests[f"{a_name}_vs_{b_name}"] = {
            m: perm_diff(R[m][ma2[a_name]], R[m][ma2[b_name]], s_rank1, rng)
            for m in [x for x in TARGET + NEGATIVE if x in R]}

    # ---- THE OTHER ALTERNATIVE: cells per row, matched ----
    #
    # The components differ by two orders of magnitude in how many nuclei back the row, and a mean
    # over two cells is a near-single-cell profile that is extreme rather than diluted. That alone
    # could make a low-count row win a max-rank contest. The two variables are collinear across the
    # cohort, but NOT perfectly: some multiregion-component donors have as few Splatter cells as a
    # DLPFC donor. Restricting both sides to the overlapping cell-count window holds the mechanism
    # fixed and asks whether the component difference survives it.
    mr_any = lab != "dlpfc_only"
    dl_only = lab == "dlpfc_only"
    lo = float(max(cells[dl_only].min(), cells[mr_any].min()))
    hi = float(min(cells[dl_only].max(), cells[mr_any].max()))
    wa, wb = dl_only & (cells >= lo) & (cells <= hi), mr_any & (cells >= lo) & (cells <= hi)
    matched = {"window_cells_per_row": [lo, hi],
               "window_is_data_defined": "the overlap of the two components' observed cell-count ranges",
               "n_dlpfc_only": int(wa.sum()), "n_any_multiregion": int(wb.sum()),
               "median_cells_dlpfc_only": float(np.median(cells[wa])) if wa.any() else None,
               "median_cells_any_multiregion": float(np.median(cells[wb])) if wb.any() else None,
               "median_present_cell_types_dlpfc_only": float(np.median(npres[wa])) if wa.any() else None,
               "median_present_cell_types_any_multiregion": float(np.median(npres[wb])) if wb.any() else None,
               "per_marker": {}}
    if wa.any() and wb.any():
        for m in [x for x in TARGET + NEGATIVE if x in R]:
            ra, rb = R[m][wa], R[m][wb]
            matched["per_marker"][m] = {
                "dlpfc_only": {**summarise(ra),
                               "share_rank_1_ci95_wilson": wilson(int((ra == 1).sum()), ra.size)},
                "any_multiregion": {**summarise(rb),
                                    "share_rank_1_ci95_wilson": wilson(int((rb == 1).sum()), rb.size)},
                "share_rank_1_difference": perm_diff(ra, rb, s_rank1, rng),
                "median_rank_percentile_difference": perm_diff(
                    (ra - 1.0) / np.maximum(npres[wa] - 1.0, 1.0),
                    (rb - 1.0) / np.maximum(npres[wb] - 1.0, 1.0), s_median, rng)}
        ps = np.array([matched["per_marker"][m]["share_rank_1_difference"]["p_perm"]
                       for m in matched["per_marker"]])
        for m, q in zip(matched["per_marker"], bh(ps)):
            matched["per_marker"][m]["share_rank_1_difference"]["q_bh_across_7_markers"] = float(q)

    payload = dict(payload)
    payload["cell_count_matched_contrast"] = matched
    payload["cohort_partition"] = part
    payload["by_component"] = by
    payload["difference_tests"] = tests
    payload["region_span_within_multiregion_component"] = {
        "strata": sub, "difference_tests": span_tests,
        "why": ("Separates the number of brain regions a donor contributes from the component the "
                "cells were sequenced and ABC-mapped in. The PFC-only multiregion donors hold the "
                "component fixed and the region span fixed at one, which is the DLPFC donors' span.")}
    payload["stratification_note"] = (
        "The blocks under `by_component` use the identical estimand and the identical code path as "
        "the pooled block above; only the donor set changes. `difference_tests` shuffles the component "
        "label between donors, so its p is a test of the DIFFERENCE and not two separate one-sample "
        "verdicts. Read share_rank_1 alongside median_present_cell_types: the rank is taken among the "
        "cell types a donor actually has, so a stratum with a larger roster is ranking against more "
        "competitors and median_rank_percentile is the version of the statistic that divides that out.")
    payload["mechanism_under_test"] = (
        "`splatter_cells_backing_the_row` is the number of nuclei the donor's Splatter pseudobulk row "
        "is a mean over. It is the quantity that differs by two orders of magnitude between the "
        "components and the reason the pooled statistic needed splitting.")

    # The per-donor table costs one line to write and saves an 11 GB re-read for every later cut.
    side = OUT_BY_COMPONENT.with_name(OUT_BY_COMPONENT.stem + "_per_donor.npz")
    np.savez_compressed(
        side, donor=scored, component=lab, n_region=nspan, pfc_region_only=in_pfc1,
        n_present=npres, n_cells_backing=cells,
        **{f"rank_{m}": R[m] for m in R}, **{f"value_{m}": V[m] for m in V})
    payload["per_donor_table"] = str(side.relative_to(ROOT))
    return payload


def report_component_strata(payload) -> None:
    part, by, tests = payload["cohort_partition"], payload["by_component"], payload["difference_tests"]
    print("\n=== COHORT PARTITION, measured from the merged object's own `dataset` column ===")
    print(f"  merged object {part['n_donors_in_merged_object']} donors, "
          f"{part['n_donors_with_a_deployed_tensor']} with a deployed tensor "
          f"({part['n_merged_donors_without_a_deployed_tensor']} without)")
    for s in STRATA:
        print(f"    {s:18s} {part['strata'][s]:>4d}")
    print(f"  any DLPFC-component cell {part['dlpfc_component_any_cells']}, "
          f"only-PFC by region {part['donors_whose_only_brain_region_is_PFC']}, "
          f"exactly one region {part['donors_with_exactly_one_brain_region']}")

    print("\n=== SAME STATISTIC, BY COMPONENT ===")
    for s in STRATA:
        b = by[s]
        print(f"\n  --- {s}  (n scored {b['n_donors_scored']}, none {b['n_donors_with_none']}, "
              f"of {b['n_donors_in_stratum']} in stratum) ---")
        if not b["n_donors_scored"]:
            print("      no scored donor in this stratum")
            continue
        c = b["splatter_cells_backing_the_row"]
        print(f"      cells backing the row: median {c['median']:.0f} "
              f"(q25 {c['q25']:.0f}, q75 {c['q75']:.0f}, max {c['max']:.0f}); "
              f"present cell types median {b['median_present_cell_types']:.0f}")
        print(f"      {'marker':9s}{'n':>5}{'medrank':>9}{'rank-1':>9}{'CI95':>16}"
              f"{'top-3':>8}{'zerorow':>9}{'pct':>7}")
        for name in ("target_markers", "negative_markers"):
            for m, v in b[name].items():
                ci = v["share_rank_1_ci95_wilson"]
                print(f"      {m:9s}{v['n']:>5}{v['median_rank']:>9.0f}{v['share_rank_1']:>9.1%}"
                      f"   [{ci[0]:.3f},{ci[1]:.3f}]{v['share_top_3']:>8.1%}"
                      f"{v['share_row_value_exactly_zero']:>9.1%}{v['median_rank_percentile']:>7.2f}")

    for cname, rec in tests.items():
        print(f"\n=== TEST OF THE DIFFERENCE: {cname} ===")
        print(f"    roster size (present cell types) median {rec['present_cell_types']['stat_a']:.0f} "
              f"vs {rec['present_cell_types']['stat_b']:.0f}, p {rec['present_cell_types']['p_perm']:.4g}")
        print(f"    cells backing the row median {rec['splatter_cells_backing_the_row']['stat_a']:.0f} "
              f"vs {rec['splatter_cells_backing_the_row']['stat_b']:.0f}, "
              f"p {rec['splatter_cells_backing_the_row']['p_perm']:.4g}")
        print(f"    {'marker':9s}{'rank-1 a':>10}{'rank-1 b':>10}{'diff':>9}{'p':>9}{'q_BH':>8}"
              f"{'pct a':>8}{'pct b':>8}{'p_pct':>9}{'q_pct':>8}")
        for m, v in rec["per_marker"].items():
            r1, pc = v["share_rank_1"], v["median_rank_percentile"]
            print(f"    {m:9s}{r1['stat_a']:>10.1%}{r1['stat_b']:>10.1%}{r1['difference']:>+9.1%}"
                  f"{r1['p_perm']:>9.4g}{r1['q_bh_across_7_markers']:>8.3f}"
                  f"{pc['stat_a']:>8.2f}{pc['stat_b']:>8.2f}{pc['p_perm']:>9.4g}"
                  f"{pc['q_bh_across_7_markers']:>8.3f}")
        print("    CONTROL cell types, same contrast: does the instrument hold in BOTH components?")
        print(f"    {'cell type':24s}{'marker':9s}{'rank-1 a':>10}{'rank-1 b':>10}{'diff':>9}{'p':>9}"
              f"{'medrank a':>11}{'medrank b':>11}")
        for ct, v in rec["positive_controls"].items():
            r1, mr = v["share_rank_1"], v["median_rank"]
            print(f"    {ct[:23]:24s}{v['marker']:9s}{r1['stat_a']:>10.1%}{r1['stat_b']:>10.1%}"
                  f"{r1['difference']:>+9.1%}{r1['p_perm']:>9.4g}"
                  f"{mr['stat_a']:>11.0f}{mr['stat_b']:>11.0f}")

    rs = payload["region_span_within_multiregion_component"]
    print("\n=== REGION SPAN vs COMPONENT: multiregion donors sampled in PFC ONLY ===")
    print(f"    {'stratum':42s}{'n':>4}{'medcells':>10}{'rostersz':>10}"
          + "".join(f"{m:>9}" for m in ("SST", "NPY", "NOS1", "CHODL")))
    for nm, rec in rs["strata"].items():
        if not rec["n_donors_scored"]:
            print(f"    {nm:42s}   0")
            continue
        print(f"    {nm:42s}{rec['n_donors_scored']:>4}{rec['median_cells_backing_the_row']:>10.0f}"
              f"{rec['median_present_cell_types']:>10.0f}"
              + "".join(f"{rec['markers'][m]['share_rank_1']:>9.1%}"
                        for m in ("SST", "NPY", "NOS1", "CHODL")))
    for cname, rec in rs["difference_tests"].items():
        print(f"    p of the difference, {cname}:")
        print("      " + "  ".join(f"{m} {v['p_perm']:.4g}" for m, v in rec.items()))

    mt = payload["cell_count_matched_contrast"]
    print(f"\n=== CELLS PER ROW HELD MATCHED, window {mt['window_cells_per_row'][0]:.0f} to "
          f"{mt['window_cells_per_row'][1]:.0f} cells ===")
    print(f"    DLPFC-only n {mt['n_dlpfc_only']} (median {mt['median_cells_dlpfc_only']:.0f} cells, "
          f"roster {mt['median_present_cell_types_dlpfc_only']:.0f}) vs any-multiregion n "
          f"{mt['n_any_multiregion']} (median {mt['median_cells_any_multiregion']:.0f} cells, "
          f"roster {mt['median_present_cell_types_any_multiregion']:.0f})")
    print(f"    {'marker':9s}{'rank-1 dl':>11}{'CI95':>16}{'rank-1 mr':>11}{'CI95':>16}{'p':>9}{'q_BH':>8}")
    for m, v in mt["per_marker"].items():
        a, b, d = v["dlpfc_only"], v["any_multiregion"], v["share_rank_1_difference"]
        ca, cb = a["share_rank_1_ci95_wilson"], b["share_rank_1_ci95_wilson"]
        print(f"    {m:9s}{a['share_rank_1']:>11.1%}   [{ca[0]:.3f},{ca[1]:.3f}]"
              f"{b['share_rank_1']:>11.1%}   [{cb[0]:.3f},{cb[1]:.3f}]"
              f"{d['p_perm']:>9.4g}{d['q_bh_across_7_markers']:>8.3f}")


if __name__ == "__main__":
    raise SystemExit(main())
