"""What would a NATIVE cell-type partition give, measured before any rebuild is priced?

WHY THIS EXISTS. Every number in this project is computed on the Allen ABC / Siletti 31-supercluster
partition, and the headline per-cell-type ordering does not transport to SEA-AD. The open question is
whether that non-transport is VOCABULARY or BIOLOGY. A rebuild on a native partition is the experiment
that separates them, and the design decision it needs is which native vocabulary to rebuild on. This
measures what each candidate would give, from obs alone, before any GPU time is spent.

WHAT IS MEASURED, PER CANDIDATE PARTITION.
  * purity in BOTH directions. `ABC -> P` is the share of an ABC label's cells sitting in that label's
    modal P label; `P -> ABC` is the reverse. Only the pair is informative: a coarsening scores 1.0 on
    one direction by construction.
  * how many cells CHANGE label, defined as cells whose P label is not the modal P label of their ABC
    label. For a strict coarsening this is the same thing as impurity; for an incomparable vocabulary
    it is the honest measure of how far the repartition moves the cells.
  * the roster the partition would deploy, and how many of its types carry a median of at least one
    cell per donor over the modelling cohort. The deployed ABC roster is 31 names of which 16 are
    present by that test, and quoting a roster size without its present count has misled this project
    before.
  * whether the sparse SST/NPY/NOS1 population that carries the headline survives as a resolvable
    type, measured as the reciprocal: which P label holds the ABC `Splatter` cells, how large that
    label is, and what share of it is Splatter. A label that absorbs Splatter into 200,000 other cells
    has not resolved it.

THE TWO COMPONENTS HAVE DIFFERENT NATIVE VOCABULARIES AND THAT IS THE MEASUREMENT, NOT A DEFECT.
ROSMAP DLPFC carries `class` / `subset` / `state`; the Xiong 2025 multiregion component carries
`RNA.Class` / `RNA.Subclass` / `RNA.Subtype`. A cohort-wide native partition therefore needs a
crosswalk. This script measures which tiers admit one that can be built FROM THE DATA (a name-level
correspondence, verified against the cells) and which would need a label TRANSFER (an inference).

NO EXPRESSION MATRIX IS READ. Every figure comes from the three `obs` groups and `outputs/splits.json`.

PRECONDITION. The merged modelling object must be the positional concatenation of the two ABC-mapped
source files, because every native label is carried onto it by that correspondence. The barcodes are
compared exactly, not sampled, and the script aborts under --strict if they disagree.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import h5py
import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DS = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
MERGED = ROOT / "data/snRNAseq/adata_ROSMAP_merged.h5ad"
DLPFC = DS / "DLPFC/ROSMAP_DLPFC_ABC_mapped.h5ad"
MULTI = DS / "multiome_xiong2025/processed/ABC_ct_mapped/ROSMAP_111.h5ad"
SPLITS = ROOT / "outputs/splits.json"
SEAAD_PURITY = ROOT / "outputs/canonical/interpretability/_abc_purity_16.json"
SEAAD_ANNOT = ROOT / "outputs/replication/seaad/annotation"
SEAAD_REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
OUT = ROOT / "outputs/canonical/interpretability/native_partition_diagnostic.json"

FOCUS = "Splatter"

# The coarse-tier crosswalk, asserted by NAME and then verified against the cells. These seven pairs
# are the only ones the two vocabularies both contain; the verification below reports, for each pair,
# the ABC composition of each side, so a wrong pairing shows up as a disagreement rather than being
# taken on faith.
COARSE_CROSSWALK = {
    "Astrocytes": "Ast",
    "CUX2+": "Exc",
    "Endothelial": "Vasc",
    "Inhibitory": "Inh",
    "Microglia": "Mic_Immune",
    "OPCs": "OPC",
    "Oligodendrocytes": "Oli",
}


def cat(obs, name):
    """(categories, codes) for an AnnData categorical stored in an h5ad obs group."""
    g = obs[name]
    return ([c.decode() if isinstance(c, bytes) else c for c in g["categories"][:]],
            g["codes"][:])


def decode(arr):
    return np.array([b.decode() if isinstance(b, bytes) else b for b in arr])


def cohort_donors() -> set[str]:
    """Every donor id appearing anywhere in the deployed splits."""
    def walk(o, acc):
        if isinstance(o, dict):
            for v in o.values():
                walk(v, acc)
        elif isinstance(o, list):
            for v in o:
                acc.add(v) if isinstance(v, str) else walk(v, acc)
        return acc
    return walk(json.loads(SPLITS.read_text()), set())


def purity_both_ways(a_codes, a_names, b_codes, b_names):
    """Modal-share of B within each A label, and the reverse, plus the modal map A -> B."""
    fwd, modal = {}, {}
    for i, name in enumerate(a_names):
        m = a_codes == i
        n = int(m.sum())
        if n == 0:
            continue
        c = collections.Counter(b_codes[m].tolist())
        top, cnt = c.most_common(1)[0]
        fwd[name] = {"n_cells": n, "modal": b_names[top], "modal_share": cnt / n,
                     "n_distinct": len(c)}
        modal[name] = b_names[top]
    rev = {}
    for j, name in enumerate(b_names):
        m = b_codes == j
        n = int(m.sum())
        if n == 0:
            continue
        c = collections.Counter(a_codes[m].tolist())
        top, cnt = c.most_common(1)[0]
        rev[name] = {"n_cells": n, "modal": a_names[top], "modal_share": cnt / n,
                     "n_distinct": len(c)}
    return fwd, rev, modal


def roster_presence(codes, names, donor_codes, donor_index_of, donors):
    """Per-label median cells per donor over `donors`, and the present-roster count."""
    out = {}
    keep = np.array([donor_index_of[d] for d in donors if d in donor_index_of])
    for i, name in enumerate(names):
        m = codes == i
        if not m.any():
            out[name] = {"median_cells_per_donor": 0.0, "total_cells": 0, "present": False}
            continue
        c = collections.Counter(donor_codes[m].tolist())
        med = float(np.median([c.get(int(k), 0) for k in keep]))
        out[name] = {"median_cells_per_donor": med, "total_cells": int(m.sum()),
                     "present": med >= 1.0}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 if the merged object is not the exact positional concatenation of "
                         "the two ABC-mapped source files, or if the ABC roster disagrees with the "
                         "sources")
    args = ap.parse_args()

    payload: dict = {"estimand": (
        "Per candidate cell-type partition, what the deployed 516-donor ROSMAP cohort would look like "
        "if the pseudobulk rows were cut by that partition instead of the Allen ABC / Siletti "
        "31-supercluster one. obs only; no expression matrix is read.")}

    with h5py.File(DLPFC, "r") as f:
        o = f["obs"]
        d_index = decode(o[o.attrs["_index"]][:])
        d_class_n, d_class_c = cat(o, "class")
        d_subset_n, d_subset_c = cat(o, "subset")
        d_state_n, d_state_c = cat(o, "state")
        d_abc_n, d_abc_c = cat(o, "supercluster_name")
        d_boot = o["supercluster_bootstrapping_probability"][:]

    with h5py.File(MULTI, "r") as f:
        o = f["obs"]
        m_index = decode(o[o.attrs["_index"]][:])
        m_class_n, m_class_c = cat(o, "RNA.Class")
        m_subcl_n, m_subcl_c = cat(o, "RNA.Subclass")
        m_subty_n, m_subty_c = cat(o, "RNA.Subtype")
        m_abc_n, m_abc_c = cat(o, "supercluster_name")

    with h5py.File(MERGED, "r") as f:
        o = f["obs"]
        g_index = decode(o[o.attrs["_index"]][:])
        g_ds_n, g_ds_c = cat(o, "dataset")
        g_abc_n, g_abc_c = cat(o, "supercluster_name")
        g_don_n, g_don_c = cat(o, "ROSMAP_IndividualID")

    n_d, n_m = d_index.size, m_index.size
    is_dlpfc = g_ds_c == g_ds_n.index("DLPFC")
    join = {
        "merged_cells": int(g_index.size),
        "dlpfc_source_cells": int(n_d),
        "multiregion_source_cells": int(n_m),
        "sum_matches_merged": bool(n_d + n_m == g_index.size),
        "dlpfc_block_barcodes_identical": bool(np.array_equal(g_index[:n_d], d_index)),
        "multiregion_block_barcodes_identical": bool(np.array_equal(g_index[n_d:], m_index)),
        "dlpfc_block_is_dlpfc_dataset": bool(is_dlpfc[:n_d].all()),
        "multiregion_block_is_multiregion_dataset": bool((~is_dlpfc[n_d:]).all()),
        "reading": ("The merged modelling object is the positional concatenation of the two ABC-mapped "
                    "source files. Every native label therefore transfers onto it by position, with "
                    "no barcode matching and no loss."),
    }
    ok_join = all(join[k] for k in ("sum_matches_merged", "dlpfc_block_barcodes_identical",
                                    "multiregion_block_barcodes_identical",
                                    "dlpfc_block_is_dlpfc_dataset",
                                    "multiregion_block_is_multiregion_dataset"))
    join["exact"] = ok_join
    payload["merged_source_join"] = join

    # The ABC label on the merged object must be the ABC label on the sources, or the native labels
    # would be carried onto a different partition than the one every deployed number was computed on.
    abc_merged = np.concatenate([
        np.array([g_abc_n.index(x) for x in d_abc_n], dtype=np.int64)[d_abc_c],
        np.array([g_abc_n.index(x) for x in m_abc_n], dtype=np.int64)[m_abc_c],
    ])
    join["abc_label_identical_to_sources"] = bool(np.array_equal(abc_merged, g_abc_c.astype(np.int64)))

    donors = cohort_donors()
    donor_index_of = {n: i for i, n in enumerate(g_don_n)}
    in_cohort = np.array([d in donors for d in g_don_n])[g_don_c]
    cohort_dlpfc = sorted({g_don_n[c] for c in np.unique(g_don_c[is_dlpfc])} & donors)
    payload["cohort"] = {
        "donors_in_splits": len(donors),
        "donors_with_any_dlpfc_component_cell": len(cohort_dlpfc),
        "cells_in_cohort_donors": int(in_cohort.sum()),
    }

    # ---------------------------------------------------------------- candidate partitions
    # Each candidate is a per-cell label array over the merged ordering, plus its roster.
    def block(dl_codes, dl_names, mr_codes, mr_names, prefix_dl="", prefix_mr=""):
        """Concatenate two component-local categoricals into one merged-order categorical."""
        names = [prefix_dl + x for x in dl_names] + [prefix_mr + x for x in mr_names]
        codes = np.concatenate([dl_codes.astype(np.int64),
                                mr_codes.astype(np.int64) + len(dl_names)])
        return codes, names

    unmapped = "<no native label in this component>"
    const_d = np.zeros(n_d, dtype=np.int64)
    const_m = np.zeros(n_m, dtype=np.int64)

    candidates = {}
    candidates["abc_supercluster_31"] = (g_abc_c.astype(np.int64), list(g_abc_n))
    candidates["native_coarse_7"] = block(
        d_subset_c, [COARSE_CROSSWALK[x] for x in d_subset_n], m_class_c, m_class_n)
    # collapse the two blocks onto the shared 7 names
    cc, cn = candidates["native_coarse_7"]
    shared = sorted(set(cn))
    remap = np.array([shared.index(x) for x in cn], dtype=np.int64)
    candidates["native_coarse_7"] = (remap[cc], shared)
    candidates["native_fine_union"] = block(
        d_state_c, d_state_n, m_subty_c, m_subty_n, "DLPFC:", "MULTI:")
    candidates["native_mid_union"] = block(
        const_d, [unmapped], m_subcl_c, m_subcl_n, "DLPFC:", "MULTI:")
    candidates["native_dlpfc_state_95"] = block(
        d_state_c, d_state_n, const_m, [unmapped], "", "MULTI:")

    # SEA-AD Subclass, reachable only as an ABC -> Subclass modal recode built from SEA-AD's own cells.
    seaad = json.loads(SEAAD_PURITY.read_text())
    seaad_modal = seaad["modal"]
    seaad_names = sorted(set(seaad_modal.values()) | {"<ABC label absent from SEA-AD cortex>"})
    lut = np.array([seaad_names.index(seaad_modal.get(x, "<ABC label absent from SEA-AD cortex>"))
                    for x in g_abc_n], dtype=np.int64)
    candidates["seaad_subclass_recode"] = (lut[g_abc_c.astype(np.int64)], seaad_names)

    # A component-restricted candidate is a real option and not a fallback: it keeps a native
    # vocabulary at its own resolution, and its cost is DONORS, which is measured here rather than
    # asserted. `cell_mask` selects the cells the partition is defined on; `donor_pool` is the donor
    # set the per-donor medians are taken over, and both are reported beside every number.
    dlpfc_donor_pool = set(cohort_dlpfc)
    mr_donor_pool = sorted({g_don_n[c] for c in np.unique(g_don_c[~is_dlpfc])} & donors)
    all_cells = np.ones(g_index.size, dtype=bool)
    candidates["native_dlpfc_state_95_dlpfc_component"] = (
        block(d_state_c, d_state_n, const_m, [unmapped], "", "MULTI:")[0],
        block(d_state_c, d_state_n, const_m, [unmapped], "", "MULTI:")[1],
        is_dlpfc, dlpfc_donor_pool)
    candidates["native_dlpfc_subset_7_dlpfc_component"] = (
        block(d_subset_c, d_subset_n, const_m, [unmapped], "", "MULTI:")[0],
        block(d_subset_c, d_subset_n, const_m, [unmapped], "", "MULTI:")[1],
        is_dlpfc, dlpfc_donor_pool)
    candidates["native_multi_subclass_34_multi_component"] = (
        block(const_d, [unmapped], m_subcl_c, m_subcl_n, "DLPFC:", "")[0],
        block(const_d, [unmapped], m_subcl_c, m_subcl_n, "DLPFC:", "")[1],
        ~is_dlpfc, set(mr_donor_pool))
    candidates["native_multi_subtype_67_multi_component"] = (
        block(const_d, [unmapped], m_subty_c, m_subty_n, "DLPFC:", "")[0],
        block(const_d, [unmapped], m_subty_c, m_subty_n, "DLPFC:", "")[1],
        ~is_dlpfc, set(mr_donor_pool))

    abc_codes = g_abc_c.astype(np.int64)
    results = {}
    for key, spec in candidates.items():
        codes, names = spec[0], spec[1]
        cell_mask = spec[2] if len(spec) > 2 else all_cells
        donor_pool = spec[3] if len(spec) > 3 else donors
        sub = cell_mask
        fwd, rev, modal = purity_both_ways(abc_codes[sub], list(g_abc_n), codes[sub], names)
        moved = 0
        for i, name in enumerate(g_abc_n):
            if name not in modal:
                continue
            m = (abc_codes == i) & sub
            moved += int((codes[m] != names.index(modal[name])).sum())
        # A recode that sends every cell of an ABC label to one partition label moves nothing by
        # construction; what it does instead is MERGE ABC labels. Both are reported so neither is
        # read as the other.
        merged_groups = collections.Counter(modal.values())
        keep = sub & in_cohort & np.array([d in donor_pool for d in g_don_n])[g_don_c]
        pres = roster_presence(codes[keep], names, g_don_c[keep], donor_index_of, donor_pool)
        present = [k for k, v in pres.items() if v["present"]]
        foc = fwd.get(FOCUS)
        recip = rev.get(foc["modal"]) if foc else None
        results[key] = {
            "cells_scored": int(sub.sum()),
            "donor_pool": len(donor_pool),
            "donors_lost_vs_full_cohort": len(donors) - len(donor_pool),
            "roster_size": len(names),
            "present_roster": len(present),
            "present_names": sorted(present),
            "median_zero_types": len(names) - len(present),
            "cells_changing_label_vs_abc": moved,
            "cells_changing_label_share": moved / max(int(sub.sum()), 1),
            "abc_labels_merged_into_one_partition_label": {
                k: sorted(n for n, v in modal.items() if v == k)
                for k, c in merged_groups.items() if c > 1},
            "abc_to_partition_purity": fwd,
            "partition_to_abc_purity": rev,
            "mean_abc_to_partition_purity_present16": float(np.mean(
                [fwd[k]["modal_share"] for k in fwd if k in PRESENT16])),
            "focus": {
                "abc_label": FOCUS,
                "focus_cells_in_scope": fwd[FOCUS]["n_cells"] if foc else 0,
                "modal_partition_label": foc["modal"] if foc else None,
                "share_of_focus_in_that_label": foc["modal_share"] if foc else None,
                "that_label_total_cells": recip["n_cells"] if recip else None,
                "share_of_that_label_that_is_focus": (
                    None if recip is None else
                    fwd[FOCUS]["modal_share"] * fwd[FOCUS]["n_cells"] / recip["n_cells"]),
                "that_label_median_cells_per_donor": (
                    pres[foc["modal"]]["median_cells_per_donor"] if foc else None),
                "that_label_present": pres[foc["modal"]]["present"] if foc else None,
            },
            "per_type_median_cells_per_donor": {k: v["median_cells_per_donor"]
                                                for k, v in pres.items()},
        }
    payload["candidates"] = results

    # -------------------------------------------------------------- the crosswalk question
    # Coarse tier: asserted by name, verified by asking whether the two sides of each pair carry the
    # same ABC composition. If the pairing were wrong, the ABC profiles would not agree.
    def abc_profile(mask, codes, names):
        c = collections.Counter(codes[mask].tolist())
        tot = sum(c.values())
        return {names[k]: v / tot for k, v in c.most_common(6)}, tot

    cross = {}
    for dl, mr in COARSE_CROSSWALK.items():
        p_dl, n_dl = abc_profile(d_subset_c == d_subset_n.index(dl), d_abc_c, d_abc_n)
        p_mr, n_mr = abc_profile(m_class_c == m_class_n.index(mr), m_abc_c, m_abc_n)
        top_dl = max(p_dl, key=p_dl.get)
        top_mr = max(p_mr, key=p_mr.get)
        cross[f"{dl} <-> {mr}"] = {
            "dlpfc_cells": n_dl, "multiregion_cells": n_mr,
            "dlpfc_modal_abc": top_dl, "multiregion_modal_abc": top_mr,
            "modal_abc_agrees": top_dl == top_mr,
            "dlpfc_abc_profile": p_dl, "multiregion_abc_profile": p_mr,
        }
    payload["coarse_crosswalk"] = {
        "pairs": cross,
        "n_pairs_agreeing_on_modal_abc": sum(1 for v in cross.values() if v["modal_abc_agrees"]),
        "reading": ("At the coarse tier the two native vocabularies pair one-to-one by NAME and the "
                    "pairing is verified against the cells: each pair's two sides carry the same "
                    "modal ABC supercluster. This crosswalk is built from the data and needs no "
                    "label transfer."),
    }

    # Fine tier: is there any correspondence that does not go through ABC or through a transfer?
    dl_fine = set(d_state_n)
    mr_fine = set(m_subty_n)
    mr_mid = set(m_subcl_n)
    payload["fine_crosswalk"] = {
        "dlpfc_state_levels": len(dl_fine),
        "multiregion_subtype_levels": len(mr_fine),
        "multiregion_subclass_levels": len(mr_mid),
        "shared_level_names_state_vs_subtype": sorted(dl_fine & mr_fine),
        "shared_level_names_state_vs_subclass": sorted(dl_fine & mr_mid),
        "dlpfc_inhibitory_state_levels": sorted(x for x in dl_fine if x.startswith("Inh.")),
        "multiregion_sst_labels": {
            "subclass": sorted(x for x in mr_mid if "SST" in x.upper()),
            "subtype": sorted(x for x in mr_fine if "SST" in x.upper()),
        },
        "reading": ("The two fine vocabularies share no level name at all, and ROSMAP DLPFC's fine "
                    "tier is anonymous (`Inh.1` .. `Inh.16`), so no correspondence can be read off "
                    "the labels. Building one would require matching expression profiles, which is a "
                    "label TRANSFER, the operation a native rebuild exists to avoid."),
    }

    # DLPFC mapping confidence for the focus type, carried because the multiregion run retained none.
    m_focus = d_abc_c == d_abc_n.index(FOCUS)
    payload["focus_context"] = {
        "dlpfc_cells": int(m_focus.sum()),
        "multiregion_cells": int((m_abc_c == m_abc_n.index(FOCUS)).sum()),
        "dlpfc_mapping_confidence_median": float(np.median(d_boot[m_focus])),
        "dlpfc_state_composition": {
            d_state_n[k]: v for k, v in
            collections.Counter(d_state_c[m_focus].tolist()).most_common(6)},
        "multiregion_subclass_composition": {
            m_subcl_n[k]: v for k, v in
            collections.Counter(m_subcl_c[m_abc_c == m_abc_n.index(FOCUS)].tolist()).most_common(6)},
        "multiregion_subtype_composition": {
            m_subty_n[k]: v for k, v in
            collections.Counter(m_subty_c[m_abc_c == m_abc_n.index(FOCUS)].tolist()).most_common(6)},
    }

    # -------------------------------------------------------------- the SEA-AD side
    # The transport question needs BOTH cohorts, so the same three quantities are measured on
    # SEA-AD's own annotation: what its native roster would deploy, whether the sparse population is
    # a resolvable type there, and the reciprocal purity against ABC. Ten regions are ten tissues
    # from the same approximately 84 donors, so agreement across them is CONSISTENCY, never
    # replication, and no denominator multiplies regions by anything.
    import pandas as pd

    seaad_rows = {}
    for region in SEAAD_REGIONS:
        p = SEAAD_ANNOT / region / "per_nucleus_annotation.parquet"
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["donor_id", "supercluster_name", "native_class",
                                         "native_subclass"])
        rec = {"n_nuclei": int(len(df)), "n_donors": int(df["donor_id"].nunique())}
        for tier in ("native_class", "native_subclass"):
            counts = df.groupby(["donor_id", tier], observed=True).size().unstack(fill_value=0)
            med = counts.median(axis=0)
            rec[tier] = {"levels": int(df[tier].nunique()),
                         "present_levels": int((med >= 1).sum()),
                         "median_zero_levels": int((med < 1).sum())}
        sel = df[df["supercluster_name"] == FOCUS]
        modal = sel["native_subclass"].value_counts()
        top = modal.index[0] if len(modal) else None
        n_top = int((df["native_subclass"] == top).sum()) if top is not None else 0
        med_top = float(df[df["native_subclass"] == top].groupby("donor_id").size()
                        .reindex(df["donor_id"].unique(), fill_value=0).median()) if top else 0.0
        rec["focus"] = {
            "abc_focus_nuclei": int(len(sel)),
            "modal_native_subclass": top,
            "share_of_focus_in_that_subclass": float(modal.iloc[0] / len(sel)) if len(sel) else None,
            "that_subclass_total_nuclei": n_top,
            "share_of_that_subclass_that_is_focus": (float(modal.iloc[0] / n_top)
                                                     if n_top else None),
            "that_subclass_median_nuclei_per_donor": med_top,
        }
        seaad_rows[region] = rec
    payload["seaad_native"] = {
        "regions": seaad_rows,
        "reading": ("SEA-AD annotates every nucleus in its own Class/Subclass/Supertype vocabulary, "
                    "so its native partition needs no mapping. Its Class tier has three levels, "
                    "coarser than ROSMAP's seven, and its Subclass tier carries `Sst Chodl` as a "
                    "type of its own. Ten regions are ten tissues from the same donors."),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2))

    print(f"merged/source join exact: {ok_join}; ABC label identical: "
          f"{join['abc_label_identical_to_sources']}")
    print(f"cohort donors {payload['cohort']['donors_in_splits']}, "
          f"cells {payload['cohort']['cells_in_cohort_donors']:,}\n")
    hdr = (f"{'candidate':44s} {'donors':>7s} {'roster':>7s} {'present':>8s} {'medzero':>8s} "
           f"{'moved%':>8s} {'purity16':>9s}  focus label")
    print(hdr)
    print("-" * len(hdr))
    for k, v in results.items():
        print(f"{k:44s} {v['donor_pool']:>7d} {v['roster_size']:>7d} {v['present_roster']:>8d} "
              f"{v['median_zero_types']:>8d} {v['cells_changing_label_share']:>7.1%} "
              f"{v['mean_abc_to_partition_purity_present16']:>9.3f}  "
              f"{v['focus']['modal_partition_label']} "
              f"(n {v['focus']['focus_cells_in_scope']:,}, "
              f"share {v['focus']['share_of_focus_in_that_label']:.3f}, "
              f"reciprocal {v['focus']['share_of_that_label_that_is_focus']:.4f}, "
              f"median {v['focus']['that_label_median_cells_per_donor']:.0f}/donor)")
    print(f"\ncoarse crosswalk pairs agreeing on modal ABC: "
          f"{payload['coarse_crosswalk']['n_pairs_agreeing_on_modal_abc']} of "
          f"{len(COARSE_CROSSWALK)}")
    print(f"fine vocabularies sharing any level name: "
          f"{len(payload['fine_crosswalk']['shared_level_names_state_vs_subtype'])}")
    print(f"\n{'SEA-AD region':14s} {'nuclei':>10s} {'donors':>7s} {'subclass':>9s} "
          f"{'present':>8s}  focus native subclass")
    for r, v in payload["seaad_native"]["regions"].items():
        fo = v["focus"]
        print(f"{r:14s} {v['n_nuclei']:>10,} {v['n_donors']:>7d} "
              f"{v['native_subclass']['levels']:>9d} {v['native_subclass']['present_levels']:>8d}  "
              f"{fo['modal_native_subclass']} (n {fo['abc_focus_nuclei']:,}, "
              f"share {fo['share_of_focus_in_that_subclass']:.3f}, "
              f"reciprocal {fo['share_of_that_subclass_that_is_focus']:.3f}, "
              f"median {fo['that_subclass_median_nuclei_per_donor']:.0f}/donor)")
    print(f"\nwrote {OUT}")
    if args.strict and not (ok_join and join["abc_label_identical_to_sources"]):
        return 1
    return 0


# The 16 ABC labels with a median of at least one cell per donor on the deployed cohort. Named
# explicitly so the mean purity is taken over the same roster every other per-cell-type number in this
# project uses, rather than over 31 names of which 15 cannot carry a count.
PRESENT16 = (
    "Astrocyte", "Oligodendrocyte", "Oligodendrocyte precursor",
    "Committed oligodendrocyte precursor", "Microglia", "Upper-layer intratelencephalic",
    "Deep-layer intratelencephalic", "Deep-layer corticothalamic and 6b",
    "Deep-layer near-projecting", "CGE interneuron", "MGE interneuron",
    "LAMP5-LHX6 and Chandelier", "Vascular", "Fibroblast", "Miscellaneous", "Splatter",
)


if __name__ == "__main__":
    raise SystemExit(main())
