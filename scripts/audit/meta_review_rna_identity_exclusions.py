"""Does the monocyte-microglia same-person advantage survive without genetic and sex-chromosome genes?

Recomputes the EXP-340 population search (`peripheral_vs_central_myeloid.population_search`) with
gene sets removed from the shared monocyte-brain genes through `build(..., exclude_symbols=...)`.
Donors (136, batch B), the adjustment (sex, age at death, microglial nucleus count, monocyte
processed reads, intercept, standardized), the per-gene z-scoring, the same-minus-other statistic,
the 31 populations and the 1,000-draw maximum-over-populations null at seed 42 are the producer's
own code, unchanged.

Before any exclusion, the default (no exclusion) is checked against the saved results: every field
of both gene-set summaries in `peripheral_vs_central_myeloid.json`, the unrounded 31-population
means in `rna_population_gaps.npz`, and the 0.020907 additive-decomposition sum.

Exclusion sets, from GENCODE v44 gene records (the annotation behind the monocyte salmon index and
the symbol crosswalk), matched on gene_name:
  hla       every gene_name starting "HLA-"
  xy        every gene_name with a gene record on chrX or chrY (pseudoautosomal genes included)
  hla_xy    the union of the two
  mhc_xy    every gene_name with a chr6 gene record overlapping chr6:28,510,120-33,480,577
            (GRCh38 MHC), plus every HLA- name, plus xy

RUN: .venv/bin/python scripts/audit/meta_review_rna_identity_exclusions.py
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte import peripheral_vs_central_myeloid as P  # noqa: E402

GTF = Path("/host/milan/tank/Joon/__datasets/reference/GENCODE/gencode.v44.annotation.gtf.gz")
MHC = ("chr6", 28_510_120, 33_480_577)
OUT_DIR = ROOT / "outputs/canonical/meta_review_20261008/rna_identity"
GAPS_NPZ = (ROOT / "outputs/canonical/manuscript_figures/framework_display/reader_refinement_20261007"
            "/provenance/rna_population_gaps.npz")
CONTRIB = (ROOT / "outputs/canonical/manuscript_figures/six_figure_display/rna_timing"
           "/rna_all_transcript_contributions.json")
GENE_SETS = {"microglia_expressed_genes": "1633", "every_shared_gene": "1714"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_ATTR = re.compile(r'(gene_id|gene_name|gene_type) "([^"]+)"')


def read_gtf_genes(path: Path = GTF) -> pd.DataFrame:
    """One row per GTF `gene` record: chrom, start, end, gene_id, gene_name, gene_type."""
    rows = []
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 8)
            if parts[2] != "gene":
                continue
            a = dict(_ATTR.findall(parts[8]))
            rows.append((parts[0], int(parts[3]), int(parts[4]), a["gene_id"], a["gene_name"],
                         a.get("gene_type")))
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "gene_id", "gene_name", "gene_type"])


def exclusion_sets(genes: pd.DataFrame) -> dict[str, frozenset[str]]:
    hla = set(genes.loc[genes["gene_name"].str.startswith("HLA-"), "gene_name"])
    xy = set(genes.loc[genes["chrom"].isin(["chrX", "chrY"]), "gene_name"])
    chrom, lo, hi = MHC
    mhc = set(genes.loc[(genes["chrom"] == chrom) & (genes["end"] >= lo) & (genes["start"] <= hi),
                        "gene_name"])
    return {"hla": frozenset(hla), "xy": frozenset(xy), "hla_xy": frozenset(hla | xy),
            "mhc_xy": frozenset(mhc | hla | xy)}


def load_inputs():
    arm_all, cov = P.load_donors()
    arm = arm_all[arm_all["batch"] == "B_hiseq_76bp"].copy()
    tpm = pd.read_parquet(P.MATRIX / "gene_tpm.parquet")
    with np.load(P.PSEUDOBULK, allow_pickle=True) as z:
        pb = z["pseudobulk"]
        pos = {str(s): i for i, s in enumerate(z["subject_ids"])}
    panel = [str(g) for g in np.load(P.PANEL, allow_pickle=True)]
    cw = pd.read_csv(P.MATRIX / "gene_id_to_symbol.csv")
    id2sym = dict(zip(cw["gene_id"].astype(str), cw["gene_symbol"].astype(str)))
    return arm, cov, tpm, pb, pos, panel, id2sym


def run_set(arm, cov, tpm, pb, pos, panel, id2sym, exclude=None) -> dict:
    ids, raw, mono_all, mono_cols, brain_cols, expressed, brain = P.build(
        arm, tpm, pb, pos, panel, id2sym, exclude_symbols=exclude)
    n = len(ids)
    md = P.load_metadata(ids).reindex(ids)
    sex = pd.to_numeric(md["msex"], errors="coerce").to_numpy(float)
    age = pd.to_numeric(md["age_death"], errors="coerce").to_numpy(float)
    Zt = np.column_stack([sex, age, cov.loc[ids, "mg_cells"].to_numpy(float),
                          arm["num_processed"].to_numpy(float)])
    if not np.isfinite(Zt).all():
        raise RuntimeError("a covariate is missing")
    mono_shared_all = mono_all[:, mono_cols]
    genes_all = [panel[b] for b in brain_cols]
    out = {"n_donors": n, "_Zt": Zt, "_ids": ids}
    for gset, mask in (("microglia_expressed_genes", expressed),
                       ("every_shared_gene", np.ones(len(brain_cols), dtype=bool))):
        entry, detail = P.population_search(mono_shared_all, brain, brain_cols, mask, Zt)
        # The microglia contrast against its own one-population null (match_null), as in arm A.
        cols = np.asarray(brain_cols)[mask]
        C, _st = P.match_statistics(P.residualize(mono_shared_all[:, mask], Zt),
                                    P.residualize(brain[:, P.MICROGLIA, :][:, cols], Zt))
        nl = P.match_null(C, P.N_PERM, P.SEED)
        g = detail["gap_unrounded"]
        mg = g[P.CELL_TYPE_ORDER[P.MICROGLIA]]
        nmax = detail["null_max_draws"]
        out[gset] = {"summary": entry,
                     "microglia_gap_unrounded": mg,
                     "gap_unrounded": g,
                     "null_of_the_max_exceedances": int((nmax >= entry["microglia_gap"]).sum()),
                     "microglia_gap_in_null_of_the_max_sd": float((mg - nmax.mean()) / nmax.std()),
                     "microglia_own_null": {"p_gap": P.p_add_one(nl["_gaps"], _st["gap"]),
                                            "null_mean": nl["gap_null_mean"],
                                            "null_sd": nl["gap_null_sd"]},
                     "genes": [x for x, k in zip(genes_all, mask) if k]}
    return out


def main(out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = json.loads(P.OUT.read_text())["arm_a_donor_identity"]["specificity_gap_per_cell_type"]
    gaps_npz = np.load(GAPS_NPZ, allow_pickle=True)
    contrib = json.loads(CONTRIB.read_text())
    inputs = [P.MANIFEST, P.COVERAGE, P.MATRIX / "sample_qc.csv", P.MATRIX / "gene_tpm.parquet",
              P.MATRIX / "gene_id_to_symbol.csv", P.PSEUDOBULK, P.PANEL, P.OUT, GAPS_NPZ, CONTRIB,
              ROOT / "data/metadata_ROSMAP/metadata.csv", GTF, Path(P.__file__)]
    before = {str(p): sha(p) for p in inputs}

    arm, cov, tpm, pb, pos, panel, id2sym = load_inputs()

    # ---- default identity ----
    base = run_set(arm, cov, tpm, pb, pos, panel, id2sym)
    identity = {}
    for gset, suffix in GENE_SETS.items():
        mine = base[gset]
        names = [str(x) for x in gaps_npz["cell_types"]]
        npz_means = np.asarray(gaps_npz[f"mean_{suffix}"], float)
        ours = np.array([mine["gap_unrounded"][nm] for nm in names])
        identity[gset] = {
            # JSON round trip: the saved file stores the runner-up tuple as a list.
            "summary_equals_saved_json": json.loads(json.dumps(mine["summary"])) == saved[gset],
            "unrounded_means_equal_npz": bool(np.array_equal(ours, npz_means)),
            "unrounded_means_max_abs_difference": float(np.max(np.abs(ours - npz_means))),
            "n_genes": mine["summary"]["n_genes"],
            "microglia_gap": mine["summary"]["microglia_gap"],
            "microglia_rank": mine["summary"]["microglia_rank"],
            "p_for_microglia": mine["summary"]["null_of_the_max"]["p_for_microglia"],
            "ranking_equals_saved": list(mine["summary"]["gap"]) == list(saved[gset]["gap"])}
    identity["microglia_expressed_genes"]["decomposition_sum_saved"] = contrib["sum"]
    identity["microglia_expressed_genes"]["decomposition_sum_matches_unrounded_gap"] = bool(
        np.isclose(contrib["sum"], base["microglia_expressed_genes"]["microglia_gap_unrounded"],
                   rtol=0, atol=1e-12))
    ok = all(v["summary_equals_saved_json"] and v["unrounded_means_equal_npz"]
             and v["ranking_equals_saved"] for v in identity.values())
    ok = ok and identity["microglia_expressed_genes"]["decomposition_sum_matches_unrounded_gap"]
    print(json.dumps(identity, indent=1), flush=True)
    if not ok:
        raise SystemExit("the default does not reproduce the saved values; stopping before exclusions")

    # ---- exclusion lists ----
    genes = read_gtf_genes()
    sets = exclusion_sets(genes)
    # Gene-id cross-check: chromosome of each shared gene's own monocyte gene_id.
    keep = (np.asarray([tpm[s].to_numpy(float) for s in arm["sample"]]) >= P.MIN_TPM).mean(0) >= P.MIN_FRAC
    kept_ids = np.asarray(tpm.index)[keep]
    pset = set(panel)
    shared_ids = [g for g in kept_ids if id2sym.get(str(g)) in pset]
    id_chrom = dict(zip(genes["gene_id"], genes["chrom"]))
    id_start = dict(zip(genes["gene_id"], genes["start"]))
    id_end = dict(zip(genes["gene_id"], genes["end"]))
    def in_mhc(g):
        return id_chrom.get(g) == "chr6" and id_end[g] >= MHC[1] and id_start[g] <= MHC[2]
    by_id = {
        "hla": {id2sym[g] for g in shared_ids if id2sym[g].startswith("HLA-")},
        "xy": {id2sym[g] for g in shared_ids if id_chrom.get(g) in ("chrX", "chrY")}}
    by_id["hla_xy"] = by_id["hla"] | by_id["xy"]
    by_id["mhc_xy"] = by_id["hla_xy"] | {id2sym[g] for g in shared_ids if in_mhc(g)}
    unmapped_ids = [str(g) for g in shared_ids if g not in id_chrom]

    contrib_map = {r["gene"]: r["contribution"] for r in contrib["rows"]}
    base_genes = {gs: set(base[gs]["genes"]) for gs in GENE_SETS}
    results = {}
    for label, ex in sets.items():
        res = run_set(arm, cov, tpm, pb, pos, panel, id2sym, exclude=ex)
        entry = {"n_symbols_in_list": len(ex)}
        for gset in GENE_SETS:
            removed = sorted(base_genes[gset] - set(res[gset]["genes"]))
            if not set(res[gset]["genes"]) <= base_genes[gset]:
                raise RuntimeError("an exclusion added genes")
            s = res[gset]["summary"]
            entry[gset] = {
                "n_genes": s["n_genes"], "n_removed": len(removed), "removed": removed,
                "microglia_gap": res[gset]["microglia_gap_unrounded"],
                "microglia_rank": s["microglia_rank"], "n_populations": s["n_cell_types"],
                "runner_up": s["runner_up"],
                "population_search_p": s["null_of_the_max"]["p_for_microglia"],
                "null_of_the_max_mean": s["null_of_the_max"]["mean"],
                "null_of_the_max_sd": s["null_of_the_max"]["sd"],
                "null_of_the_max_exceedances_of_1000": res[gset]["null_of_the_max_exceedances"],
                "microglia_gap_in_null_of_the_max_sd": res[gset]["microglia_gap_in_null_of_the_max_sd"],
                "microglia_own_null": res[gset]["microglia_own_null"],
                "gap_per_population_rounded_ranked": s["gap"],
                "gap_per_population_unrounded": res[gset]["gap_unrounded"]}
            if gset == "microglia_expressed_genes":
                entry[gset]["removed_share_of_published_additive_decomposition"] = float(
                    sum(contrib_map[g] for g in removed) / contrib["sum"])
            gene_id_agrees = set(removed) == (by_id[label] & base_genes[gset])
            entry[gset]["gene_id_chromosome_crosscheck_agrees"] = bool(gene_id_agrees)
        results[label] = entry
        m = entry["microglia_expressed_genes"]; a = entry["every_shared_gene"]
        print(f"{label:7s} 1633-set: -{m['n_removed']:3d} -> {m['n_genes']} genes, gap "
              f"{m['microglia_gap']:+.4f} rank {m['microglia_rank']} p {m['population_search_p']:.4f} | "
              f"1714-set: -{a['n_removed']:3d} -> {a['n_genes']} genes, gap {a['microglia_gap']:+.4f} "
              f"rank {a['microglia_rank']} p {a['population_search_p']:.4f}", flush=True)

    after = {str(p): sha(p) for p in inputs}
    if before != after:
        raise RuntimeError("an input changed during the run")
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        head = None
    payload = {
        "question": "whether the monocyte-microglia same-person advantage and microglia's leading "
                    "position among 31 brain populations survive removal of HLA, sex-chromosome and "
                    "MHC-region genes",
        "population": "136 batch-B ROSMAP donors with a monocyte library and a brain tensor",
        "statistic": "mean over donors of same-person minus different-person across-gene Pearson "
                     "correlation, both sides residualized on intercept + standardized sex, age at "
                     "death, microglial nucleus count, monocyte processed reads, then z-scored per "
                     "gene across donors (producer functions, unchanged)",
        "inference": "maximum over 31 populations under 1,000 donor-label permutations, seed 42, "
                     "add-one p (floor 1/1001 = 0.001); microglia's own one-population null also given",
        "default_identity": identity,
        "exclusion_rules": {
            "annotation": str(GTF),
            "match": "gene_name of GENCODE v44 gene records against the crosswalk symbol the "
                     "producer pairs on; cross-checked against the chromosome of each shared "
                     "gene's own monocyte gene_id",
            "hla": "gene_name starts with HLA-",
            "xy": "gene_name has a gene record on chrX or chrY (pseudoautosomal genes included)",
            "hla_xy": "hla union xy",
            "mhc_xy": f"gene record on {MHC[0]} overlapping {MHC[1]:,}-{MHC[2]:,} (GRCh38), union "
                      "hla, union xy"},
        "shared_gene_ids_without_a_v44_gene_record": unmapped_ids,
        "exclusions": results,
        "provenance": {"script": str(Path(__file__).resolve().relative_to(ROOT)),
                       "script_sha256": sha(Path(__file__)), "git_head": head,
                       "producer": str(Path(P.__file__).resolve().relative_to(ROOT)),
                       "inputs_sha256": before, "inputs_unchanged": True,
                       "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS",
                                   "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                       "written_utc": datetime.now(timezone.utc).isoformat()},
    }
    (out_dir / "rna_identity_exclusions.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {(out_dir / 'rna_identity_exclusions.json').relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EXP-340 population search with identity genes removed.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="output directory")
    main(ap.parse_args().out_dir)
