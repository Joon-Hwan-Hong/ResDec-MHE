"""Is the monocyte-microglia same-person advantage genetic identity rather than shared myeloid state?

Three parts, each recomputing the published statistic with the producer's own functions
(`peripheral_vs_central_myeloid.population_search`, `match_statistics`, `residualize`, `build`):
mean over donors of same-person minus different-person across-gene Pearson correlation, both sides
residualized on intercept plus standardized sex, age at death, microglial nucleus count and monocyte
processed reads, genes z-scored across donors, 31 brain populations, maximum-over-populations
donor-label null of 1,000 draws at seed 42.

bootstrap  Donor bootstrap of microglia's advantage minus the runner-up's, from the saved per-donor
           gaps and the saved donor-by-donor matrices (rows and columns resampled together).
exclusion  Remove shared genes that are significant cis-eGenes on BOTH sides (two catalogue
           definitions), against size-matched and expression-matched random removals.
cis        In donors with WGS, add each gene's catalogue lead cis-SNP dosages to that gene's
           residualization on both sides; also score the genotype-fitted component alone, and
           KING kinship among the paired donors.

Pre-registration: outputs/canonical/review_cycle_20261009/genotype_control/PLAN.md.

RUN: .venv/bin/python scripts/audit/genotype_identity_control.py --part all --workers 12
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import subprocess
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.audit import meta_review_rna_identity_exclusions as R  # noqa: E402
from scripts.connection.monocyte import peripheral_vs_central_myeloid as P  # noqa: E402

OUT_DIR = ROOT / "outputs/canonical/review_cycle_20261009/genotype_control"
CAT_DIR = OUT_DIR / "catalogues"
GENO_DIR = OUT_DIR / "genotypes"
DS = Path("/host/milan/tank/Joon/__datasets")
EQTLGEN_FULL = DS / "eQTL-catalogs/eQTLGen/cis-eQTLs_full_20180905.txt.gz"
GTEX_TAR = DS / "eQTL-catalogs/GTEx-v10/GTEx_Analysis_v10_eQTL.tar"
SINGLEBRAIN_MG = DS / "eQTL-catalogs/SingleBrain_sn_eqtl_grch38/MG_eqtl_top_assoc.tsv.gz"
ONEK1K_FULL = DS / "OneK1K/eqtl/eqtl_table.tsv.gz"
WGS_DIR = DS / "__processed/rosmap/genomewide_fileset/62a44535c9324b55bd83ff3eb6ed3df8"
WGS_VARIANTS = (DS / "__processed/rosmap/harmonized_genotypes/16e6e9f4639388763d76b9689cdf1598"
                "/variants.parquet")
PLINK2 = "/host/milan/tank/Joon/__external_programs/plink2/plink2"
ONEK1K_CELL = "Classic Monocyte"
ALPHA = 0.05
N_BOOT, BOOT_SEED = 2000, 20261009
N_RAND, RAND_SEED = 1000, 20261009
N_CIS_NULL = 500
GENE_SETS = ("microglia_expressed_genes", "every_shared_gene")


def strip_version(g: str) -> str:
    return str(g).split(".", 1)[0]


# ---------------------------------------------------------------- context

def context() -> dict:
    """The producer's batch-B donors, genes and covariates, built by the producer's own code."""
    arm, cov, tpm, pb, pos, panel, id2sym = R.load_inputs()
    ids, raw, mono_all, mono_cols, brain_cols, expressed, brain = P.build(
        arm, tpm, pb, pos, panel, id2sym)
    keep = (raw >= P.MIN_TPM).mean(0) >= P.MIN_FRAC          # the same filter `build` applies
    kept_ids = np.asarray(tpm.index)[keep]
    md = P.load_metadata(ids).reindex(ids)
    Zt = np.column_stack([pd.to_numeric(md["msex"], errors="coerce").to_numpy(float),
                          pd.to_numeric(md["age_death"], errors="coerce").to_numpy(float),
                          cov.loc[ids, "mg_cells"].to_numpy(float),
                          arm["num_processed"].to_numpy(float)])
    if not np.isfinite(Zt).all():
        raise RuntimeError("a covariate is missing")
    syms = [panel[b] for b in brain_cols]
    if len(set(syms)) != len(syms):
        raise RuntimeError("a shared symbol repeats; column masks would not equal symbol exclusion")
    return {"arm": arm, "tpm": tpm, "pb": pb, "pos": pos, "panel": panel, "id2sym": id2sym,
            "ids": ids, "mono": mono_all[:, mono_cols], "brain": brain,
            "brain_cols": brain_cols, "expressed": expressed, "Zt": Zt, "symbols": syms,
            "gene_ids": [strip_version(kept_ids[c]) for c in mono_cols]}


def gene_set_masks(ctx: dict) -> dict[str, np.ndarray]:
    return {"microglia_expressed_genes": ctx["expressed"].copy(),
            "every_shared_gene": np.ones(len(ctx["brain_cols"]), dtype=bool)}


def search(mono, brain, brain_cols, mask, Zt, n_perm=P.N_PERM, seed=P.SEED) -> dict:
    """`population_search` plus the unrounded numbers the reading needs."""
    entry, detail = P.population_search(mono, brain, brain_cols, mask, Zt, n_perm, seed)
    g = detail["gap_unrounded"]
    mg_name = P.CELL_TYPE_ORDER[P.MICROGLIA]
    others = {k: v for k, v in g.items() if k != mg_name}
    best_other = max(others, key=others.get)
    nmax = detail["null_max_draws"]
    return {"n_genes": entry["n_genes"], "microglia_gap": g[mg_name],
            "microglia_rank": entry["microglia_rank"], "n_populations": entry["n_cell_types"],
            "best_other_population": best_other, "best_other_gap": others[best_other],
            "microglia_minus_best_other": g[mg_name] - others[best_other],
            "population_search_p": entry["null_of_the_max"]["p_for_microglia"],
            "null_of_the_max_mean": float(nmax.mean()), "null_of_the_max_sd": float(nmax.std()),
            "gap_unrounded": g, "_summary": entry}


# ---------------------------------------------------------------- part 1: bootstrap

def bootstrap_rows(gaps: np.ndarray, mg: int, ru: int, n_boot: int, seed: int) -> dict:
    """Resample donors' per-donor gaps (row gap = own match minus mean of the other n-1)."""
    n = len(gaps)
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    means = gaps[idx].mean(1)
    d_fixed = means[:, mg] - means[:, ru]
    d_best = means[:, mg] - np.delete(means, mg, axis=1).max(1)
    obs = gaps.mean(0)
    return summarise(obs[mg] - obs[ru], d_fixed, obs[mg] - np.delete(obs, mg).max(), d_best,
                     float((means.argmax(1) == mg).mean()))


def bootstrap_matrices(mats: np.ndarray, mg: int, ru: int, n_boot: int, seed: int) -> dict:
    """Resample donors on BOTH axes of each donor-by-donor matrix, so the different-person mean is
    rebuilt from resampled brain donors too. Same-person entries are the resample's diagonal; an
    off-diagonal entry pairing two copies of one donor is excluded from the different-person mean.
    """
    n = mats.shape[1]
    rng = np.random.default_rng(seed)
    gaps = np.empty((n_boot, mats.shape[0]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        sub = mats[:, idx][:, :, idx]
        diff = idx[:, None] != idx[None, :]
        same = np.diagonal(sub, axis1=1, axis2=2).mean(1)
        gaps[b] = same - sub[:, diff].mean(1)
    obs = np.array([np.diag(m).mean() - m[~np.eye(n, dtype=bool)].mean() for m in mats])
    return summarise(obs[mg] - obs[ru], gaps[:, mg] - gaps[:, ru],
                     obs[mg] - np.delete(obs, mg).max(),
                     gaps[:, mg] - np.delete(gaps, mg, axis=1).max(1),
                     float((gaps.argmax(1) == mg).mean()))


def summarise(obs_fixed, d_fixed, obs_best, d_best, p_rank1) -> dict:
    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return [float(lo), float(hi)]
    return {"microglia_minus_runner_up": {"observed": float(obs_fixed), "ci95": ci(d_fixed),
                                          "bootstrap_sd": float(d_fixed.std()),
                                          "fraction_of_resamples_le_0": float((d_fixed <= 0).mean())},
            "microglia_minus_best_other_in_each_resample": {
                "observed": float(obs_best), "ci95": ci(d_best),
                "fraction_of_resamples_le_0": float((d_best <= 0).mean())},
            "fraction_of_resamples_microglia_ranks_first": p_rank1}


def part_bootstrap() -> dict:
    z = np.load(R.GAPS_NPZ, allow_pickle=True)
    names = [str(x) for x in z["cell_types"]]
    saved = json.loads(P.OUT.read_text())["arm_a_donor_identity"]["specificity_gap_per_cell_type"]
    out = {"source": str(R.GAPS_NPZ.relative_to(ROOT)), "n_donors": int(len(z["donor_ids"])),
           "n_boot": N_BOOT, "seed": BOOT_SEED}
    for gset, suffix in (("microglia_expressed_genes", "1633"), ("every_shared_gene", "1714")):
        gaps, mats, means = z[f"gap_{suffix}"], z[f"matrices_{suffix}"], z[f"mean_{suffix}"]
        ru_name = saved[gset]["runner_up"][0]
        mg, ru = names.index(P.CELL_TYPE_ORDER[P.MICROGLIA]), names.index(ru_name)
        if not np.allclose(gaps.mean(0), means, rtol=0, atol=1e-12):
            raise RuntimeError("per-donor gaps do not average to the saved population means")
        mat_means = np.array([np.diag(m).mean() - m[~np.eye(len(m), dtype=bool)].mean()
                              for m in mats])
        if not np.allclose(mat_means, means, rtol=0, atol=1e-12):
            raise RuntimeError("saved matrices do not reproduce the saved population means")
        if round(float(means[mg]), 4) != saved[gset]["microglia_gap"]:
            raise RuntimeError("saved npz and producer JSON disagree on the microglial gap")
        out[gset] = {"n_genes": int(suffix), "runner_up": ru_name,
                     "microglia_gap": float(means[mg]), "runner_up_gap": float(means[ru]),
                     "per_donor_gap_bootstrap": bootstrap_rows(gaps, mg, ru, N_BOOT, BOOT_SEED),
                     "two_axis_matrix_bootstrap": bootstrap_matrices(mats, mg, ru, N_BOOT,
                                                                     BOOT_SEED)}
    return out


# ---------------------------------------------------------------- catalogues

def _significant_rows_eqtlgen() -> pd.DataFrame:
    p = CAT_DIR / "eqtlgen_fdr05.tsv"
    if not (CAT_DIR / "eqtlgen_fdr05.done").read_text().strip() == "rc=0":
        raise RuntimeError("the eQTLGen extract did not complete")
    d = pd.read_csv(p, sep="\t", usecols=["SNP", "SNPChr", "SNPPos", "Zscore", "AssessedAllele",
                                         "OtherAllele", "Gene", "FDR"])
    if (d["FDR"] >= ALPHA).any():
        raise RuntimeError("the eQTLGen extract kept a row at FDR >= 0.05")
    return d


def _significant_rows_onek1k() -> pd.DataFrame:
    if not (CAT_DIR / "onek1k_monocyte_fdr05.done").read_text().strip() == "rc=0":
        raise RuntimeError("the OneK1K extract did not complete")
    d = pd.read_csv(CAT_DIR / "onek1k_monocyte_fdr05.tsv", sep="\t")
    d = d[d["CELL_TYPE"] == ONEK1K_CELL]
    if d.empty or (d["FDR"] >= ALPHA).any():
        raise RuntimeError("the OneK1K extract is empty or kept a row at FDR >= 0.05")
    return d


def _gtex(tissue: str) -> pd.DataFrame:
    member = f"GTEx_Analysis_v10_eQTL_updated/{tissue}.v10.eGenes.txt.gz"
    with tarfile.open(GTEX_TAR) as t, gzip.open(t.extractfile(member), "rt") as f:
        d = pd.read_csv(f, sep="\t", usecols=["gene_id", "chr", "variant_pos", "ref", "alt",
                                              "qval"])
    return d


def catalogues() -> dict:
    """Per catalogue: the significant eGenes (Ensembl, unversioned) and their lead variant(s).

    Lead variants carry a build so they can be matched to the WGS fileset: GRCh37 positions match
    the fileset's `source_*` (b37 WGS) columns, GRCh38 positions its `chr38`/`pos38` columns.
    """
    eg = _significant_rows_eqtlgen()
    eg["absz"] = eg["Zscore"].abs()
    eg_lead = eg.sort_values("absz", ascending=False).drop_duplicates("Gene")
    ok = _significant_rows_onek1k()
    ok_lead = ok.sort_values("P_VALUE").drop_duplicates(["GENE_ID", "ROUND"])
    sb = pd.read_csv(SINGLEBRAIN_MG, sep="\t", usecols=["feature", "variant_id", "chr", "pos",
                                                        "ref", "alt", "qval"])
    sb = sb[sb["qval"] < ALPHA]
    gt = {t: _gtex(t) for t in ("Brain_Cortex", "Brain_Frontal_Cortex_BA9", "Whole_Blood")}
    gt = {t: d[d["qval"] < ALPHA] for t, d in gt.items()}

    def lead(chrom, pos, a1, a2, build):
        return pd.DataFrame({"chr": chrom.astype(str).str.replace("chr", "", regex=False),
                             "pos": pos.astype(int), "a1": a1.astype(str),
                             "a2": a2.astype(str), "build": build})
    cats = {
        "eqtlgen_blood": {
            "genes": set(eg["Gene"].map(strip_version)),
            "leads": lead(eg_lead["SNPChr"], eg_lead["SNPPos"], eg_lead["AssessedAllele"],
                          eg_lead["OtherAllele"], "GRCh37").assign(
                              gene=eg_lead["Gene"].map(strip_version).to_numpy()),
            "source": str(EQTLGEN_FULL), "version": "eQTLGen phase I cis-eQTL full, 2018-09-05",
            "threshold": "FDR < 0.05 (file's FDR column); lead = max |Z| per gene"},
        "onek1k_classical_monocyte": {
            "genes": set(ok["GENE_ID"].map(strip_version)),
            "leads": lead(ok_lead["CHR"], ok_lead["POS"], ok_lead["A1"], ok_lead["A2"],
                          "GRCh37").assign(gene=ok_lead["GENE_ID"].map(strip_version).to_numpy()),
            "source": str(ONEK1K_FULL),
            "version": "OneK1K (Yazar 2022) cis-eQTL table, cell type 'Classic Monocyte'",
            "threshold": "FDR < 0.05; lead = min P per gene per conditional ROUND"},
        "singlebrain_microglia": {
            "genes": set(sb["feature"].map(strip_version)),
            "leads": lead(sb["chr"], sb["pos"], sb["ref"], sb["alt"], "GRCh38").assign(
                gene=sb["feature"].map(strip_version).to_numpy()),
            "source": str(SINGLEBRAIN_MG),
            "version": "SingleBrain sn-eQTL meta-analysis (Zenodo 14908182), MG top_assoc",
            "threshold": "qval < 0.05; lead = the file's top variant"},
    }
    for t, d in gt.items():
        cats[f"gtex_v10_{t.lower()}"] = {
            "genes": set(d["gene_id"].map(strip_version)),
            "leads": lead(d["chr"], d["variant_pos"], d["ref"], d["alt"], "GRCh38").assign(
                gene=d["gene_id"].map(strip_version).to_numpy()),
            "source": f"{GTEX_TAR}::{t}.v10.eGenes.txt.gz", "version": "GTEx v10",
            "threshold": "qval < 0.05; lead = the eGenes file's top variant"}
    return cats


def definitions(cats: dict) -> dict[str, dict]:
    """The two pre-registered both-sides definitions."""
    cortex = cats["gtex_v10_brain_cortex"]["genes"] | cats["gtex_v10_brain_frontal_cortex_ba9"]["genes"]
    return {
        "cell_type_matched": {
            "genes": cats["onek1k_classical_monocyte"]["genes"] & cats["singlebrain_microglia"]["genes"],
            "rule": "OneK1K classical-monocyte eGene (FDR < 0.05) AND SingleBrain microglia eGene "
                    "(q < 0.05)"},
        "tissue": {
            "genes": cats["eqtlgen_blood"]["genes"] & cortex,
            "rule": "eQTLGen blood eGene (FDR < 0.05) AND GTEx v10 Brain_Cortex or "
                    "Brain_Frontal_Cortex_BA9 eGene (q < 0.05)"},
    }


# ---------------------------------------------------------------- part 2a: exclusion

_W: dict = {}


def _init_worker(ctx_small):
    _W.update(ctx_small)


def _random_draw(task):
    gset, removed_idx = task
    mask = _W["masks"][gset].copy()
    mask[removed_idx] = False
    r = search(_W["mono"], _W["brain"], _W["brain_cols"], mask, _W["Zt"])
    return {k: v for k, v in r.items() if not k.startswith("_") and k != "gap_unrounded"}


def expression_bins(ctx: dict, mask: np.ndarray, q: int = 5) -> np.ndarray:
    """Quintile of mean monocyte log2 TPM crossed with quintile of mean microglial pseudobulk."""
    cols = np.asarray(ctx["brain_cols"])
    m = ctx["mono"].mean(0)
    g = ctx["brain"][:, P.MICROGLIA, :][:, cols].mean(0)
    idx = np.flatnonzero(mask)
    bm = pd.qcut(pd.Series(m[idx]).rank(method="first"), q, labels=False).to_numpy()
    bg = pd.qcut(pd.Series(g[idx]).rank(method="first"), q, labels=False).to_numpy()
    out = np.full(len(mask), -1)
    out[idx] = bm * q + bg
    return out


def random_tasks(mask, removed, bins, n, seed, matched: bool):
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(mask)
    k = int(removed.sum())
    tasks = []
    for _ in range(n):
        if not matched:
            tasks.append(rng.choice(pool, k, replace=False))
        else:
            pick = []
            for b in np.unique(bins[pool]):
                inbin = pool[bins[pool] == b]
                need = int((removed & (bins == b)).sum())
                pick.extend(rng.choice(inbin, need, replace=False))
            tasks.append(np.asarray(pick, dtype=int))
    return tasks


def comparator_summary(obs: dict, draws: list[dict]) -> dict:
    gap = np.array([d["microglia_gap"] for d in draws])
    lead = np.array([d["microglia_minus_best_other"] for d in draws])
    rank1 = np.array([d["microglia_rank"] == 1 for d in draws])
    p = np.array([d["population_search_p"] for d in draws])
    return {"n_draws": len(draws),
            "microglia_gap_mean": float(gap.mean()), "microglia_gap_sd": float(gap.std()),
            "microglia_gap_2.5_97.5": [float(x) for x in np.percentile(gap, [2.5, 97.5])],
            "fraction_of_draws_with_gap_le_observed": float((gap <= obs["microglia_gap"]).mean()),
            "observed_gap_z_in_draws": float((obs["microglia_gap"] - gap.mean()) / gap.std()),
            "microglia_minus_best_other_mean": float(lead.mean()),
            "fraction_of_draws_microglia_rank_1": float(rank1.mean()),
            "population_search_p_median": float(np.median(p)),
            "fraction_of_draws_p_le_0.01": float((p <= 0.01).mean())}


def part_exclusion(ctx: dict, cats: dict, workers: int) -> dict:
    masks = gene_set_masks(ctx)
    base = {g: search(ctx["mono"], ctx["brain"], ctx["brain_cols"], m, ctx["Zt"])
            for g, m in masks.items()}
    saved = json.loads(P.OUT.read_text())["arm_a_donor_identity"]["specificity_gap_per_cell_type"]
    for g in GENE_SETS:
        if json.loads(json.dumps(base[g]["_summary"])) != saved[g]:
            raise RuntimeError(f"default {g} does not reproduce the saved producer summary")
    gid = np.asarray(ctx["gene_ids"])
    defs = definitions(cats)
    out = {"default_reproduces_saved_producer_summary": True,
           "default": {g: _clean(base[g]) for g in GENE_SETS},
           "catalogues": {k: {"source": v["source"], "version": v["version"],
                              "threshold": v["threshold"], "n_egenes": len(v["genes"]),
                              "n_of_1714_shared_genes": int(np.isin(gid, list(v["genes"])).sum())}
                          for k, v in cats.items()},
           "n_random_draws": N_RAND, "random_seed": RAND_SEED, "definitions": {}}
    small = {"mono": ctx["mono"], "brain": ctx["brain"], "brain_cols": ctx["brain_cols"],
             "Zt": ctx["Zt"], "masks": masks}
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(small,)) as ex:
        for dname, d in defs.items():
            is_eq = np.isin(gid, list(d["genes"]))
            entry = {"rule": d["rule"], "n_catalogue_genes": len(d["genes"]),
                     "n_of_1714_shared_genes": int(is_eq.sum())}
            for g, m in masks.items():
                removed = m & is_eq
                obs = search(ctx["mono"], ctx["brain"], ctx["brain_cols"], m & ~is_eq, ctx["Zt"])
                # the same exclusion through the producer's own symbol route must agree
                syms = {s for s, e in zip(ctx["symbols"], is_eq) if e}
                b2 = P.build(ctx["arm"], ctx["tpm"], ctx["pb"], ctx["pos"], ctx["panel"],
                             ctx["id2sym"], exclude_symbols=syms)
                m2 = b2[5] if g == "microglia_expressed_genes" else np.ones(len(b2[4]), bool)
                via_build = search(b2[2][:, b2[3]], b2[6], b2[4], m2, ctx["Zt"])
                if via_build["gap_unrounded"] != obs["gap_unrounded"]:
                    raise RuntimeError("column-mask exclusion differs from build(exclude_symbols)")
                bins = expression_bins(ctx, m)
                comps = {}
                for label, matched, seed in (("size_matched_random", False, RAND_SEED),
                                             ("size_and_expression_matched_random", True,
                                              RAND_SEED + 1)):
                    tasks = [(g, t) for t in random_tasks(m, removed, bins, N_RAND, seed, matched)]
                    draws = list(ex.map(_random_draw, tasks, chunksize=20))
                    comps[label] = comparator_summary(obs, draws)
                entry[g] = {"n_genes_before": int(m.sum()), "n_removed": int(removed.sum()),
                            "removed_symbols": sorted(syms & {s for s, k in
                                                             zip(ctx["symbols"], m) if k}),
                            "build_exclude_symbols_route_agrees": True,
                            "after_removal": _clean(obs),
                            "shrinkage_of_microglia_gap": 1 - obs["microglia_gap"]
                            / base[g]["microglia_gap"],
                            "comparators": comps}
                print(f"{dname:18s} {g:26s} -{int(removed.sum()):4d} -> gap "
                      f"{obs['microglia_gap']:+.4f} rank {obs['microglia_rank']} p "
                      f"{obs['population_search_p']:.4f}; random mean "
                      f"{comps['size_matched_random']['microglia_gap_mean']:+.4f}", flush=True)
            out["definitions"][dname] = entry
    return out


def _clean(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


# ---------------------------------------------------------------- part 2b: cis genotype

def wgs_donors(ids: list[str]) -> pd.DataFrame:
    from src.data.cohorts.rosmap_genotype_crosswalk import crosswalk, read_psam_samples
    s = read_psam_samples(WGS_DIR / "genomewide.psam")
    cw = crosswalk(s, "wholeGenomeSeq")
    cw = cw[cw["resolved"] & cw["individualID"].isin(ids)]
    if cw["individualID"].duplicated().any():
        raise RuntimeError("a donor has two WGS samples in the fileset")
    return cw


_COMP = str.maketrans("ACGT", "TGCA")


def alleles_match(a1: str, a2: str, ref: str, alt: str) -> bool:
    """Same unordered allele pair, directly or on the other strand."""
    pair = {ref, alt}
    return {a1, a2} == pair or {a1.translate(_COMP), a2.translate(_COMP)} == pair


def match_leads(leads: pd.DataFrame) -> pd.DataFrame:
    """Lead variants to WGS fileset ids by build-specific position and the unordered allele pair,
    allowing a strand flip (the dosage only enters a projection, so its orientation is irrelevant).
    """
    v = pd.read_parquet(WGS_VARIANTS, columns=["variant_id", "chr38", "pos38", "ref", "alt",
                                               "source_chr", "source_pos", "source_ref",
                                               "source_alt"])
    rows = []
    for build, (cc, pc, rc, ac) in (("GRCh38", ("chr38", "pos38", "ref", "alt")),
                                    ("GRCh37", ("source_chr", "source_pos", "source_ref",
                                                "source_alt"))):
        L = leads[leads["build"] == build].copy()
        if L.empty:
            continue
        V = v[[cc, pc, rc, ac, "variant_id"]].copy()
        V.columns = ["chr", "pos", "r", "a", "variant_id"]
        V["chr"] = V["chr"].astype(str).str.replace("chr", "", regex=False)
        V = V[V["pos"].isin(set(L["pos"]))]
        m = L.merge(V, on=["chr", "pos"], how="inner")
        same = [alleles_match(a1, a2, r, a) for a1, a2, r, a in
                zip(m["a1"], m["a2"], m["r"], m["a"])]
        rows.append(m[np.asarray(same, bool)])
    return pd.concat(rows, ignore_index=True)


def extract_dosages(samples: list[str], variant_ids: list[str]) -> pd.DataFrame:
    """ALT dosages, samples by variants, from the harmonised GRCh38 WGS fileset via plink2."""
    GENO_DIR.mkdir(parents=True, exist_ok=True)
    keep, ext, prefix = GENO_DIR / "keep.txt", GENO_DIR / "extract.txt", GENO_DIR / "lead_dosages"
    keep.write_text("#IID\n" + "\n".join(samples) + "\n")
    ext.write_text("\n".join(sorted(set(variant_ids))) + "\n")
    subprocess.run([PLINK2, "--pfile", str(WGS_DIR / "genomewide"), "--keep", str(keep),
                    "--extract", str(ext), "--export", "A", "--threads", "8",
                    "--out", str(prefix)], check=True, capture_output=True)
    d = pd.read_csv(f"{prefix}.raw", sep="\t")
    d = d.set_index("IID").drop(columns=["FID", "PAT", "MAT", "SEX", "PHENOTYPE"],
                                errors="ignore")
    d.columns = [c.rsplit("_", 1)[0] for c in d.columns]
    return d


def king(samples: list[str]) -> dict:
    """KING-robust kinship among the paired donors, on LD-pruned common variants."""
    keep, prefix = GENO_DIR / "keep.txt", GENO_DIR / "king"
    subprocess.run([PLINK2, "--pfile", str(WGS_DIR / "genomewide"), "--keep", str(keep),
                    "--maf", "0.05", "--indep-pairwise", "500kb", "0.2", "--threads", "8",
                    "--out", str(prefix)], check=True, capture_output=True)
    subprocess.run([PLINK2, "--pfile", str(WGS_DIR / "genomewide"), "--keep", str(keep),
                    "--extract", f"{prefix}.prune.in", "--make-king-table", "--threads", "8",
                    "--out", str(prefix)], check=True, capture_output=True)
    k = pd.read_csv(f"{prefix}.kin0", sep="\t")
    col = "KINSHIP"
    n_var = sum(1 for _ in open(f"{prefix}.prune.in"))
    return {"n_donors": len(samples), "n_pairs": int(len(k)), "n_ld_pruned_variants": n_var,
            "kinship_max": float(k[col].max()), "kinship_mean": float(k[col].mean()),
            "kinship_99th_percentile": float(np.percentile(k[col], 99)),
            "n_pairs_above_0.0442_third_degree": int((k[col] > 0.0442).sum()),
            "n_pairs_above_0.0884_second_degree": int((k[col] > 0.0884).sum())}


def standardize(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(0)) / X.std(0)


def residualize_with_dosages(M: np.ndarray, Z: np.ndarray, dos: list[np.ndarray | None],
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Per gene, project out [1, standardized Z, standardized that gene's dosages] by least squares.

    `M` is donors by genes, or donors by populations by genes. Genes without dosages keep the
    producer's `residualize` on Z exactly. Returns the residual and the part the dosages removed
    beyond Z (the genotype-fitted component, zero where a gene has no dosage).
    """
    flat = M.reshape(len(M), -1) if M.ndim == 2 else M.transpose(0, 2, 1).reshape(len(M), -1)
    base = P.residualize(flat, Z)
    if M.ndim == 3:
        base = base.reshape(len(M), M.shape[2], M.shape[1]).transpose(0, 2, 1)
    res = base.copy()
    Zs = np.column_stack([np.ones(len(M)), standardize(Z)])
    for g, D in enumerate(dos):
        if D is None:
            continue
        A = np.column_stack([Zs, standardize(D)])
        Y = M[..., g] if M.ndim == 2 else M[:, :, g]
        Y2 = Y.reshape(len(M), -1)
        r = Y2 - A @ np.linalg.lstsq(A, Y2, rcond=None)[0]
        if M.ndim == 2:
            res[:, g] = r[:, 0]
        else:
            res[:, :, g] = r
    return res, base - res


def part_cis(ctx: dict, cats: dict, workers: int) -> dict:
    ids = ctx["ids"]
    cw = wgs_donors(ids)
    sub = np.array([i in set(cw["individualID"]) for i in ids])
    ids_g = [i for i in ids if i in set(cw["individualID"])]
    s_of = dict(zip(cw["individualID"], cw["sample_id"]))
    samples = [s_of[i] for i in ids_g]
    gid = np.asarray(ctx["gene_ids"])

    sources = ["onek1k_classical_monocyte", "singlebrain_microglia", "eqtlgen_blood",
               "gtex_v10_brain_cortex", "gtex_v10_brain_frontal_cortex_ba9"]
    leads = pd.concat([cats[s]["leads"].assign(catalogue=s) for s in sources], ignore_index=True)
    leads = leads[leads["gene"].isin(set(gid))]
    matched = match_leads(leads)
    dos = extract_dosages(samples, matched["variant_id"].tolist()).reindex(samples)
    n_missing = int(dos.isna().sum().sum())
    dos = dos.fillna(dos.mean())                      # missing calls set to the variant's mean
    per_gene = matched.groupby("gene")["variant_id"].apply(lambda s: sorted(set(s))).to_dict()
    D = []
    k_per_gene = []
    for g in gid:
        vs = [v for v in per_gene.get(g, []) if v in dos.columns and dos[v].std() > 0]
        D.append(dos[vs].to_numpy(float) if vs else None)
        k_per_gene.append(len(vs))
    k_per_gene = np.array(k_per_gene)

    Zg = ctx["Zt"][sub]
    mono_g, brain_g = ctx["mono"][sub], ctx["brain"][sub]
    cols = np.asarray(ctx["brain_cols"])
    bsel = brain_g[:, :, cols]                         # donors x populations x shared genes
    mono_res, mono_fit = residualize_with_dosages(mono_g, Zg, D)
    br_res, br_fit = residualize_with_dosages(bsel, Zg, D)
    # Positions in the full panel take the adjusted values; population_search reads only `cols`.
    brain_adj, brain_fitf = brain_g.copy(), np.zeros_like(brain_g)
    brain_adj[:, :, cols], brain_fitf[:, :, cols] = br_res, br_fit

    # the no-dosage route through the pre-residualized inputs must reproduce the plain baseline
    nod_m, _ = residualize_with_dosages(mono_g, Zg, [None] * len(gid))
    nod_b, _ = residualize_with_dosages(bsel, Zg, [None] * len(gid))
    brain_nod = brain_g.copy(); brain_nod[:, :, cols] = nod_b

    has = k_per_gene > 0
    r2 = {}
    base_m = mono_res + mono_fit
    base_b = br_res[:, P.MICROGLIA, :] + br_fit[:, P.MICROGLIA, :]
    for side, B, F in (("monocyte", base_m, mono_fit),
                       ("microglia", base_b, br_fit[:, P.MICROGLIA, :])):
        ss = (B[:, has] ** 2).sum(0)
        r2[side] = {"mean_r2_removed": float(((F[:, has] ** 2).sum(0) / ss).mean()),
                    "median_r2_removed": float(np.median((F[:, has] ** 2).sum(0) / ss))}
    r2["null_expectation_mean_k_over_n_minus_5"] = float((k_per_gene[has] / (len(ids_g) - 5)).mean())

    out = {"population": f"{len(ids_g)} of the {len(ids)} batch-B donors with a sample in the "
                         "harmonised ROSMAP WGS fileset (GRCh38, 1,144 donors)",
           "n_donors": len(ids_g), "donors_without_wgs": [i for i in ids if i not in set(ids_g)],
           "lead_catalogues": {s: cats[s]["version"] + "; " + cats[s]["threshold"] for s in sources},
           "n_lead_rows_for_shared_genes": int(len(leads)),
           "n_lead_rows_matched_to_wgs": int(len(matched)),
           "n_distinct_variants_used": int(dos.shape[1]),
           "n_missing_dosage_calls_mean_filled": n_missing,
           "n_shared_genes_with_any_dosage": int(has.sum()),
           "dosages_per_gene": {"mean_among_genes_with_any": float(k_per_gene[has].mean()),
                                "max": int(k_per_gene.max())},
           "variance_removed_beyond_covariates": r2,
           "kinship": king(samples), "gene_sets": {}}
    masks = gene_set_masks(ctx)
    for g, m in masks.items():
        unadj = search(mono_g, brain_g, ctx["brain_cols"], m, Zg)
        nod = search(nod_m, brain_nod, ctx["brain_cols"], m, Zg)
        diff = max(abs(nod["gap_unrounded"][k] - unadj["gap_unrounded"][k]) for k in unadj["gap_unrounded"])
        if diff > 1e-8:          # floating reassociation of a second projection; a wrong route differs at >= 1e-4
            raise RuntimeError(f"pre-residualized route differs from the plain baseline by {diff}")
        adj = search(mono_res, brain_adj, ctx["brain_cols"], m, Zg)
        mh = m & has
        unadj_h = search(mono_g, brain_g, ctx["brain_cols"], mh, Zg)
        adj_h = search(mono_res, brain_adj, ctx["brain_cols"], mh, Zg)
        fit_h = search(mono_fit, brain_fitf, ctx["brain_cols"], mh, Zg)
        out["gene_sets"][g] = {
            "n_genes": int(m.sum()), "n_genes_with_dosage": int(mh.sum()),
            "unadjusted_same_donors": _clean(unadj),
            "pre_residualized_route_max_abs_difference": float(diff),
            "cis_adjusted": _clean(adj),
            "shrinkage_of_microglia_gap": 1 - adj["microglia_gap"] / unadj["microglia_gap"],
            "genes_with_dosage_only": {"unadjusted": _clean(unadj_h), "cis_adjusted": _clean(adj_h),
                                       "genotype_fitted_component_only": _clean(fit_h)}}
        print(f"cis {g:26s} n {len(ids_g)} unadj {unadj['microglia_gap']:+.4f} -> adj "
              f"{adj['microglia_gap']:+.4f} rank {adj['microglia_rank']} p "
              f"{adj['population_search_p']:.4f}; genotype-only {fit_h['microglia_gap']:+.4f}",
              flush=True)

    # POST HOC NULL (added after the first reading, not pre-registered): projecting k regressors out
    # of each gene on both sides removes some of the shared same-person variance whatever the
    # regressors are. Reassign each gene the dosage block of another gene on a DIFFERENT chromosome
    # (same k distribution, real genotypes, no cis relation) and recompute the adjusted gap.
    genes = R.read_gtf_genes()
    chrom_of = dict(zip(genes["gene_id"].map(strip_version), genes["chrom"]))
    chrom = np.array([chrom_of.get(g, "NA") for g in gid])
    hidx = np.flatnonzero(has)
    tasks = [(np.asarray(hidx), reassign(hidx, chrom, seed)) for seed in
             range(RAND_SEED, RAND_SEED + N_CIS_NULL)]
    small = {"mono": mono_g, "bsel": bsel, "brain_g": brain_g, "cols": cols, "D": D, "Zg": Zg,
             "brain_cols": ctx["brain_cols"], "masks": masks}
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(small,)) as ex:
        draws = list(ex.map(_cis_null_draw, tasks, chunksize=10))
    out["post_hoc_reassigned_dosage_null"] = {
        "why": "separates removing a gene's own cis genotype from projecting out k genotype "
               "regressors per gene; added after the first reading, not pre-registered",
        "n_draws": N_CIS_NULL, "seeds": [RAND_SEED, RAND_SEED + N_CIS_NULL - 1],
        "rule": "each gene with dosages receives the dosage block of another such gene on a "
                "different GENCODE v44 chromosome (a permutation repaired by swaps)",
        "n_genes_reassigned": int(len(hidx)),
        "n_genes_without_chromosome": int((chrom[hidx] == "NA").sum())}
    for g in masks:
        gaps = np.array([d[g]["microglia_gap"] for d in draws])
        obs = out["gene_sets"][g]["cis_adjusted"]["microglia_gap"]
        un = out["gene_sets"][g]["unadjusted_same_donors"]["microglia_gap"]
        out["post_hoc_reassigned_dosage_null"][g] = {
            "adjusted_gap_mean": float(gaps.mean()), "adjusted_gap_sd": float(gaps.std()),
            "adjusted_gap_2.5_97.5": [float(x) for x in np.percentile(gaps, [2.5, 97.5])],
            "shrinkage_mean": float(1 - gaps.mean() / un),
            "fraction_of_draws_with_gap_le_cis_adjusted": float((gaps <= obs).mean()),
            "fraction_of_draws_microglia_rank_1": float(np.mean([d[g]["microglia_rank"] == 1
                                                                 for d in draws])),
            "cis_specific_shrinkage": float((gaps.mean() - obs) / un)}
        print(f"null {g:26s} reassigned-dosage adjusted gap {gaps.mean():+.4f} +/- "
              f"{gaps.std():.4f}; cis-adjusted {obs:+.4f}", flush=True)
    return out


def reassign(hidx: np.ndarray, chrom: np.ndarray, seed: int) -> np.ndarray:
    """A permutation of `hidx` in which no gene receives a gene on its own chromosome."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(hidx)
    for _ in range(100):
        bad = np.flatnonzero(chrom[perm] == chrom[hidx])
        if not len(bad):
            return perm
        for i in bad:
            j = rng.integers(len(hidx))
            if chrom[perm[j]] != chrom[hidx[i]] and chrom[perm[i]] != chrom[hidx[j]]:
                perm[i], perm[j] = perm[j], perm[i]
    raise RuntimeError("could not repair the reassignment")


def _cis_null_draw(task):
    hidx, donor_of = task
    D = list(_W["D"])
    for i, j in zip(hidx, donor_of):
        D[i] = _W["D"][j]
    m_res, _ = residualize_with_dosages(_W["mono"], _W["Zg"], D)
    b_res, _ = residualize_with_dosages(_W["bsel"], _W["Zg"], D)
    b_adj = _W["brain_g"].copy()
    b_adj[:, :, _W["cols"]] = b_res
    out = {}
    for g, m in _W["masks"].items():
        r = search(m_res, b_adj, _W["brain_cols"], m, _W["Zg"])
        out[g] = {"microglia_gap": r["microglia_gap"], "microglia_rank": r["microglia_rank"]}
    return out


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description="Genotype-identity control of the monocyte-microglia "
                                             "same-person advantage.")
    ap.add_argument("--part", choices=["bootstrap", "exclusion", "cis", "all"], default="all")
    ap.add_argument("--workers", type=int, default=12, help="processes for random removals")
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parts = ["bootstrap", "exclusion", "cis"] if a.part == "all" else [a.part]
    ctx = cats = None
    for part in parts:
        if part == "bootstrap":
            res = part_bootstrap()
        else:
            ctx = ctx or context()
            cats = cats or catalogues()
            res = part_exclusion(ctx, cats, a.workers) if part == "exclusion" else \
                part_cis(ctx, cats, a.workers)
        res["provenance"] = {
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "producer": str(Path(P.__file__).resolve().relative_to(ROOT)),
            "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       capture_output=True, text=True).stdout.strip(),
            "written_utc": datetime.now(timezone.utc).isoformat()}
        (OUT_DIR / f"{part}.json").write_text(json.dumps(res, indent=1, default=_json) + "\n")
        print(f"wrote {(OUT_DIR / f'{part}.json').relative_to(ROOT)}", flush=True)


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
