"""Gene-set enrichment of each population's mixed-method consensus genes, against an
expression-matched background.

Consensus genes: rows with rra_q_storey < 0.10 in the given gene-consensus table. For each
population with at least MIN_GENES consensus genes, the universe is that population's evaluable
genes (n_methods_used >= 1). Expression is the mean pseudobulk value over donors carrying the
population. The null draws DRAWS random gene sets of the same size from the universe, matched to
the consensus genes' counts within expression deciles (detection power tracks expression, EXP-243).
Per gene set, the empirical one-sided p is (1 + draws with overlap >= observed) / (1 + DRAWS),
with Benjamini-Hochberg within population and library. Signed subsets use the sign of the GCM
partial-association statistic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.data.constants import CELL_TYPE_ORDER

ROOT = Path(__file__).resolve().parents[2]
LIBS = {
    "hallmark": Path("/host/milan/tank/Joon/__datasets/reference/MSigDB_2026.1.Hs/h.all.v2026.1.Hs.symbols.gmt"),
    "reactome": Path("/host/milan/tank/Joon/__datasets/reference/MSigDB_2026.1.Hs/c2.cp.reactome.v2026.1.Hs.symbols.gmt"),
    "go_bp": Path("/host/milan/tank/Joon/__datasets/reference/MSigDB_2026.1.Hs/c5.go.bp.v2026.1.Hs.symbols.gmt"),
}
DEFAULT_TABLE = ROOT / "docs/manuscript/supplementary_tables/supplementary_table_S3_complete_gene_consensus.csv"
MIN_GENES, DRAWS, SEED, MIN_SET, MAX_SET, CHUNK = 20, 100000, 20261008, 10, 500, 5000


def read_gmt(path: Path) -> dict[str, set[str]]:
    out = {}
    for line in path.read_text().splitlines():
        parts = line.split("\t")
        out[parts[0]] = set(parts[2:])
    return out


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def matched_draws(rng, deciles: np.ndarray, target_counts: dict[int, int], draws: int) -> np.ndarray:
    n = len(deciles)
    mat = np.zeros((draws, n), dtype=np.float32)
    rows = np.arange(draws)[:, None]
    for d, k in target_counts.items():
        pool = np.where(deciles == d)[0]
        picks = np.argsort(rng.random((draws, len(pool))), axis=1)[:, :k]
        mat[rows, pool[picks]] = 1.0
    return mat


def enrich(genes_u, deciles, hits, libs, rng):
    hit_idx = np.isin(genes_u, list(hits))
    counts = {int(d): int(c) for d, c in zip(*np.unique(deciles[hit_idx], return_counts=True))}
    pos = {g: i for i, g in enumerate(genes_u)}
    rows = []
    for lib, sets in libs.items():
        names, cols, idx = [], [], []
        for name, members in sets.items():
            m = [pos[g] for g in members if g in pos]
            if MIN_SET <= len(m) <= MAX_SET:
                names.append(name)
                idx.extend(m)
                cols.extend([len(names) - 1] * len(m))
        if not names:
            continue
        M = sparse.csr_matrix((np.ones(len(idx), dtype=np.float32), (idx, cols)), shape=(len(genes_u), len(names)))
        obs = np.asarray(M.T @ hit_idx.astype(np.float32)).ravel()
        cand = np.where(obs >= 3)[0]
        exceed = np.zeros(len(cand))
        total = np.zeros(len(cand))
        Mc = M[:, cand].toarray()
        for start in range(0, DRAWS, CHUNK):
            draws = matched_draws(rng, deciles, counts, min(CHUNK, DRAWS - start))
            null = draws @ Mc
            exceed += (null >= obs[cand][None, :]).sum(0)
            total += null.sum(0)
        # sets with fewer than three overlapping genes stay in the correction with p = 1
        p = np.ones(len(names))
        p[cand] = (1 + exceed) / (1 + DRAWS)
        q = bh(p)
        size = np.asarray(M.sum(0)).ravel()
        for k, j in enumerate(cand):
            rows.append({"library": lib, "term": names[j], "overlap": int(obs[j]), "set_size_in_universe": int(size[j]),
                         "null_mean_overlap": float(total[k] / DRAWS), "p_empirical": float(p[j]), "q_bh": float(q[j])})
    return rows, counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/canonical/meta_review_20261008/consensus_enrichment_original.json")
    args = ap.parse_args()
    tab = pd.read_csv(args.table)
    meta = pd.read_parquet(ROOT / "cache/metadata_cohort_filtered.parquet")
    ids = meta["ROSMAP_IndividualID"].astype(str).tolist()
    pb = load_pseudobulk_matrix(ROOT / "data/precomputed", ids)
    genes = np.load(ROOT / "data/precomputed/gene_names.npy", allow_pickle=True).astype(str)
    libs = {k: read_gmt(v) for k, v in LIBS.items()}
    rng = np.random.default_rng(SEED)
    result = {}
    for pop, sub in tab.groupby("cell_type"):
        hits_all = sub[sub.rra_q_storey < 0.10]
        if len(hits_all) < MIN_GENES:
            continue
        uni = sub[sub.n_methods_used >= 1]
        genes_u = uni.gene.astype(str).to_numpy()
        c = CELL_TYPE_ORDER.index(pop)
        gi = pd.Index(genes).get_indexer(genes_u)
        x = pb[:, c, :][:, gi]
        present = np.isfinite(x).all(1) & (np.abs(x).sum(1) > 0)
        mean_expr = x[present].mean(0)
        deciles = pd.qcut(pd.Series(mean_expr).rank(method="first"), 10, labels=False).to_numpy()
        entry = {"n_consensus": int(len(hits_all)), "n_universe": int(len(genes_u)), "n_donors_carrying": int(present.sum())}
        for label, hits in (("all", hits_all),
                            ("positive_partial_association", hits_all[hits_all.gcm_independence__T_stat > 0]),
                            ("negative_partial_association", hits_all[hits_all.gcm_independence__T_stat < 0])):
            entry[f"n_{label}"] = int(len(hits))
            if len(hits) < 10:
                continue
            rows, counts = enrich(genes_u, deciles, set(hits.gene.astype(str)), libs, rng)
            rows.sort(key=lambda r: (r["q_bh"], r["p_empirical"]))
            entry[label] = {"decile_counts": counts, "terms_q_lt_0p10": [r for r in rows if r["q_bh"] < 0.10],
                            "top10": rows[:10]}
        result[pop] = entry
        print(pop, entry["n_consensus"], {k: len(v["terms_q_lt_0p10"]) for k, v in entry.items() if isinstance(v, dict)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"populations": result, "provenance": {
        "created_utc": datetime.now(timezone.utc).isoformat(), "script": str(Path(__file__).relative_to(ROOT)),
        "table": str(args.table), "table_sha256": hashlib.sha256(args.table.read_bytes()).hexdigest(),
        "libraries": {k: str(v) for k, v in LIBS.items()}, "draws": DRAWS, "seed": SEED, "untested_sets_rule": "overlap below 3 kept in BH with p = 1",
        "set_size_range": [MIN_SET, MAX_SET], "min_consensus_genes": MIN_GENES}}, indent=1))


if __name__ == "__main__":
    main()
