"""Build a nucleus-count-matched copy of the per-donor tensors, for the sparse-row control.

THE QUESTION. Expression zeroing ranks the SST-enriched group (mapped label Splatter, median 2
assigned nuclei per donor) first or in the leading three in all five trained models. Is that a
property of a sparsely sampled population row rather than of the cells? The test makes an
abundant population EXACTLY as sparse as the SST-enriched group in every donor, retrains the
encoder on the frozen folds, and zeroes again.

WHAT IS MATCHED, PER DONOR d. Let k_d be the SST-enriched group's assigned nucleus count in d
(`cell_counts`). For the thinned population P:

  * n_d = min(k_d, N_P,d) of d's P nuclei are drawn without replacement at a fixed seed;
  * the pooled row becomes the mean of those n_d nuclei (the producer's own `X[pos].mean(0)`);
  * `cell_counts[P] = n_d`, and `cell_type_mask[P] = n_d > 0`, so n_d = 0 makes P absent exactly
    as the loader marks an absent population;
  * individual-nucleus rows follow the loader's rule: none when n_d < 50 (`min_cells_threshold`),
    and all n_d drawn rows, in positional order, when n_d >= 50 (n_d never exceeds the 1,000 cap
    here; the builder refuses if it would);
  * every regional row of P is set to the thinned pooled row. This is the planted design's
    convention (`plant_signal_build_tree.py`), not a per-region rebuild;
  * CCC edges are recomputed by LIANA+ on the donor's cells with P replaced by its drawn nuclei,
    with the producer's own call (`scripts/data/run_liana.py:run_liana_single_subject`, CellChatDB,
    min_cells 10, 100 permutations, seed 42) and the producer's own edge builder
    (`build_subject_ccc_features`). LIANA admits a population only at 10 or more nuclei, and its
    magnitude ranks are relative across the whole donor table, so a thinned population that kept
    its full-population edges would carry information a sparse population cannot have. This step
    is guarded: on untouched donors the LIANA rerun must return the stored interaction set and
    edge multiset, with magnitude ranks within RANK_TOL (a rerun reorders tied rows and moves
    near-tied ranks; see RANK_TOL).

WHERE THE NUCLEI COME FROM. The draw is from `data/snRNAseq/adata_ROSMAP_preprocessed.h5ad`, the
AnnData `data/precomputed` was built from (`outputs/pipeline/logs/stage2_precompute.log`), not from
the stored `cell_data`. The stored block holds no rows for a donor whose P count is below 50 and
holds a random 1,000 for a capped donor, so drawing from it would either mark P absent where it has
nuclei or draw from a subsample. Before any tree is written the builder verifies, on the source,
that the h5ad counts equal every donor's `cell_counts` for all 31 populations, that the mean of a
donor's h5ad P nuclei reproduces the stored pooled row, and that the stored `cell_data` block equals
the h5ad rows (uncapped donors) and its mean reproduces the stored pooled row.

WHAT STAYS FIXED. The TabPFN base and its cached predictions (`data/canonical`) are not rebuilt,
as in the planted design: only the encoder input tree changes. Every other population's rows,
counts, masks and nuclei are copied unchanged; donors where n_d equals P's own count are copied
byte-for-byte.

WRITES A PARALLEL TREE under --out-root and never touches `data/precomputed`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
SRC = ROOT / "data/precomputed"
H5AD = ROOT / "data/snRNAseq/adata_ROSMAP_preprocessed.h5ad"
LIANA_STORED = ROOT / "data/liana_cache/rosmap_blocked_hvg"
SST_LABEL = "Splatter"            # the SST-enriched group's mapped label
MIN_CELLS_THRESHOLD = 50          # configs/default.yaml data.cell_sampling.min_cells_threshold
MAX_CELLS_PER_TYPE = 1000         # configs/default.yaml data.cell_sampling.max_cells_per_type
# The producer's LIANA call (scripts/run_full_pipeline.sh stage 1.5, run_liana.py defaults).
LIANA = {"resource": "CellChatDB", "min_cells": 10, "n_perms": 100, "seed": 42}


def donor_rng(seed: int, sid: str, c: int) -> np.random.Generator:
    """One generator per (donor, population), so a draw does not depend on donor order."""
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(sid.encode()), c]))


def draw(positions: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """min(k, available) of `positions` without replacement, returned in positional order."""
    n = min(int(k), len(positions))
    if n == len(positions):
        return np.sort(positions)
    return np.sort(rng.choice(positions, n, replace=False))


def thin_payload(d: dict, c: int, rows: np.ndarray, edges: dict | None = None,
                 min_cells_threshold: int = MIN_CELLS_THRESHOLD,
                 max_cells: int = MAX_CELLS_PER_TYPE,
                 pooled: np.ndarray | None = None) -> dict:
    """Return a copy of one donor's payload with population `c` replaced by `rows` nuclei.

    `rows` is [n, n_genes] float32, the drawn nuclei in positional order. `edges`, when given,
    is a dict with edge_index / edge_type / edge_attr from `build_subject_ccc_features`.
    `pooled`, when given, is the pooled row computed by the producer's own operation
    (`X[pos].mean(axis=0)` on the sparse source); otherwise the mean of `rows`.
    """
    n = int(rows.shape[0])
    if n > max_cells:
        raise ValueError(f"{n} drawn nuclei exceed the {max_cells}-nucleus cap; the loader would "
                         f"subsample, which this builder does not reproduce")
    out = dict(d)
    pb = d["pseudobulk"].clone()
    if n == 0:
        pb[c] = torch.zeros_like(pb[c])
    elif pooled is not None:
        pb[c] = torch.from_numpy(np.asarray(pooled, dtype=np.float32).ravel())
    else:
        pb[c] = torch.from_numpy(rows.astype(np.float64).mean(0)).to(pb.dtype)
    out["pseudobulk"] = pb
    cnt = d["cell_counts"].clone()
    cnt[c] = n
    out["cell_counts"] = cnt
    msk = d["cell_type_mask"].clone()
    msk[c] = n > 0
    out["cell_type_mask"] = msk

    off = d["cell_offsets"]
    cd = d["cell_data"]
    keep = rows.astype(np.float32) if n >= min_cells_threshold else rows[:0].astype(np.float32)
    new_cd = torch.cat([cd[: int(off[c])], torch.from_numpy(np.ascontiguousarray(keep)),
                        cd[int(off[c + 1]):]], 0).contiguous()
    sizes = (off[1:] - off[:-1]).clone()
    sizes[c] = keep.shape[0]
    new_off = torch.zeros_like(off)
    new_off[1:] = torch.cumsum(sizes, 0)
    out["cell_data"] = new_cd
    out["cell_offsets"] = new_off

    for key in list(d):
        if key.startswith("region_") and key.endswith("_pseudobulk"):
            v = d[key].clone()
            if v.ndim == 2 and v.shape[0] == pb.shape[0]:
                v[c] = pb[c]
                out[key] = v

    if edges is not None:
        out["ccc_edge_index"] = torch.as_tensor(np.asarray(edges["edge_index"]), dtype=torch.int64)
        out["ccc_edge_type"] = torch.as_tensor(np.asarray(edges["edge_type"]), dtype=torch.int64)
        out["ccc_edge_attr"] = torch.as_tensor(np.asarray(edges["edge_attr"]),
                                               dtype=torch.float32).reshape(-1, 1)
    # The producer saves empty tensors as fresh allocations and everything contiguous.
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            out[k] = torch.empty(v.shape, dtype=v.dtype) if v.nelement() == 0 else v.contiguous()
    return out


def edges_from_liana(df, order: list[str]) -> dict:
    from src.data.liana_processing import build_subject_ccc_features
    if df is None or len(df) == 0:
        return {"edge_index": np.zeros((2, 0), np.int64), "edge_type": np.zeros((0,), np.int64),
                "edge_attr": np.zeros((0, 1), np.float32)}
    f = build_subject_ccc_features(df, order, compute_adjacency=False)
    return {k: f[k] for k in ("edge_index", "edge_type", "edge_attr")}


LIANA_KEY = ["source", "target", "ligand_complex", "receptor_complex"]
# A rerun returns the same interaction table in a different row order (ties in the sort), with
# magnitude ranks that agree to about 1e-15 in most donors and move by up to 7.5e-4 where the
# rank aggregate meets near-ties (R1020037, 28,857 interactions, on the first probe). The HGT reads 1 - magnitude_rank
# as an edge weight in [0, 1] and aggregates over edges, so the comparison is keyed by interaction,
# not by row position, and the tolerance is far below any effect thinning can produce.
RANK_TOL = 1e-3


def probe_compare(d: dict, old, new, order: list[str]) -> dict:
    """Does a LIANA rerun reproduce the stored interactions of an untouched donor?"""
    import pandas as pd
    built = edges_from_liana(old, order)
    stored_ok = (np.array_equal(d["ccc_edge_index"].numpy(), built["edge_index"])
                 and np.array_equal(d["ccc_edge_type"].numpy(), built["edge_type"])
                 and np.array_equal(d["ccc_edge_attr"].numpy().ravel(),
                                    np.asarray(built["edge_attr"]).ravel()))
    ko = set(map(tuple, old[LIANA_KEY].astype(str).values))
    kn = set(map(tuple, new[LIANA_KEY].astype(str).values))
    m = old.merge(new, on=LIANA_KEY, suffixes=("_o", "_n"))
    a, b = m["magnitude_rank_o"].to_numpy(float), m["magnitude_rank_n"].to_numpy(float)
    both = np.isfinite(a) & np.isfinite(b)
    nan_agree = bool(np.array_equal(np.isnan(a), np.isnan(b)))
    eo, en = edges_from_liana(old, order), edges_from_liana(new, order)
    ms = lambda e: sorted(zip(*np.asarray(e["edge_index"]).tolist(), np.asarray(e["edge_type"]).tolist()))
    return {"stored_edges_equal_stored_parquet": bool(stored_ok),
            "same_interaction_set": ko == kn and len(old) == len(new),
            "same_edge_multiset": ms(eo) == ms(en),
            "nan_pattern_agrees": nan_agree,
            "magnitude_rank_maxabs": float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0,
            "n_interactions": int(len(old)), "row_order_identical": bool(
                (old[LIANA_KEY].astype(str).values == new[LIANA_KEY].astype(str).values).all())}


class Source:
    """Row access to the preprocessed h5ad without loading its 72 GB matrices.

    A first build that held the whole AnnData in memory (as `run_liana.py` does) was killed
    without a traceback once twelve LIANA workers and a concurrent 44-worker job shared the host,
    so rows are read per donor from the CSR arrays instead. The rows are the same bytes."""

    def __init__(self, path: Path = H5AD):
        import h5py
        self.f = h5py.File(path, "r")
        self.indptr = {g: self.f[f"{g}/indptr"][:] for g in ("X", "raw/X")}
        self.n_genes = int(self.f["X"].attrs["shape"][1])

    def rows(self, pos: np.ndarray, group: str = "X"):
        """CSR rows `pos` (sorted, unique) of `group`, in that order."""
        import scipy.sparse as sp
        pos = np.asarray(pos, dtype=np.int64)
        ip = self.indptr[group]
        if len(pos) == 0:
            return sp.csr_matrix((0, self.n_genes), dtype=np.float32)
        if np.any(np.diff(pos) <= 0):
            raise ValueError("positions must be sorted and unique")
        br = np.flatnonzero(np.diff(pos) != 1) + 1
        starts, ends = np.r_[0, br], np.r_[br, len(pos)]
        dd, ii = self.f[f"{group}/data"], self.f[f"{group}/indices"]
        data, ind = [], []
        for a, b in zip(starts, ends):
            s, e = ip[pos[a]], ip[pos[b - 1] + 1]
            data.append(dd[s:e])
            ind.append(ii[s:e])
        lens = ip[pos + 1] - ip[pos]
        return sp.csr_matrix((np.concatenate(data), np.concatenate(ind),
                              np.r_[0, np.cumsum(lens)]), shape=(len(pos), self.n_genes))


def read_obs(path: Path = H5AD) -> dict:
    import h5py
    with h5py.File(path, "r") as f:
        o = f["obs"]
        out = {"sid_codes": o["ROSMAP_IndividualID/codes"][:],
               "sid_cats": o["ROSMAP_IndividualID/categories"][:].astype(str),
               "ct_codes": o["supercluster_name/codes"][:],
               "ct_cats": o["supercluster_name/categories"][:].astype(str),
               "barcodes": o["_index"][:].astype(str),
               "var": f["var/_index"][:].astype(str),
               "raw_var": f["raw/var/_index"][:].astype(str)}
    return out


def liana_donor_job(sid: str, pos: np.ndarray, ct_codes: np.ndarray, barcodes: np.ndarray,
                    ct_cats: np.ndarray, var: np.ndarray, raw_var: np.ndarray,
                    tasks: list[tuple[str, np.ndarray, str]]):
    """Worker: read one donor's cells once, then run the producer's own per-subject LIANA call
    (`run_liana._process_one_subject`) on each requested subset. `tasks` holds
    (label, boolean selector over `pos`, parquet path). The AnnData mirrors
    `adata[adata.obs[subject] == sid].copy()`: positional cell order, the categorical with the
    full category list, X log-normalised and raw counts in `.raw`."""
    sys.path.insert(0, str(ROOT))
    import anndata as ad
    import pandas as pd
    from scripts.data.run_liana import _process_one_subject
    src = Source()
    X, R = src.rows(pos, "X"), src.rows(pos, "raw/X")
    out = []
    for label, sel, path in tasks:
        idx = np.flatnonzero(sel)
        obs = pd.DataFrame({"supercluster_name": pd.Categorical.from_codes(
            ct_codes[idx], categories=list(ct_cats)), "ROSMAP_IndividualID": sid},
            index=pd.Index(barcodes[idx]))
        a = ad.AnnData(X=X[idx], obs=obs, var=pd.DataFrame(index=pd.Index(var)))
        a.raw = ad.AnnData(X=R[idx], obs=obs, var=pd.DataFrame(index=pd.Index(raw_var)))
        _, outcome = _process_one_subject(a, sid, "supercluster_name", LIANA["resource"],
                                          LIANA["min_cells"], LIANA["n_perms"], LIANA["seed"], 1,
                                          Path(path))
        out.append((label, sid, outcome))
    return out


def readable_parquet(path: Path) -> bool:
    import pandas as pd
    try:
        return len(pd.read_parquet(path, columns=["source"])) > 0
    except Exception:  # noqa: BLE001  a truncated file from a killed worker
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--populations", nargs="+", default=["MGE interneuron", "Astrocyte"])
    ap.add_argument("--seed", type=int, default=20261008)
    ap.add_argument("--out-root", type=Path, default=ROOT / "data/countmatched_20261008")
    ap.add_argument("--n-jobs-subjects", type=int, default=12)
    ap.add_argument("--n-probe", type=int, default=3,
                    help="untouched donors on which the LIANA rerun must reproduce stored edges")
    ap.add_argument("--n-verify", type=int, default=12,
                    help="donors on which pooled rows and nucleus blocks are checked on the source")
    args = ap.parse_args()

    import pandas as pd
    from joblib import Parallel, delayed

    files = sorted(SRC.glob("*.pt"))
    sids = [f.stem for f in files]
    first = torch.load(files[0], map_location="cpu", weights_only=False, mmap=True)
    order = list(first["cell_type_order"])
    S = order.index(SST_LABEL)
    pops = {p: order.index(p) for p in args.populations}
    tags = {p: p.replace(" ", "_").replace("/", "-") for p in pops}
    for p in pops:
        if list((args.out_root / tags[p]).glob("*.pt")):
            raise SystemExit(f"{args.out_root / tags[p]} already holds .pt files; delete them")

    t0 = time.time()
    ob = read_obs()
    src = Source()
    obs_sid = ob["sid_cats"][ob["sid_codes"]]
    obs_ct = ob["ct_cats"][ob["ct_codes"]]
    by_donor = pd.Series(np.arange(len(obs_sid))).groupby(obs_sid).apply(np.asarray).to_dict()
    print(f"obs for {len(obs_sid)} cells in {time.time()-t0:.0f}s", flush=True)

    def pos_of(sid: str, ct: str) -> np.ndarray:
        p = by_donor[sid]
        return p[obs_ct[p] == ct]

    # ---- 1. every donor's 31 counts match the source --------------------------------------
    stored, k = {}, {}
    bad = []
    for f, sid in zip(files, sids):
        d = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
        stored[sid] = d
        cnt = d["cell_counts"].numpy()
        src_cnt = np.array([len(pos_of(sid, ct)) for ct in order])
        if not np.array_equal(cnt, src_cnt):
            bad.append(sid)
        k[sid] = int(cnt[S])
    if bad:
        raise SystemExit(f"{len(bad)} donors' cell_counts disagree with the h5ad, e.g. {bad[:3]}")
    print(f"counts: all 31 populations match the h5ad in all {len(sids)} donors", flush=True)

    # ---- 2. pooled rows and nucleus blocks reproduce on the source ------------------------
    rng_v = np.random.default_rng(0)
    mr = [s for s in sids if len(stored[s]["available_regions"]) > 1]
    capped = {p: [s for s in sids if int(stored[s]["cell_counts"][c]) > MAX_CELLS_PER_TYPE]
              for p, c in pops.items()}
    vset = set(rng_v.choice(sids, args.n_verify, replace=False).tolist())
    vset |= set(mr[:2]) | {s for p in capped for s in capped[p][:2]}
    verify = []
    for sid in sorted(vset):
        d = stored[sid]
        off = d["cell_offsets"].numpy()
        for c in sorted(set(pops.values()) | {S}):
            pos = pos_of(sid, order[c])
            rec = {"donor": sid, "population": order[c], "n": int(len(pos)),
                   "capped": bool(len(pos) > MAX_CELLS_PER_TYPE),
                   "multiregion": sid in mr}
            if len(pos):
                xr = src.rows(pos)
                m = np.asarray(xr.mean(axis=0), dtype=np.float64).ravel()
                rec["h5ad_mean_vs_pooled_maxabs"] = float(np.abs(m - d["pseudobulk"][c].numpy()).max())
            blk = d["cell_data"][int(off[c]): int(off[c + 1])].numpy()
            rec["stored_rows"] = int(blk.shape[0])
            if blk.shape[0]:
                rec["cell_data_mean_vs_pooled_maxabs"] = float(
                    np.abs(blk.astype(np.float64).mean(0) - d["pseudobulk"][c].numpy()).max())
                if not rec["capped"]:
                    rec["stored_rows_equal_h5ad_rows"] = bool(
                        np.array_equal(xr.toarray().astype(np.float32), blk))
            verify.append(rec)
    worst = max(r.get("h5ad_mean_vs_pooled_maxabs", 0.0) for r in verify)
    worst_unc = max((r.get("cell_data_mean_vs_pooled_maxabs", 0.0) for r in verify
                     if not r["capped"]), default=0.0)
    eq_ok = all(r.get("stored_rows_equal_h5ad_rows", True) for r in verify)
    print(f"verify on {len(vset)} donors: h5ad mean vs pooled max {worst:.2e}; uncapped cell_data "
          f"mean vs pooled max {worst_unc:.2e}; stored rows equal h5ad rows: {eq_ok}", flush=True)
    for r in verify:
        if r["capped"] and "cell_data_mean_vs_pooled_maxabs" in r:
            print(f"    capped {r['donor']} {r['population']}: n {r['n']}, cell_data mean vs pooled "
                  f"{r['cell_data_mean_vs_pooled_maxabs']:.2e} (a 1,000-nucleus subsample)",
                  flush=True)
    if worst > 1e-5 or worst_unc > 1e-5 or not eq_ok:
        raise SystemExit("the source does not reproduce the stored rows; refusing to rebuild")

    def job(sid, tasks):
        pos = np.sort(by_donor[sid])
        return delayed(liana_donor_job)(sid, pos, ob["ct_codes"][pos], ob["barcodes"][pos],
                                        ob["ct_cats"], ob["var"], ob["raw_var"], tasks)

    # ---- 3. the LIANA rerun reproduces stored edges on untouched donors -------------------
    probe_sids = [s for s in sids if s not in mr][: args.n_probe] + mr[:1]
    probe_dir = args.out_root / "_liana_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=min(args.n_jobs_subjects, len(probe_sids)), backend="loky")(
        job(s, [("probe", np.ones(len(by_donor[s]), bool), str(probe_dir / f"liana_{s}.parquet"))])
        for s in probe_sids)
    probe = []
    for s in probe_sids:
        new = pd.read_parquet(probe_dir / f"liana_{s}.parquet")
        old = pd.read_parquet(LIANA_STORED / f"liana_{s}.parquet")
        r = {"donor": s, **probe_compare(stored[s], old, new, order)}
        probe.append(r)
        print(f"  LIANA probe {s}: {r}", flush=True)
    if not all(r["stored_edges_equal_stored_parquet"] and r["same_interaction_set"]
               and r["same_edge_multiset"] and r["nan_pattern_agrees"]
               and r["magnitude_rank_maxabs"] <= RANK_TOL for r in probe):
        raise SystemExit("the LIANA rerun does not reproduce stored interactions; refusing to rebuild")

    # ---- 4. draws ------------------------------------------------------------------------
    plan, changed = {}, {}
    for p, c in pops.items():
        plan[p] = {sid: draw(pos_of(sid, p), k[sid], donor_rng(args.seed, sid, c)) for sid in sids}
        changed[p] = [s for s in sids if len(plan[p][s]) < int(stored[s]["cell_counts"][c])]
        n = np.array([len(plan[p][s]) for s in sids])
        kk = np.array([k[s] for s in sids])
        print(f"{p}: n_d == k_d in {(n == kk).sum()} donors, n_d < k_d (too few P nuclei) in "
              f"{(n < kk).sum()}; changed donors {len(changed[p])}", flush=True)

    # ---- 5. LIANA on every changed donor (one read per donor serves both arms) ------------
    reused, todo = {p: 0 for p in pops}, {}
    for p in pops:
        (args.out_root / tags[p] / "liana").mkdir(parents=True, exist_ok=True)
    for sid in sids:
        dpos = np.sort(by_donor[sid])
        tasks = []
        for p in pops:
            if sid not in set(changed[p]):
                continue
            pq = args.out_root / tags[p] / "liana" / f"liana_{sid}.parquet"
            if pq.exists() and readable_parquet(pq):
                reused[p] += 1
                continue
            sel = (obs_ct[dpos] != p) | np.isin(dpos, plan[p][sid])
            tasks.append((p, sel, str(pq)))
        if tasks:
            todo[sid] = tasks
    print(f"LIANA: {sum(len(t) for t in todo.values())} (arm, donor) runs over {len(todo)} donors; "
          f"reusing {reused} readable parquets from the interrupted build (same draws)", flush=True)
    t1 = time.time()
    res = Parallel(n_jobs=args.n_jobs_subjects, backend="loky", pre_dispatch="n_jobs")(
        job(s, t) for s, t in todo.items())
    res = [r for rr in res for r in rr]
    failed = [(p, s) for p, s, o in res if o == "failed"]
    if failed:
        raise SystemExit(f"LIANA failed on {len(failed)} (arm, donor) runs, e.g. {failed[:3]}")
    print(f"LIANA done in {time.time()-t1:.0f}s", flush=True)

    # ---- 6. write the trees --------------------------------------------------------------
    summary = {}
    for p, c in pops.items():
        out = args.out_root / tags[p]
        ldir = out / "liana"
        per = []
        changed_set = set(changed[p])
        for f, sid in zip(files, sids):
            d = stored[sid]
            if sid not in changed_set:
                shutil.copy2(f, out / f.name)
                per.append({"donor": sid, "k": k[sid], "n": int(d["cell_counts"][c]),
                            "original": int(d["cell_counts"][c]), "changed": False})
                continue
            ch = plan[p][sid]
            xr = src.rows(ch)
            rows = xr.toarray().astype(np.float32)
            pq = ldir / f"liana_{sid}.parquet"
            df = pd.read_parquet(pq) if pq.exists() else None
            e = edges_from_liana(df, order)
            # The producer's own operation: scipy's mean over the sparse rows.
            pooled = np.asarray(xr.mean(axis=0)).ravel() if len(ch) else None
            new = thin_payload(d, c, rows, e, pooled=pooled)
            torch.save(new, out / f.name)
            ei = np.asarray(e["edge_index"])
            per.append({"donor": sid, "k": k[sid], "n": int(len(ch)),
                        "original": int(d["cell_counts"][c]), "changed": True,
                        "liana_parquet": pq.exists(),
                        "edges_before": int(d["ccc_edge_index"].shape[1]),
                        "edges_after": int(ei.shape[1]),
                        "edges_touching_P_before": int((d["ccc_edge_index"].numpy() == c).any(0).sum()),
                        "edges_touching_P_after": int((ei == c).any(0).sum()) if ei.size else 0})
        shutil.copy2(SRC / "gene_names.npy", out / "gene_names.npy")
        n = np.array([r["n"] for r in per])
        dl = np.array([s not in mr for s in sids])
        summary[p] = {"median_n_all": float(np.median(n)), "median_n_dlpfc_only": float(np.median(n[dl])),
                      "median_k_dlpfc_only": float(np.median(np.array([k[s] for s in sids])[dl])),
                      "n_absent": int((n == 0).sum()), "n_with_nucleus_rows": int((n >= 50).sum()),
                      "n_changed": len(changed[p]), "n_liana_reused": reused[p]}
        (out / "COUNTMATCHED.json").write_text(json.dumps({
            "population": p, "population_index": c, "matched_to": SST_LABEL,
            "matched_index": S, "seed": args.seed, "n_donors": len(sids),
            "summary": summary[p],
            "source": str(H5AD), "liana": LIANA, "liana_stored_cache": str(LIANA_STORED),
            "liana_rank_tolerance": RANK_TOL,
            "min_cells_threshold": MIN_CELLS_THRESHOLD, "max_cells_per_type": MAX_CELLS_PER_TYPE,
            "verify": verify, "liana_probe": probe,
            "capped_donors": capped[p], "multiregion_donors": mr,
            "regional_rows": ("every region_*_pseudobulk row of the population is set to the thinned "
                              "pooled row, the planted design's convention; region rows are not "
                              "rebuilt per region"),
            "tabpfn_cache": "NOT rebuilt; train against data/canonical unchanged",
            "per_donor": per,
        }, indent=1))
        print(f"wrote {out}: {summary[p]}", flush=True)
    shutil.rmtree(probe_dir)
    print(f"done in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
