"""The arguments added for the 8 October meta-review must leave the published analyses unchanged.

`peripheral_vs_central_myeloid.build(exclude_symbols=...)` and the extracted `population_search`
are checked on synthetic data: no exclusion is the published path, an exclusion removes exactly the
named shared genes and nothing else, and `population_search` is the block `main` used to carry
inline (reproduced here verbatim as the reference). `serum_predicts_brain_proteins.main(out_dir)`
is checked on the real inputs when they are present: it writes only into `out_dir`, leaves the
canonical summary untouched, and its per-donor table reproduces every recorded r.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.connection.monocyte import peripheral_vs_central_myeloid as P

ROOT = Path(__file__).resolve().parents[3]


def _synthetic(n_donors=12, n_genes=30, n_ct=4, seed=0):
    rng = np.random.default_rng(seed)
    gene_ids = [f"ENSG{i:05d}.1" for i in range(n_genes)]
    syms = [f"G{i}" for i in range(n_genes)]
    samples = [f"S{i}" for i in range(n_donors)]
    tpm = pd.DataFrame(rng.gamma(2.0, 3.0, (n_genes, n_donors)), index=gene_ids, columns=samples)
    tpm.iloc[0] = 0.0                                       # fails the monocyte retention filter
    panel = syms[::-1][:25] + ["BRAIN_ONLY"]                # different order, one panel-only gene
    pb = rng.gamma(2.0, 1.0, (n_donors + 3, max(n_ct, P.MICROGLIA + 1), len(panel)))
    pb[:, P.MICROGLIA, 3] = 0.0                             # fails the microglial filter
    ids = [f"R{i}" for i in range(n_donors)]
    pos = {d: i + 3 for i, d in enumerate(ids)}
    arm = pd.DataFrame({"individualID": ids, "sample": samples})
    return arm, tpm, pb, pos, panel, dict(zip(gene_ids, syms))


def _same(a, b):
    assert a[0] == b[0] and a[3] == b[3] and a[4] == b[4]
    for i in (1, 2, 5, 6):
        assert np.array_equal(a[i], b[i])


def test_build_without_exclusion_is_the_published_path():
    args = _synthetic()
    ref = P.build(*args)
    _same(ref, P.build(*args, exclude_symbols=None))
    _same(ref, P.build(*args, exclude_symbols=frozenset()))
    _same(ref, P.build(*args, exclude_symbols={"NOT_A_GENE"}))


def test_build_exclusion_removes_exactly_the_named_shared_genes():
    arm, tpm, pb, pos, panel, id2sym = _synthetic()
    ids, raw, mono_all, mc, bc, expr, brain = P.build(arm, tpm, pb, pos, panel, id2sym)
    shared = [panel[b] for b in bc]
    drop = {shared[1], shared[4], "BRAIN_ONLY"}
    ids2, raw2, mono2, mc2, bc2, expr2, brain2 = P.build(arm, tpm, pb, pos, panel, id2sym,
                                                         exclude_symbols=drop)
    shared2 = [panel[b] for b in bc2]
    assert shared2 == [s for s in shared if s not in drop]
    assert len(shared2) == len(shared) - 2
    # the microglial filter is per gene, so the surviving genes keep their flags
    assert list(expr2) == [e for s, e in zip(shared, expr) if s not in drop]
    # the predictive arm's inputs are untouched
    assert np.array_equal(mono2, mono_all) and np.array_equal(raw2, raw)
    assert np.array_equal(brain2, brain) and ids2 == ids


def _inline_reference(mono_shared_all, brain, brain_cols, mask, Zt, n_perm, seed):
    """The block `main` carried before `population_search` was extracted, verbatim."""
    n = len(mono_shared_all)
    mg_name = P.CELL_TYPE_ORDER[P.MICROGLIA]
    cols = np.asarray(brain_cols)[mask]
    Mr = P.residualize(mono_shared_all[:, mask], Zt)
    mats, gaps, names_ct = [], {}, []
    for c in range(brain.shape[1]):
        T = brain[:, c, :][:, cols]
        if T.std() == 0:
            continue
        Cx, st = P.match_statistics(Mr, P.residualize(T, Zt))
        nm = P.CELL_TYPE_ORDER[c] if c < len(P.CELL_TYPE_ORDER) else f"celltype_{c}"
        mats.append(Cx); names_ct.append(nm); gaps[nm] = round(st["gap"], 4)
    rng = np.random.default_rng(seed)
    rows_i = np.arange(n)
    offs = np.array([Cx[~np.eye(n, dtype=bool)].mean() for Cx in mats])
    nmax = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        nmax[i] = np.max([Cx[rows_i, p].mean() for Cx in mats] - offs)
    ranked = sorted(gaps.items(), key=lambda kv: -kv[1])
    rk = 1 + [k for k, _ in ranked].index(mg_name)
    return {"n_genes": int(mask.sum()), "microglia_rank": rk, "n_cell_types": len(ranked),
            "microglia_gap": gaps[mg_name], "runner_up": ranked[1] if rk == 1 else ranked[0],
            "null_of_the_max": {"mean": round(float(nmax.mean()), 4),
                                "sd": round(float(nmax.std()), 4),
                                "p_for_microglia": round(P.p_add_one(nmax, gaps[mg_name]), 4),
                                "n_perm": n_perm},
            "gap": dict(ranked)}, nmax


def test_population_search_is_the_inline_block():
    arm, tpm, pb, pos, panel, id2sym = _synthetic(n_donors=15)
    ids, raw, mono_all, mc, bc, expr, brain = P.build(arm, tpm, pb, pos, panel, id2sym)
    rng = np.random.default_rng(3)
    Zt = rng.standard_normal((len(ids), 4))
    for mask in (expr, np.ones(len(bc), dtype=bool)):
        ref, ref_null = _inline_reference(mono_all[:, mc], brain, bc, mask, Zt, 50, 42)
        got, detail = P.population_search(mono_all[:, mc], brain, bc, mask, Zt, n_perm=50, seed=42)
        assert got == ref
        assert np.array_equal(detail["null_max_draws"], ref_null)
        assert {k: round(v, 4) for k, v in detail["gap_unrounded"].items()} == got["gap"]


def test_exclusion_sets_from_gene_records():
    from scripts.audit.meta_review_rna_identity_exclusions import exclusion_sets
    g = pd.DataFrame([
        ("chr6", 29_941_260, 29_949_572, "a", "HLA-A", "protein_coding"),
        ("chr6", 28_000_000, 28_510_120, "b", "EDGE_LO", "protein_coding"),   # touches start
        ("chr6", 33_480_577, 33_500_000, "c", "EDGE_HI", "protein_coding"),   # touches end
        ("chr6", 33_480_578, 33_600_000, "d", "OUTSIDE", "protein_coding"),
        ("chrX", 1, 10, "e", "CD99", "protein_coding"),
        ("chrY", 1, 10, "e_PAR_Y", "CD99", "protein_coding"),
        ("chrY", 20, 30, "f", "UTY", "protein_coding"),
        ("chr1", 1, 10, "g", "AUTO", "protein_coding"),
    ], columns=["chrom", "start", "end", "gene_id", "gene_name", "gene_type"])
    s = exclusion_sets(g)
    assert s["hla"] == {"HLA-A"}
    assert s["xy"] == {"CD99", "UTY"}
    assert s["hla_xy"] == {"HLA-A", "CD99", "UTY"}
    assert s["mhc_xy"] == {"HLA-A", "EDGE_LO", "EDGE_HI", "CD99", "UTY"}


# ---- serum producer: out_dir ----

SERUM_INPUT = Path("/host/milan/tank/Joon/__datasets/ROSMAP/brain_proteomics_srm/srm_data_1226.txt")
CANONICAL = ROOT / "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_serum_default_out_dir_is_the_canonical_snapshot():
    from scripts.connection.modalities import serum_predicts_brain_proteins as S
    assert S.DEFAULT_OUT_DIR == ROOT / "outputs/canonical/modalities_snapshot"


@pytest.mark.slow
@pytest.mark.skipif(not (SERUM_INPUT.exists() and CANONICAL.exists()), reason="ROSMAP inputs absent")
def test_serum_out_dir_writes_there_only_and_per_donor_reproduces_r(tmp_path, monkeypatch):
    from scipy import stats
    from scripts.connection.modalities import serum_predicts_brain_proteins as S
    monkeypatch.setenv("ADJUST_SEX", "1")
    monkeypatch.setattr(S, "N_NULL", 3)       # r and the analytic p do not depend on the null
    before = _sha(CANONICAL)
    S.main(tmp_path)
    assert _sha(CANONICAL) == before
    got = json.loads((tmp_path / "serum_predicts_brain_proteins_sexadj.json").read_text())
    canon = json.loads(CANONICAL.read_text())
    assert {r["protein"]: r["r"] for r in got["rows"]} == {r["protein"]: r["r"] for r in canon["rows"]}
    # Under pytest numpy is imported before the producer pins BLAS to one thread, so the ridge is
    # reassociated and the analytic p moves in its last digits (seen: 5e-17 on VGF). The standalone
    # producer run, single-threaded, reproduces p exactly; here the bar is the estimator.
    gp = {r["protein"]: r["p"] for r in got["rows"]}
    for r in canon["rows"]:
        assert gp[r["protein"]] == pytest.approx(r["p"], rel=1e-9)
    per = pd.read_csv(tmp_path / "serum_predicts_brain_proteins_sexadj_per_donor.csv")
    for r in canon["rows"]:
        d = per[per["protein"] == r["protein"]]
        assert len(d) == r["n_heldout"]
        assert round(float(stats.pearsonr(d["measured_as_scored"], d["serum_prediction"])[0]), 4) == r["r"]
