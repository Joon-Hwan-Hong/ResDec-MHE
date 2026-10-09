"""Does a donor's circulating monocyte transcriptome track their own brain microglia?

WHERE THIS SITS. EXP-327 measured that the circulating metabolome reaches the resilience residual
(+0.3897 deployed) while the monocyte transcriptome does not, at a design detecting 0.1482 with a
positive control that passes. That dissociation is between two SUBSTRATES rather than two assays,
and it is the project's most interesting negative. It leaves one question unasked: peripheral and
central myeloid cells share a lineage, so does the peripheral one report on the central one at all?
`blood_overlap_microglia_coverage.csv` was built for exactly this and never used.

BATCH B IS THE PRIMARY, AND ALL 141 RUN BESIDE IT. Of the 141 donors carrying both a monocyte
library and a brain tensor, 136 are batch B (76 bp HiSeq) and 5 are batch A (50 bp NovaSeq). EXP-326
established that batch carries no PHENOTYPE, which is what licensed pooling for the resilience arm.
This arm is expression against expression, where read length acts directly on the predictor, so the
primary holds the platform fixed. The five batch-A donors are then CONDITIONED ON rather than
discarded: the all-141 arm carries batch in the covariate set alongside sex, age, nuclei count and
read depth. Partial coverage is the normal condition of these assays and not a disqualification, so
the arm that drops those donors owes the arm that keeps them.

TWO ARMS, because they fail differently.

ARM A ASKS THE QUESTION DIRECTLY: is donor i's monocyte profile more like donor i's microglia
profile than like donor j's? Every gene is z-scored across donors first, which removes the mean
expression profile; without that step any two profiles correlate near +0.9 because both are mostly
"genes expressed at typical levels", and the diagonal would carry no information. The statistic is
the mean diagonal minus the mean off-diagonal of the donor-by-donor correlation matrix, plus how
often a donor's own partner ranks first out of 136.

ARM A'S POSITIVE CONTROL IS BRAIN AGAINST BRAIN. Microglia matched to oligodendrocyte in the same
donors, same genes, same statistic. Two cell types from one nuclei preparation share donor-level
depth and composition, so this is an UPPER BOUND on what the instrument can see rather than a
matched comparison, and its job is to prove the instrument sees donor identity when it is there.

ARM A RUNS AT THREE LEVELS OF ADJUSTMENT, because a raw gap is not yet a myeloid statement. Sex and
age are carried by both tissues, so a gap built from them says something about demographics; the
third stage additionally removes microglial nuclei count and monocyte sequencing depth, the two
measurement-side quantities that could couple the sides through library quality. The brain-to-brain
reference is recomputed at every stage so the comparison stays matched.

ARM B ASKS THE PREDICTIVE FORM and carries a specificity control the direct form cannot. Ridge from
the full retained monocyte transcriptome to each cell type's first principal component, all 31, with
the multiplicity carried by the distribution of the MAXIMUM absolute correlation under donor
permutation. If monocyte expression predicts microglia no better than it predicts oligodendrocyte or
astrocyte, there is no myeloid-specific convergence, only a donor-level covariate. Microglia's own
RANK among the 31 is the reportable quantity.

TRAPS HANDLED. Scoring is within fold and aggregated by Fisher z, never pooled, and the producer
asserts a no-information predictor scores zero. Alpha is chosen by MAJORITY VOTE across the five
folds; selecting on fold 0 alone drove a control from +0.2005 to +0.0575 in EXP-334. The gene filter
and the standardisation are fit on TRAINING rows only. The permutation p floor is 1/(n_perm+1).

MICROGLIAL COVERAGE VARIES 13 TO 3,713 NUCLEI PER DONOR and a pseudobulk from 13 nuclei is noisy, so
the arm reports whether its per-donor score depends on coverage and reruns above the median.

RUN: .venv/bin/python -u scripts/connection/monocyte/peripheral_vs_central_myeloid.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte.run_resilience_arm import (  # noqa: E402
    ALPHAS, MIN_FRAC, MIN_TPM, load_metadata,
)
from scripts.connection.monocyte.run_resilience_arm_pooled import (  # noqa: E402
    alpha_ops, apply_op, assert_no_information_scores_zero, fold_scored_r, pick_alpha,
)
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

MANIFEST = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
MATRIX = ROOT / "outputs/monocyte_quant/_matrix"
PSEUDOBULK = ROOT / "outputs/canonical/celltype_pseudobulk_matrix.npz"
COVERAGE = ROOT / "outputs/canonical/modalities_snapshot/blood_overlap_microglia_coverage.csv"
PANEL = ROOT / "data/precomputed/gene_names.npy"
OUT = ROOT / "outputs/canonical/modalities_snapshot/peripheral_vs_central_myeloid.json"

MICROGLIA, OLIGODENDROCYTE = 4, 1
N_PERM, SEED, K = 1000, 42, 5
MIN_BRAIN_FRAC = 0.25


def detectable_r(n: int) -> float:
    """Two-sided |r| at 80% power and alpha 0.05, the bound every arm in this programme prints."""
    return float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n - 3)))


def zscore_genes(M: np.ndarray) -> np.ndarray:
    """Centre and scale each gene across donors, so a pair's correlation is not the mean profile."""
    sd = M.std(0)
    sd[sd == 0] = 1.0
    return (M - M.mean(0)) / sd


def match_statistics(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, dict]:
    """Donor-by-donor correlation across genes, and how far the diagonal stands above the rest."""
    C = np.corrcoef(zscore_genes(A), zscore_genes(B))[: len(A), len(A):]
    n = len(C)
    off = ~np.eye(n, dtype=bool)
    diag = np.diag(C)
    # A donor's own partner's rank among all n candidates, 1 = best.
    ranks = np.array([1 + int((C[i] > C[i, i]).sum()) for i in range(n)])
    return C, {"mean_diagonal": float(diag.mean()),
               "mean_off_diagonal": float(C[off].mean()),
               "gap": float(diag.mean() - C[off].mean()),
               "top1_accuracy": float((ranks == 1).mean()),
               "mean_percentile_rank": float((1 - (ranks - 1) / (n - 1)).mean())}


def residualize(M: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Project donor-level covariates out of every gene, so a shared covariate cannot do the work.

    Sex and age are carried by both tissues, so a monocyte-to-microglia gap built from them is a
    statement about demographics rather than about myeloid biology. The technical stage adds
    sequencing depth and microglial nuclei count, which are the two measurement-side quantities that
    could couple the sides through library quality.
    """
    A = np.column_stack([np.ones(len(M)), (Z - Z.mean(0)) / Z.std(0)])
    return M - A @ np.linalg.lstsq(A, M, rcond=None)[0]


def match_null(C: np.ndarray, n_perm: int, seed: int) -> dict:
    """Permute which brain profile belongs to which donor; the matrix itself never changes."""
    n = len(C)
    off = ~np.eye(n, dtype=bool)
    off_mean = C[off].mean()
    rng = np.random.default_rng(seed)
    gaps, accs = np.empty(n_perm), np.empty(n_perm)
    rows, row_max = np.arange(n), C.max(1)
    for i in range(n_perm):
        picked = C[rows, rng.permutation(n)]
        gaps[i] = picked.mean() - off_mean
        accs[i] = float((picked >= row_max).mean())
    return {"n_perm": n_perm,
            "gap_null_mean": float(gaps.mean()), "gap_null_sd": float(gaps.std()),
            "accuracy_null_mean": float(accs.mean()), "accuracy_null_sd": float(accs.std()),
            "_gaps": gaps, "_accs": accs}


def p_add_one(draws: np.ndarray, observed: float) -> float:
    return float((np.sum(draws >= observed) + 1) / (len(draws) + 1))


def inner_operators(Xtr: np.ndarray, seed: int) -> list:
    """`pick_alpha`'s inner-CV ridge operators, computed once per fold instead of once per target.

    The inner split is stratified on a constant label, so it depends on the row count and the seed
    alone; the operators depend on the predictor alone. Both are the same for all 33 targets, and
    `pick_alpha` rebuilds them for each one. Hoisting is code motion: the arrays are identical.
    """
    from sklearn.model_selection import StratifiedKFold
    out = []
    for itr, iva in StratifiedKFold(K, shuffle=True, random_state=seed).split(
            Xtr, np.zeros(len(Xtr), dtype=int)):
        out.append((itr, iva, alpha_ops(Xtr[itr], Xtr[iva], ALPHAS)))
    return out


def alpha_from(inner: list, ytr: np.ndarray) -> int:
    err = np.zeros(len(ALPHAS))
    for itr, iva, Hs in inner:
        for i, H in enumerate(Hs):
            err[i] += float(((apply_op(H, ytr[itr]) - ytr[iva]) ** 2).sum())
    return int(np.argmin(err))


def load_donors() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monocyte samples for donors carrying a brain tensor, deduplicated by sequencing depth."""
    man = pd.read_csv(MANIFEST)
    qc = pd.read_csv(MATRIX / "sample_qc.csv", index_col=0)
    cov = pd.read_csv(COVERAGE)
    ids = set(cov["individualID"].astype(str))
    arm = man[man["individualID"].astype(str).isin(ids)].copy()
    if "depth_flag" in qc.columns:
        arm = arm[~arm["sample"].isin(set(qc.index[qc["depth_flag"].astype(bool)]))]
    arm = arm.join(qc[["num_processed"]], on="sample")
    arm = arm.sort_values("num_processed", ascending=False).drop_duplicates("individualID")
    return arm, cov.set_index(cov["individualID"].astype(str))


def build(arm: pd.DataFrame, tpm: pd.DataFrame, pb: np.ndarray, pos: dict,
          panel: list[str], id2sym: dict,
          exclude_symbols: frozenset[str] | set[str] | None = None) -> tuple:
    """Monocyte TPM, brain pseudobulk and the shared-gene views, all on one donor order.

    `exclude_symbols` removes those gene symbols from the SHARED set only, before the microglial
    expression filter, which acts on each gene independently, so excluding first or after selects
    the same genes. The monocyte retention filter and `mono_all` are untouched, so the predictive
    arm is unaffected. None or empty is the published analysis.
    """
    ids = arm["individualID"].astype(str).tolist()
    raw = tpm[arm["sample"]].T.to_numpy(float)
    keep = (raw >= MIN_TPM).mean(0) >= MIN_FRAC
    kept_syms = [id2sym.get(str(g)) for g in np.asarray(tpm.index)[keep]]

    pset = {s: j for j, s in enumerate(panel)}
    brain = pb[[pos[i] for i in ids]]
    drop = exclude_symbols or frozenset()
    shared = [(c, pset[s]) for c, s in enumerate(kept_syms) if s in pset and s not in drop]
    mono_cols = [c for c, _ in shared]
    brain_cols = [b for _, b in shared]
    mg = brain[:, MICROGLIA, :][:, brain_cols]
    expressed = (mg > 0).mean(0) >= MIN_BRAIN_FRAC
    return (ids, raw, np.log2(raw[:, keep] + 1.0), mono_cols, brain_cols, expressed, brain)


def population_search(mono_shared_all: np.ndarray, brain: np.ndarray, brain_cols: list[int],
                      mask: np.ndarray, Zt: np.ndarray, n_perm: int = N_PERM,
                      seed: int = SEED) -> tuple[dict, dict]:
    """The same-minus-other gap against every brain population, and the null of its maximum.

    Both sides are residualized on `Zt` per population; the multiplicity across populations is
    carried by the distribution of the MAXIMUM gap over `n_perm` donor-label permutations, one
    permutation shared by all populations per draw. Returns the rounded summary `main` records and
    the unrounded per-population gaps and null draws.
    """
    n = len(mono_shared_all)
    mg_name = CELL_TYPE_ORDER[MICROGLIA]
    cols = np.asarray(brain_cols)[mask]
    Mr = residualize(mono_shared_all[:, mask], Zt)
    mats, gaps, names_ct, full = [], {}, [], {}
    for c in range(brain.shape[1]):
        T = brain[:, c, :][:, cols]
        if T.std() == 0:
            continue
        Cx, st = match_statistics(Mr, residualize(T, Zt))
        nm = CELL_TYPE_ORDER[c] if c < len(CELL_TYPE_ORDER) else f"celltype_{c}"
        mats.append(Cx); names_ct.append(nm); gaps[nm] = round(st["gap"], 4); full[nm] = st["gap"]
    rng = np.random.default_rng(seed)
    rows_i = np.arange(n)
    offs = np.array([Cx[~np.eye(n, dtype=bool)].mean() for Cx in mats])
    nmax = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        nmax[i] = np.max([Cx[rows_i, p].mean() for Cx in mats] - offs)
    ranked = sorted(gaps.items(), key=lambda kv: -kv[1])
    rk = 1 + [k for k, _ in ranked].index(mg_name)
    entry = {
        "n_genes": int(mask.sum()), "microglia_rank": rk, "n_cell_types": len(ranked),
        "microglia_gap": gaps[mg_name], "runner_up": ranked[1] if rk == 1 else ranked[0],
        "null_of_the_max": {"mean": round(float(nmax.mean()), 4),
                            "sd": round(float(nmax.std()), 4),
                            "p_for_microglia": round(p_add_one(nmax, gaps[mg_name]), 4),
                            "n_perm": n_perm},
        "gap": dict(ranked)}
    return entry, {"gap_unrounded": full, "null_max_draws": nmax, "populations": names_ct}


def main() -> None:
    arm_all, cov = load_donors()
    tpm = pd.read_parquet(MATRIX / "gene_tpm.parquet")
    z = np.load(PSEUDOBULK, allow_pickle=True)
    pb = z["pseudobulk"]
    pos = {str(s): i for i, s in enumerate(z["subject_ids"])}
    panel = [str(g) for g in np.load(PANEL, allow_pickle=True)]
    cw = pd.read_csv(MATRIX / "gene_id_to_symbol.csv")
    id2sym = dict(zip(cw["gene_id"].astype(str), cw["gene_symbol"].astype(str)))

    arm = arm_all[arm_all["batch"] == "B_hiseq_76bp"].copy()
    n_a = int((arm_all["batch"] != "B_hiseq_76bp").sum())
    print(f"donors carrying a monocyte library AND a brain tensor: {len(arm_all)}   "
          f"batch B {len(arm)}, batch A {n_a} (batch A is the sensitivity, not the arm)")

    ids, raw, mono_all, mono_cols, brain_cols, expressed, brain = build(
        arm, tpm, pb, pos, panel, id2sym)
    n = len(ids)
    mono_shared_all = mono_all[:, mono_cols]          # every shared gene, before the microglia filter
    mono_shared = mono_shared_all[:, expressed]
    mg_shared = brain[:, MICROGLIA, :][:, brain_cols][:, expressed]
    olig_shared = brain[:, OLIGODENDROCYTE, :][:, brain_cols][:, expressed]
    print(f"  monocyte genes retained (TPM>={MIN_TPM} in >={MIN_FRAC:.0%}): {mono_all.shape[1]}")
    print(f"  shared with the {len(panel)}-gene brain panel: {len(mono_cols)}; "
          f"nonzero in >={MIN_BRAIN_FRAC:.0%} of microglia: {int(expressed.sum())}")
    print(f"  detectable |r| at n {n}, 80% power: {detectable_r(n):.4f}")

    md = load_metadata(ids).reindex(ids)
    sex = pd.to_numeric(md["msex"], errors="coerce").to_numpy(float)
    age = pd.to_numeric(md["age_death"], errors="coerce").to_numpy(float)
    if not (np.isfinite(sex).all() and np.isfinite(age).all()):
        raise RuntimeError("age_death or msex missing for some donors; refusing to substitute")
    mg_cells = cov.loc[ids, "mg_cells"].to_numpy(float)
    depth = arm["num_processed"].to_numpy(float)

    # --- ARM A: does a donor's monocyte profile find its own microglia? ---
    # THREE STAGES, because a raw gap is not yet a myeloid statement. Sex and age are carried by
    # both tissues, so a gap built from them says nothing about myeloid biology; the technical stage
    # adds the two depth measures that could couple the sides through library quality.
    stages = {
        "raw": None,
        "demographics_removed": np.column_stack([sex, age]),
        "demographics_and_technical_removed": np.column_stack([sex, age, mg_cells, depth]),
    }
    print(f"\nARM A  monocyte -> its own microglia, {int(expressed.sum())} genes, {n} donors")
    arm_a, C = {}, None
    for label, Z in stages.items():
        M = mono_shared if Z is None else residualize(mono_shared, Z)
        G = mg_shared if Z is None else residualize(mg_shared, Z)
        O = olig_shared if Z is None else residualize(olig_shared, Z)
        Cs, obs = match_statistics(M, G)
        nl = match_null(Cs, N_PERM, SEED)
        Cc, ctrl = match_statistics(O, G)
        nc = match_null(Cc, N_PERM, SEED)
        if C is None:
            C = Cs
        arm_a[label] = {
            "observed": {k: round(v, 4) for k, v in obs.items()},
            "null": {k: round(v, 4) for k, v in nl.items() if not k.startswith("_")},
            "p_gap": round(p_add_one(nl["_gaps"], obs["gap"]), 4),
            "p_top1_accuracy": round(p_add_one(nl["_accs"], obs["top1_accuracy"]), 4),
            "brain_to_brain_reference": {
                "observed": {k: round(v, 4) for k, v in ctrl.items()},
                "null_gap_sd": round(nc["gap_null_sd"], 4),
                "p_gap": round(p_add_one(nc["_gaps"], ctrl["gap"]), 4)},
            "gap_as_a_fraction_of_the_brain_reference": round(obs["gap"] / ctrl["gap"], 4),
        }
        a = arm_a[label]
        print(f"  {label:36s} gap {obs['gap']:+.4f} vs null {nl['gap_null_mean']:+.4f} "
              f"+/- {nl['gap_null_sd']:.4f}  p {a['p_gap']:.4f}   "
              f"top-1 {obs['top1_accuracy']:.1%} (chance {1/n:.2%}, p {a['p_top1_accuracy']:.4f})")
        print(f"  {'':36s} brain-to-brain reference gap {ctrl['gap']:+.4f}, "
              f"top-1 {ctrl['top1_accuracy']:.1%}; "
              f"the monocyte gap is {a['gap_as_a_fraction_of_the_brain_reference']:.1%} of it")

    # IS THE SURVIVING GAP MYELOID? The same statistic against every cell type, fully adjusted.
    # TWO GENE SETS, because the primary one was chosen by microglial expression and therefore
    # favours microglia; the sensitivity drops that filter and keeps every shared gene. The
    # multiplicity across 31 cell types is carried by the distribution of the MAXIMUM gap.
    Zt = stages["demographics_and_technical_removed"]
    specificity = {}
    for gset, mask in (("microglia_expressed_genes", expressed),
                       ("every_shared_gene", np.ones(len(brain_cols), dtype=bool))):
        specificity[gset], detail = population_search(mono_shared_all, brain, brain_cols, mask, Zt)
        s = specificity[gset]
        rk, nmax, ranked = s["microglia_rank"], detail["null_max_draws"], s["gap"]
        print(f"  SPECIFICITY on {gset} ({int(mask.sum())} genes): microglia ranks {rk} of "
              f"{len(ranked)} at {s['microglia_gap']:+.4f}, next {s['runner_up'][0]} "
              f"{s['runner_up'][1]:+.4f}; vs null-of-the-max {nmax.mean():+.4f} "
              f"+/- {nmax.std():.4f}, p {s['null_of_the_max']['p_for_microglia']:.4f}")

    # ALL 141 DONORS, WITH BATCH CONDITIONED ON RATHER THAN 5 OF THEM DISCARDED. Partial coverage
    # is the normal condition of these assays, not a disqualification, so the arm that drops the
    # batch-A donors owes the arm that keeps them. Read length shifts the monocyte side, so batch
    # enters `residualize` alongside the demographic and technical covariates.
    ids141, raw141, mono141, mcol141, bcol141, expr141, brain141 = build(
        arm_all, tpm, pb, pos, panel, id2sym)
    md141 = load_metadata(ids141).reindex(ids141)
    Z141 = np.column_stack([
        pd.to_numeric(md141["msex"], errors="coerce").to_numpy(float),
        pd.to_numeric(md141["age_death"], errors="coerce").to_numpy(float),
        cov.loc[ids141, "mg_cells"].to_numpy(float),
        arm_all["num_processed"].to_numpy(float),
        (arm_all["batch"].astype(str) == "B_hiseq_76bp").to_numpy(float)])
    M141 = residualize(mono141[:, mcol141][:, expr141], Z141)
    G141 = residualize(brain141[:, MICROGLIA, :][:, bcol141][:, expr141], Z141)
    O141 = residualize(brain141[:, OLIGODENDROCYTE, :][:, bcol141][:, expr141], Z141)
    C141, obs141 = match_statistics(M141, G141)
    nl141 = match_null(C141, N_PERM, SEED)
    ctrl141 = match_statistics(O141, G141)[1]
    both = {"n": len(ids141), "n_genes": int(expr141.sum()),
            "covariates": "sex, age, microglial nuclei count, monocyte read depth, batch",
            "observed": {k: round(v, 4) for k, v in obs141.items()},
            "null": {k: round(v, 4) for k, v in nl141.items() if not k.startswith("_")},
            "p_gap": round(p_add_one(nl141["_gaps"], obs141["gap"]), 4),
            "brain_to_brain_reference_gap": round(ctrl141["gap"], 4),
            "gap_as_a_fraction_of_the_brain_reference":
                round(obs141["gap"] / ctrl141["gap"], 4)}
    print(f"  ALL {len(ids141)} DONORS, batch conditioned on rather than dropped: "
          f"gap {obs141['gap']:+.4f} vs null {nl141['gap_null_mean']:+.4f} "
          f"+/- {nl141['gap_null_sd']:.4f}, p {both['p_gap']:.4f}; brain reference "
          f"{ctrl141['gap']:+.4f}, so {both['gap_as_a_fraction_of_the_brain_reference']:.1%} of it")

    r_cov = float(stats.spearmanr(mg_cells, np.diag(C)).statistic)
    hi = mg_cells >= np.median(mg_cells)
    obs_hi = match_statistics(mono_shared[hi], mg_shared[hi])[1]
    print(f"  microglial coverage: median {np.median(mg_cells):.0f} nuclei "
          f"({mg_cells.min():.0f} to {mg_cells.max():.0f}); "
          f"its Spearman with a donor's own raw match {r_cov:+.4f}")
    print(f"  above the median coverage ({int(hi.sum())} donors): gap {obs_hi['gap']:+.4f}, "
          f"top-1 {obs_hi['top1_accuracy']:.1%}")

    # --- ARM B: monocyte expression against every cell type's PC1 ---
    targets, names = [], []
    for c in range(pb.shape[1]):
        X = pb[:, c, :].astype(float)          # unsupervised, over ALL 516 donors, never the outcome
        X = X - X.mean(0)
        if not np.isfinite(X).all() or X.std() == 0:
            continue
        _u, _s, vt = np.linalg.svd(X, full_matrices=False)
        v = vt[0] * (1.0 if vt[0].mean() >= 0 else -1.0)
        targets.append((X @ v)[[pos[i] for i in ids]])
        names.append(CELL_TYPE_ORDER[c] if c < len(CELL_TYPE_ORDER) else f"celltype_{c}")
    n_ct = len(targets)
    mg_idx = names.index(CELL_TYPE_ORDER[MICROGLIA])

    Y = np.column_stack(targets + [sex, age])

    splits = list(KFold(K, shuffle=True, random_state=SEED).split(mono_all))
    assert_no_information_scores_zero(Y[:, mg_idx], splits)

    prepped, ops = [], []
    for tr, te in splits:
        k = (raw[tr] >= MIN_TPM).mean(0) >= MIN_FRAC          # the filter refits on TRAIN rows only
        a, b = np.log2(raw[tr][:, k] + 1.0), np.log2(raw[te][:, k] + 1.0)
        mu, sd = a.mean(0), a.std(0)
        sd[sd == 0] = 1.0
        prepped.append(((a - mu) / sd, (b - mu) / sd))
        ops.append(alpha_ops(prepped[-1][0], prepped[-1][1], ALPHAS))
    votes = []
    for f, (tr, _te) in enumerate(splits):
        inner = inner_operators(prepped[f][0], SEED)
        if f == 0:      # the hoist is code motion, so prove it against the shared implementation
            if alpha_from(inner, Y[tr, 0]) != pick_alpha(prepped[0][0], Y[tr, 0], SEED):
                raise RuntimeError("hoisting the inner operators changed the chosen alpha; the "
                                   "inner split or the operators are not target-independent")
        votes.append(np.array([alpha_from(inner, Y[tr, t]) for t in range(Y.shape[1])]))
    votes = np.stack(votes)
    sel = np.array([np.bincount(votes[:, t], minlength=len(ALPHAS)).argmax()
                    for t in range(Y.shape[1])])

    def score(M: np.ndarray) -> np.ndarray:
        out = np.empty(M.shape[1])
        for t in range(M.shape[1]):
            pred = np.empty(n)
            for (tr, te), Hs in zip(splits, ops):
                pred[te] = apply_op(Hs[sel[t]], M[tr, t])
            out[t] = fold_scored_r(pred, M[:, t], splits)[0]
        return out

    obsB = score(Y)
    ct_r, r_sex, r_age = obsB[:n_ct], float(obsB[n_ct]), float(obsB[n_ct + 1])
    order = np.argsort(-np.abs(ct_r))
    mg_rank = 1 + int(np.where(order == mg_idx)[0][0])
    print(f"\nARM B  monocyte transcriptome -> each cell type's PC1, {n_ct} cell types, {n} donors")
    print(f"  POSITIVE CONTROLS  sex {r_sex:+.4f}   age {r_age:+.4f}")
    print(f"  MICROGLIA {ct_r[mg_idx]:+.4f}, rank {mg_rank} of {n_ct} by absolute value")
    for i in order[:6]:
        print(f"    {names[i]:34s} {ct_r[i]:+.4f}")

    rng = np.random.default_rng(SEED)
    null_max = np.empty(N_PERM)
    null_single = np.empty((N_PERM, n_ct))
    for i in range(N_PERM):
        p = rng.permutation(n)
        null_single[i] = np.abs(score(Y[p][:, :n_ct]))
        null_max[i] = null_single[i].max()
    obs_max = float(np.max(np.abs(ct_r)))
    p_max = p_add_one(null_max, obs_max)
    p95 = float(np.percentile(null_single, 95))
    p_mg = p_add_one(null_single[:, mg_idx], abs(ct_r[mg_idx]))
    above = int((np.abs(ct_r) > p95).sum())
    print(f"  max abs r {obs_max:.4f} vs null-of-the-max {null_max.mean():.4f} "
          f"+/- {null_max.std():.4f}, p {p_max:.4f}")
    print(f"  microglia alone against its own null: p {p_mg:.4f}")
    print(f"  single-cell-type null p95 {p95:.4f}; {above} of {n_ct} exceed it, "
          f"{0.05*n_ct:.1f} expected by chance")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether a donor's circulating monocyte transcriptome tracks their own brain "
                    "microglia, which is the substrate question EXP-327's dissociation leaves open.",
        "n_donors": n,
        "donor_set": f"the {len(arm_all)} donors carrying both a monocyte library and a brain "
                     f"tensor, restricted to the {n} on batch B; read length acts directly on the "
                     f"predictor here and {n_a} batch-A donors cannot support a stratum",
        "detectable_r_80pct": round(detectable_r(n), 4),
        "genes": {"monocyte_retained": int(mono_all.shape[1]),
                  "shared_with_the_brain_panel": len(mono_cols),
                  "also_nonzero_in_a_quarter_of_microglia": int(expressed.sum())},
        "arm_a_donor_identity": {
            "statistic": "mean diagonal minus mean off-diagonal of the donor-by-donor correlation "
                         "across genes, both sides z-scored per gene across donors first",
            "chance_top1": round(1 / n, 4),
            "why_three_stages": "sex and age are carried by both tissues, so a gap built from them "
                                "is a statement about demographics rather than myeloid biology; the "
                                "technical stage adds microglial nuclei count and monocyte "
                                "sequencing depth, the two measurement-side quantities that could "
                                "couple the sides through library quality",
            "stages": arm_a,
            "all_141_donors_with_batch_conditioned_on": both,
            "specificity_gap_per_cell_type": {
                "adjustment": "demographics and technical removed from both sides",
                "two_gene_sets_because": "the primary set was chosen by microglial expression and "
                                         "therefore favours microglia; the sensitivity drops that "
                                         "filter and keeps every shared gene",
                "multiplicity": "the distribution of the MAXIMUM gap across the 31 cell types",
                **specificity},
            "what_the_brain_reference_bounds": "oligodendrocyte against microglia, two cell types "
                                               "from ONE nuclei preparation, so it shares "
                                               "donor-level depth and composition and is an UPPER "
                                               "BOUND on what the instrument can see rather than a "
                                               "matched comparison",
            "microglial_coverage": {
                "median_nuclei": float(np.median(mg_cells)),
                "range": [float(mg_cells.min()), float(mg_cells.max())],
                "spearman_with_a_donors_own_raw_match": round(r_cov, 4),
                "above_median_only": {"n": int(hi.sum()),
                                      **{k: round(v, 4) for k, v in obs_hi.items()}}},
        },
        "arm_b_predictive": {
            "target_per_cell_type": "first principal component of that cell type's 4,785-gene "
                                    "pseudobulk, computed unsupervised over all 516 donors, sign "
                                    "fixed so the mean loading is positive",
            "positive_controls": {"sex": round(r_sex, 4), "age": round(r_age, 4)},
            "microglia": {"r": round(float(ct_r[mg_idx]), 4), "rank_of_31": mg_rank,
                          "p_against_its_own_null": round(p_mg, 4)},
            "per_cell_type_r": {names[i]: round(float(ct_r[i]), 4) for i in order},
            "family_wise": {"statistic": "maximum abs r across cell types",
                            "observed": round(obs_max, 4),
                            "null_mean": round(float(null_max.mean()), 4),
                            "null_sd": round(float(null_max.std()), 4),
                            "p": round(p_max, 4), "n_perm": N_PERM},
            "single_cell_type_null": {"p95": round(p95, 4), "n_observed_above": above,
                                      "expected_by_chance": round(0.05 * n_ct, 1)},
            "why_the_specificity_control": "if monocyte expression predicts microglia no better "
                                           "than it predicts oligodendrocyte or astrocyte, the "
                                           "signal is a donor-level covariate and not myeloid "
                                           "convergence; microglia's RANK is the reportable part",
        },
        "scoring": "within fold, aggregated by Fisher z, never pooled; alpha by majority vote "
                   "across the five folds; the gene filter and standardisation refit on training "
                   f"rows only; permutation p floor 1/{N_PERM + 1}",
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
