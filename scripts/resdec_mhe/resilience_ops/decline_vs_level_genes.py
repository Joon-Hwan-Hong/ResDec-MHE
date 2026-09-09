"""Do the GENES that carry DECLINE differ from the ones that carry LEVEL?

WHY THIS LAYER AND NOT THE CELL-TYPE ONE. Three comparisons ended unresolved in the same week and
none of them failed on the training draw. Decline-versus-level cell-type occlusion reached Spearman
+0.0971 against a retrain floor of +0.2971 with an interval spanning zero; the serum-conditioned arm
reached +0.1853 against +0.3415; every blood-defined versus model-defined pairing sat at or below its
own floor of +0.9023 to +0.9298. The binding constraint in all three is that a per-cell-type ordering
has SIXTEEN units present in the tissue, and two arbitrary splits of the same donors already order
those sixteen at about +0.90. There is nothing left for a target change to move. A per-gene ordering
inside one cell type has 4,785 units, so the same question is asked where the estimator can resolve it.

WHAT IS COMPARED. The per-(cell type, gene) attribution magnitude each arm's Integrated Gradients run
produces, mean over that arm's own donors of the absolute per-donor attribution. That is the estimand
the deployed summaries already report as ``mean_abs_attribution``, and this file reproduces a stored
value from each summary before using any of it.

THE COHORTS ARE NESTED AND THAT IS THE MEASUREMENT. The level arm scores 516 donors, the decline arm
the 468 with at least three dated visits, and the 468 are a strict subset of the 516. The primary
reading is each arm's ordering within its own cohort. Because the nesting is exact, a matched-donor
reading costs nothing but a row index, so it is reported beside the primary one rather than argued
about.

THE FLOOR IS THE POINT OF THE EXERCISE, AND AT THIS LAYER THERE ARE TWO OF THEM.

  ``gene_axis`` permutes the gene axis inside every (donor, cell type) row. Gene identity is
  destroyed; the row's value multiset is not. It is the control for "the model imposes this ordering
  whatever the genes are".

  ``marginal_matched`` redraws the input independently with every (cell type, gene) feature's mean and
  variance preserved exactly. Gene identity SURVIVES in the marginal and every joint relationship is
  destroyed. At the gene layer this is the abundance-preserving control, the direct analogue of what
  ``gene_axis`` is at the cell-type layer, and it is therefore the binding floor here. This project has
  measured Spearman +0.9410 between attribution magnitude and expression on the deployed zero-baseline
  arm, so a per-gene ordering that the marginal reproduces is a restatement of expression.

AND THE SAME-PHENOTYPE CEILING IS MEASURED, NOT QUOTED. A floor says what agreement is free. It does
not say what agreement is ACHIEVABLE, and a cross-target number below the achievable one is only
readable beside it. Both arms are split into disjoint donor halves and re-scored, which gives the
agreement the same target reaches across an independent donor sample at half n. The matched contrast
then holds n and donor disjointness fixed and moves only the target: decline on half one against level
on half two, against decline on half one against decline on half two.

WHAT IT FOUND, IN TWO LAYERS THAT ANSWER DIFFERENTLY.

**The raw magnitude ordering is floor-reproduced, harder than the cell-type layer ever was.** The two
arms agree at Spearman +0.9734 over 4,785 genes, median across the 16 present cell types. Each arm
agrees with its OWN marginal-matched floor at +0.9980 and +0.9985, ABOVE the cross-arm number in 16 of
16 cell types, and the floor reproduces 92 to 100 of each arm's top 100 genes. Nothing about the
target can be read off this layer: the ordering is the expression marginal, which is what the +0.9410
coupling between attribution magnitude and expression already said.

**The floor-residual layer resolves it.** Removing each arm's own floor on ranks leaves 0.1 to 2.1
percent of the rank variance, and that remainder is reproducible: across DISJOINT donor halves at 234
a side the same target agrees with itself at +0.5295 (decline) and +0.4186 (level), while the two
targets agree at +0.3173. Changing the target costs -0.1567, negative in 20 of 20 splits. Divided by
the geometric mean of the two reliabilities, the two targets hold **0.6771 of the reproducible
per-gene residual in common**, so about a third of it is specific to one target. The negative control
passes: with the OTHER arm's floor removed instead of its own, the same target agrees with itself at
-0.1575 and +0.0107, so the agreement is not something subtracting a floor produces on its own.

**Read the disjoint-donor figures, not the full-cohort ones.** The 468 donors the decline arm scores
are 468 of the level arm's 516, and the cross-arm residual agreement is +0.2077 higher on shared
donors than on disjoint ones. The full-cohort +0.5719 carries that; the split figures do not.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/decline_vs_level_genes.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from src.data.constants import CELL_TYPE_ORDER  # noqa: E402
from src.utils.cell_types import pad_cell_type_names  # noqa: E402
from src.utils.gene_names import load_gene_names  # noqa: E402

_LEVEL_DIR = _ROOT / "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap"
_DECLINE_DIR = (_ROOT / "outputs/canonical/cogn_residual/panel_slope_cogn_global"
                / "interpretability/gradient_trio")
PRESENT_ROSTER_SOURCE = _ROOT / "outputs/canonical/interpretability/loco_present_roster_power.json"
PRECOMPUTED = _ROOT / "data/precomputed"
OUT = _ROOT / "outputs/canonical/decline_vs_level_genes.json"

NPZ = "composite_attributions.npz"
SUMMARY = "composite_attribution_summary.json"
N_BOOT = 1000
N_SPLIT = 20
TOP_K = 100
# Measured on the deployed zero-baseline level arm by scripts/audit/attribution_coupling_measured.py,
# stored in that run's own attribution_coupling_measured.json. Carried here because a per-gene
# agreement that the marginal-matched floor reproduces is a restatement of this number.
ABUNDANCE_COUPLING_ZERO_BASELINE = 0.9410


def seeded(label: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big"))


def present_cell_types(ct_names: list[str]) -> list[str]:
    """The cell types with at least one cell in the median donor, from the project's measurement."""
    if not PRESENT_ROSTER_SOURCE.exists():
        raise FileNotFoundError(
            f"{PRESENT_ROSTER_SOURCE} is missing; without it the 31-slot roster cannot be separated "
            f"from the 16 present cell types, and every agreement over the 31 is inflated by the 15 "
            f"whose median donor has zero cells")
    doc = json.loads(PRESENT_ROSTER_SOURCE.read_text())
    absent = set(doc["median_zero_cell_types"])
    missing = absent - set(ct_names)
    if missing:
        raise RuntimeError(
            f"the roster names {sorted(missing)} which the attribution cell-type axis does not "
            f"carry; the two orders have drifted and every row index would be wrong")
    return [c for c in ct_names if c not in absent]


def load_arm(run_dir: Path, label: str) -> tuple[np.ndarray, list[str]]:
    """Per-donor |attribution| ``[n_donors, n_cell_types, n_genes]`` and the donor ids.

    Absolute value is taken here, once, because every score below is a mean of it over some donor
    subset. The npz holds the SIGNED per-donor attribution: on ROSMAP the folds partition the cohort,
    so each donor has exactly one row and no cross-fold collapse has happened yet.
    """
    path = run_dir / NPZ
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; the {label} arm's attribution run has not been "
                                f"written to this location")
    t0 = time.time()
    with np.load(path, allow_pickle=True) as z:
        attr = np.abs(z["attributions"])
        sids = [str(s) for s in z["subject_ids"]]
    print(f"  loaded {label:26s} {attr.shape}  {time.time() - t0:5.1f}s", flush=True)
    if len(set(sids)) != len(sids):
        raise RuntimeError(f"{path} repeats a donor id; a mean over donors would double-count one")
    return attr, sids


def check_stamps(run_dir: Path, expected_shuffle: str, n_donors: int, label: str) -> None:
    """The run at ``run_dir`` is the arm this file believes it is.

    A floor directory holding the observed run's array would agree with the observed vector at 1.0
    and be read as a floor that reproduces everything. The stamps say which arm produced the file, so
    they are checked rather than the directory name, which is only a naming convention.
    """
    doc = json.loads((run_dir / SUMMARY).read_text())
    got = doc.get("input_shuffle")
    if got != expected_shuffle:
        raise RuntimeError(f"{label}: {run_dir} is stamped input_shuffle={got!r}, not "
                           f"{expected_shuffle!r}; the directory name and the artifact disagree")
    if int(doc["n_subjects"]) != n_donors:
        raise RuntimeError(f"{label}: {run_dir} summarises {doc['n_subjects']} donors while its npz "
                           f"carries {n_donors}")
    if doc.get("estimand") != "signed_mean_then_abs":
        raise RuntimeError(f"{label}: {run_dir} carries estimand {doc.get('estimand')!r}; every "
                           f"vector compared here must come off the same collapse")


def score(attr: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """``[n_cell_types, n_genes]`` mean over donors of |attribution|, optionally over a subset."""
    if rows is None:
        return attr.mean(axis=0)
    return attr[rows].mean(axis=0)


def check_reproduces_summary(run_dir: Path, s: np.ndarray, ct_names: list[str],
                             gene_names: list[str], label: str) -> dict:
    """Reproduce a value the stored summary already carries, before trusting the recomputation.

    The summary's ``top_genes_per_cell_type`` holds ``mean_abs_attribution`` per (cell type, gene).
    That is the same estimand as ``score`` above, so it must match to float32 round-trip. Checking a
    STORED value first is the only thing that distinguishes a correct reduction from a plausible one.
    """
    doc = json.loads((run_dir / SUMMARY).read_text())
    gidx = {g: i for i, g in enumerate(gene_names)}
    cidx = {c: i for i, c in enumerate(ct_names)}
    worst, n_checked = 0.0, 0
    for ct, genes in doc["top_genes_per_cell_type"].items():
        if ct not in cidx:
            continue
        for entry in genes[:5]:
            if entry["gene"] not in gidx:
                continue
            got = float(s[cidx[ct], gidx[entry["gene"]]])
            worst = max(worst, abs(got - float(entry["mean_abs_attribution"])))
            n_checked += 1
    if n_checked < 50:
        raise RuntimeError(f"{label}: only {n_checked} stored values were checkable; the gene or "
                           f"cell-type name axes do not line up with the summary")
    # float32 accumulation over hundreds of donors; the stored value came off the same accumulation
    # in the same order, so this is a round-trip and not a reassociation.
    if worst > 1e-9:
        raise RuntimeError(f"{label}: recomputed mean_abs_attribution differs from the stored "
                           f"summary by {worst:.3g}; the estimand this file computes is not the one "
                           f"the artifact reports")
    return {"n_stored_values_checked": n_checked, "max_abs_difference": float(worst)}


def rank_matrix(v: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Ranks of ``v`` under every bootstrap gene resample. ``idx`` is ``[n_draws, n_genes]``.

    Re-ranked per draw rather than resampling precomputed ranks: a resample repeats genes, which
    creates ties the original ranking does not have, and reusing the full-sample ranks would compute
    a different statistic while wearing the name of a bootstrap.
    """
    return stats.rankdata(v[idx], axis=1)


def rowwise_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of each row of ``a`` with the matching row of ``b``."""
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    num = (ac * bc).sum(axis=1)
    den = np.sqrt((ac * ac).sum(axis=1) * (bc * bc).sum(axis=1))
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def ci95(x: np.ndarray) -> list[float]:
    good = x[np.isfinite(x)]
    if good.size < 100:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(good, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def rank_residual(v: np.ndarray, z: np.ndarray) -> np.ndarray:
    """``rank(v)`` with its least-squares fit on ``rank(z)`` removed.

    ``structural_floor``'s own definition of what an attribution run measures is ``observed - floor``:
    the floor is what the frozen model imposes whatever the input carries, and the remainder is the
    input-driven part. On a RANK scale that subtraction is this residual, and it is the estimand to
    use once a floor reproduces the raw ordering, because a correlation between two quantities their
    controls already reproduce is a correlation between the two controls.
    """
    rv = stats.rankdata(v)
    rz = stats.rankdata(z)
    rv = rv - rv.mean()
    rz = rz - rz.mean()
    denom = float((rz * rz).sum())
    if denom <= 0:
        return rv
    return rv - (float((rv * rz).sum()) / denom) * rz


def rowwise_rank_residual(ranks_v: np.ndarray, ranks_z: np.ndarray) -> np.ndarray:
    """:func:`rank_residual` for a whole stack of bootstrap draws at once."""
    rv = ranks_v - ranks_v.mean(axis=1, keepdims=True)
    rz = ranks_z - ranks_z.mean(axis=1, keepdims=True)
    denom = (rz * rz).sum(axis=1, keepdims=True)
    beta = np.divide((rv * rz).sum(axis=1, keepdims=True), denom,
                     out=np.zeros_like(denom), where=denom > 0)
    return rv - beta * rz


def topk_overlap(x: np.ndarray, y: np.ndarray, k: int) -> dict:
    """Overlap of the two orderings' top ``k`` genes, against the hypergeometric expectation."""
    n = x.size
    tx = set(np.argsort(-x, kind="stable")[:k].tolist())
    ty = set(np.argsort(-y, kind="stable")[:k].tolist())
    o = len(tx & ty)
    return {"k": k, "n_genes": n, "overlap": o, "chance": round(k * k / n, 3),
            "p_at_least": round(float(stats.hypergeom(n, k, k).sf(o - 1)), 6)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level-dir", type=Path, default=_LEVEL_DIR,
                    help="the level arm's gradient-trio directory, holding captum_ig and its two "
                         "structural-floor siblings")
    ap.add_argument("--decline-dir", type=Path, default=_DECLINE_DIR)
    ap.add_argument("--precomputed", type=Path, default=PRECOMPUTED)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-splits", type=int, default=N_SPLIT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    print("reading attribution runs", flush=True)
    dec_attr, dec_sids = load_arm(args.decline_dir / "captum_ig", "decline observed")
    lev_attr, lev_sids = load_arm(args.level_dir / "captum_ig", "level observed")
    n_ct, n_genes = dec_attr.shape[1], dec_attr.shape[2]
    if lev_attr.shape[1:] != dec_attr.shape[1:]:
        raise RuntimeError(f"the two arms carry different feature shapes, {dec_attr.shape[1:]} and "
                           f"{lev_attr.shape[1:]}; no gene index means the same thing in both")

    ct_names = pad_cell_type_names(CELL_TYPE_ORDER, n_ct)
    gene_names, real_names = load_gene_names(args.precomputed, n_genes)
    if not real_names:
        raise RuntimeError(f"{args.precomputed} yielded placeholder gene names; a per-gene result "
                           f"read off placeholders names nothing")
    present = present_cell_types(ct_names)
    cpos = {c: i for i, c in enumerate(ct_names)}

    dec_pos = {s: i for i, s in enumerate(dec_sids)}
    shared = [s for s in lev_sids if s in dec_pos]
    lev_rows_shared = np.array([i for i, s in enumerate(lev_sids) if s in dec_pos])
    dec_rows_shared = np.array([dec_pos[s] for s in shared])

    s_dec = score(dec_attr)
    s_lev = score(lev_attr)
    s_lev_matched = score(lev_attr, lev_rows_shared)
    checks = {
        "decline": check_reproduces_summary(args.decline_dir / "captum_ig", s_dec, ct_names,
                                            gene_names, "decline"),
        "level": check_reproduces_summary(args.level_dir / "captum_ig", s_lev, ct_names,
                                          gene_names, "level"),
    }
    print(f"  self-check: recomputed estimand matches the stored summaries "
          f"({checks['decline']['n_stored_values_checked']} and "
          f"{checks['level']['n_stored_values_checked']} values)", flush=True)

    check_stamps(args.decline_dir / "captum_ig", "none", int(dec_attr.shape[0]), "decline observed")
    check_stamps(args.level_dir / "captum_ig", "none", int(lev_attr.shape[0]), "level observed")
    floors: dict[str, np.ndarray] = {}
    observed = {"decline": s_dec, "level": s_lev}
    for arm, run_dir in (("decline", args.decline_dir), ("level", args.level_dir)):
        for kind in ("gene_axis", "marginal_matched"):
            f_dir = run_dir / f"captum_ig_shuffle_{kind}"
            f_attr, _ = load_arm(f_dir, f"{arm} {kind} floor")
            if f_attr.shape[1:] != dec_attr.shape[1:]:
                raise RuntimeError(f"{arm} {kind} floor has feature shape {f_attr.shape[1:]}, not "
                                   f"{dec_attr.shape[1:]}")
            check_stamps(f_dir, kind, int(f_attr.shape[0]), f"{arm} {kind} floor")
            floors[f"{arm}_{kind}"] = score(f_attr)
            if np.array_equal(floors[f"{arm}_{kind}"], observed[arm]):
                raise RuntimeError(f"{f_dir} reduces to the {arm} arm's OBSERVED vector exactly; it "
                                   f"is a copy of the observed run, not a floor")
            del f_attr

    vectors = {
        "decline": s_dec,
        "level": s_lev,
        "level_matched_donors": s_lev_matched,
        "decline_floor_gene_axis": floors["decline_gene_axis"],
        "decline_floor_marginal": floors["decline_marginal_matched"],
        "level_floor_gene_axis": floors["level_gene_axis"],
        "level_floor_marginal": floors["level_marginal_matched"],
    }
    # Every pair scored per cell type. The first block is the question and its matched-donor twin,
    # the second is each arm's agreement with its OWN floor (the EXP-283 instrument at this layer),
    # the third puts one arm's floor opposite the other arm's observed vector so the cross-arm
    # statistic has a control with the same pair structure it has.
    pairs = [
        ("decline_vs_level", "decline", "level"),
        ("decline_vs_level_matched_donors", "decline", "level_matched_donors"),
        ("decline_vs_own_gene_axis_floor", "decline", "decline_floor_gene_axis"),
        ("decline_vs_own_marginal_floor", "decline", "decline_floor_marginal"),
        ("level_vs_own_gene_axis_floor", "level", "level_floor_gene_axis"),
        ("level_vs_own_marginal_floor", "level", "level_floor_marginal"),
        ("decline_vs_level_marginal_floor", "decline", "level_floor_marginal"),
        ("level_vs_decline_marginal_floor", "level", "decline_floor_marginal"),
    ]
    # The reportable claim is a DIFFERENCE, so both correlations move together on every resample.
    deltas = [
        ("cross_minus_decline_marginal_floor", "decline_vs_level", "decline_vs_own_marginal_floor"),
        ("cross_minus_level_marginal_floor", "decline_vs_level", "level_vs_own_marginal_floor"),
        ("cross_minus_crossarm_marginal_floor", "decline_vs_level",
         "decline_vs_level_marginal_floor"),
        ("cross_minus_decline_gene_axis_floor", "decline_vs_level",
         "decline_vs_own_gene_axis_floor"),
        ("cross_minus_level_gene_axis_floor", "decline_vs_level", "level_vs_own_gene_axis_floor"),
    ]

    # The floor-residual estimand: each arm's gene ordering with its OWN marginal-matched floor
    # regressed out on ranks, then the two residuals correlated. Read the pair list as
    # (name, arm vector, that arm's floor) on each side.
    residual_pairs = [
        ("residual_decline_vs_level",
         ("decline", "decline_floor_marginal"), ("level", "level_floor_marginal")),
        ("residual_decline_vs_level_matched_donors",
         ("decline", "decline_floor_marginal"), ("level_matched_donors", "level_floor_marginal")),
        ("residual_decline_vs_level_gene_axis_floors",
         ("decline", "decline_floor_gene_axis"), ("level", "level_floor_gene_axis")),
        # NEGATIVE CONTROL: the decline arm's observed vector with the LEVEL arm's floor removed. It
        # is a misspecified residual, because the quantity each arm's floor defines is that arm's
        # own input-driven part, and it is here so that "subtracting a floor makes any two vectors
        # agree" can be ruled out rather than assumed away.
        ("residual_decline_foreign_floor_vs_level",
         ("decline", "level_floor_marginal"), ("level", "level_floor_marginal")),
    ]

    rng = seeded("gene-bootstrap")
    idx = rng.integers(0, n_genes, size=(args.n_boot, n_genes))
    per_ct: list[dict] = []
    boot_rho = {name: np.zeros((len(present), args.n_boot)) for name, _, _ in pairs}
    boot_resid = {name: np.zeros((len(present), args.n_boot)) for name, _, _ in residual_pairs}
    # Accumulators for the pooled statistic that centres WITHIN cell type before pooling. Pooling raw
    # values across cell types whose attribution centres differ manufactures agreement out of the
    # between-cell-type ordering, which both arms share for reasons that are not the target.
    pooled_acc = {name: {"xy": np.zeros(args.n_boot), "xx": np.zeros(args.n_boot),
                         "yy": np.zeros(args.n_boot)} for name, _, _ in pairs}
    pooled_point = {name: {"xy": 0.0, "xx": 0.0, "yy": 0.0} for name, _, _ in pairs}

    print(f"\nper-cell-type agreement over {n_genes} genes, {args.n_boot} gene bootstrap draws",
          flush=True)
    for ci, ct in enumerate(present):
        c = cpos[ct]
        col = {k: np.asarray(v[c], dtype=np.float64) for k, v in vectors.items()}
        ranks = {k: rank_matrix(v, idx) for k, v in col.items()}
        full_ranks = {k: stats.rankdata(v) for k, v in col.items()}
        row = {"cell_type": ct,
               "n_genes": n_genes,
               "n_genes_zero_in_decline": int((col["decline"] == 0).sum()),
               "n_genes_zero_in_level": int((col["level"] == 0).sum())}
        for name, a, b in pairs:
            rho = float(stats.spearmanr(col[a], col[b]).statistic)
            draws = rowwise_r(ranks[a], ranks[b])
            boot_rho[name][ci] = draws
            row[name] = {"spearman": round(rho, 4), "ci95": ci95(draws)}
            ra = full_ranks[a] - full_ranks[a].mean()
            rb = full_ranks[b] - full_ranks[b].mean()
            pooled_point[name]["xy"] += float((ra * rb).sum())
            pooled_point[name]["xx"] += float((ra * ra).sum())
            pooled_point[name]["yy"] += float((rb * rb).sum())
            ba = ranks[a] - ranks[a].mean(axis=1, keepdims=True)
            bb = ranks[b] - ranks[b].mean(axis=1, keepdims=True)
            pooled_acc[name]["xy"] += (ba * bb).sum(axis=1)
            pooled_acc[name]["xx"] += (ba * ba).sum(axis=1)
            pooled_acc[name]["yy"] += (bb * bb).sum(axis=1)
        for name, (xa, xz), (ya, yz) in residual_pairs:
            point = float(np.corrcoef(rank_residual(col[xa], col[xz]),
                                      rank_residual(col[ya], col[yz]))[0, 1])
            draws = rowwise_r(rowwise_rank_residual(ranks[xa], ranks[xz]),
                              rowwise_rank_residual(ranks[ya], ranks[yz]))
            boot_resid[name][ci] = draws
            row[name] = {"correlation": round(point, 4), "ci95": ci95(draws)}
        # How much of each arm's gene ordering is LEFT once its own marginal floor is removed. A
        # residual agreement is only as interesting as the share of the ordering it is computed on.
        row["rank_variance_left_after_marginal_floor"] = {
            "decline": round(1.0 - row["decline_vs_own_marginal_floor"]["spearman"] ** 2, 5),
            "level": round(1.0 - row["level_vs_own_marginal_floor"]["spearman"] ** 2, 5),
        }
        # How much the two arms' marginal-matched floors differ from each other. A cross-arm residual
        # taken against two different floors carries this difference; the shared-floor variant above
        # does not, and the gap between the two says how much it mattered.
        row["floor_vs_floor_marginal"] = round(float(stats.spearmanr(
            col["decline_floor_marginal"], col["level_floor_marginal"]).statistic), 4)
        row["top100_overlap_decline_vs_level"] = topk_overlap(col["decline"], col["level"], TOP_K)
        row["top100_overlap_decline_vs_own_marginal_floor"] = topk_overlap(
            col["decline"], col["decline_floor_marginal"], TOP_K)
        per_ct.append(row)
        print(f"  {ct[:38]:<40s} cross {row['decline_vs_level']['spearman']:+.4f}"
              f"  own-marginal floors {row['decline_vs_own_marginal_floor']['spearman']:+.4f}"
              f" / {row['level_vs_own_marginal_floor']['spearman']:+.4f}", flush=True)
        del ranks

    def pooled(name: str) -> dict:
        p = pooled_point[name]
        pt = p["xy"] / np.sqrt(p["xx"] * p["yy"])
        a = pooled_acc[name]
        dr = a["xy"] / np.sqrt(a["xx"] * a["yy"])
        return {"spearman_within_ct_centred": round(float(pt), 4), "ci95": ci95(dr),
                "n_pairs": len(present) * n_genes}

    # Pooled WITHOUT centring, point estimate only and labelled: it is the number a reader would
    # compute by default and it is inflated by the between-cell-type ordering the two arms share.
    pooled_raw = {}
    for name, a, b in pairs:
        xa = np.concatenate([vectors[a][cpos[c]] for c in present])
        xb = np.concatenate([vectors[b][cpos[c]] for c in present])
        pooled_raw[name] = round(float(stats.spearmanr(xa, xb).statistic), 4)

    across_ct_residual = {}
    for name, _, _ in residual_pairs:
        med_draw = np.median(boot_resid[name], axis=0)
        vals = np.array([r[name]["correlation"] for r in per_ct])
        across_ct_residual[name] = {
            "median_over_present_cell_types": round(float(np.median(vals)), 4),
            "ci95_of_median": ci95(med_draw),
            "min": round(float(vals.min()), 4), "max": round(float(vals.max()), 4),
            "n_cell_types_positive": int((vals > 0).sum()),
            "n_cell_types": len(present),
        }

    across_ct = {}
    for name, _, _ in pairs:
        med_draw = np.median(boot_rho[name], axis=0)
        vals = np.array([r[name]["spearman"] for r in per_ct])
        across_ct[name] = {
            "median_over_present_cell_types": round(float(np.median(vals)), 4),
            "ci95_of_median": ci95(med_draw),
            "min": round(float(vals.min()), 4), "max": round(float(vals.max()), 4),
            "n_cell_types_positive": int((vals > 0).sum()),
            "pooled_within_ct_centred": pooled(name),
            "pooled_uncentred_inflated": pooled_raw[name],
        }

    delta_rows = {}
    for name, arm_key, floor_key in deltas:
        arm_vals = np.array([r[arm_key]["spearman"] for r in per_ct])
        floor_vals = np.array([r[floor_key]["spearman"] for r in per_ct])
        d = arm_vals - floor_vals
        med_draw = np.median(boot_rho[arm_key] - boot_rho[floor_key], axis=0)
        delta_rows[name] = {
            "what": f"{arm_key} MINUS {floor_key}, per cell type",
            "median_over_present_cell_types": round(float(np.median(d)), 4),
            "ci95_of_median": ci95(med_draw),
            "n_cell_types_positive": int((d > 0).sum()),
            "n_cell_types": len(present),
            "min": round(float(d.min()), 4), "max": round(float(d.max()), 4),
            "per_cell_type": {r["cell_type"]: round(float(v), 4) for r, v in zip(per_ct, d)},
        }

    # THE SAME-PHENOTYPE CEILING, held at the same n and the same donor disjointness as the question.
    # Split the 468 donors both arms carry into halves. Within-arm across halves is what the SAME
    # target reaches on an independent donor sample; decline-half-one against level-half-two moves
    # only the target. Both are scored at n=234 a side, so they are directly comparable to each other
    # and BOTH are noisier than the full-cohort cross statistic above.
    split_rng = seeded("donor-split")
    n_shared = len(shared)
    half = n_shared // 2
    split_stats = {k: [] for k in ("decline_across_halves", "level_across_halves",
                                   "decline_vs_level_across_halves",
                                   "decline_vs_level_same_half",
                                   "residual_decline_across_halves",
                                   "residual_level_across_halves",
                                   "residual_decline_vs_level_across_halves",
                                   "residual_decline_vs_level_same_half",
                                   "floor_swap_decline_across_halves",
                                   "floor_swap_level_across_halves")}
    fdm, flm = floors["decline_marginal_matched"], floors["level_marginal_matched"]
    for _ in range(args.n_splits):
        perm = split_rng.permutation(n_shared)
        h1, h2 = perm[:half], perm[half:2 * half]
        d1, d2 = score(dec_attr, dec_rows_shared[h1]), score(dec_attr, dec_rows_shared[h2])
        l1, l2 = score(lev_attr, lev_rows_shared[h1]), score(lev_attr, lev_rows_shared[h2])
        for key, xa, xb in (("decline_across_halves", d1, d2),
                            ("level_across_halves", l1, l2)):
            split_stats[key].append(float(np.median([
                stats.spearmanr(xa[cpos[c]], xb[cpos[c]]).statistic for c in present])))
        split_stats["decline_vs_level_across_halves"].append(float(np.median([
            np.mean([stats.spearmanr(d1[cpos[c]], l2[cpos[c]]).statistic,
                     stats.spearmanr(d2[cpos[c]], l1[cpos[c]]).statistic]) for c in present])))
        # The SAME contrast on the SAME donors. Its gap to the disjoint version above is how much of
        # a cross-arm agreement is shared donor sampling rather than shared target, and the
        # full-cohort headline shares 468 of the level arm's 516 donors, so it carries that gap.
        split_stats["decline_vs_level_same_half"].append(float(np.median([
            np.mean([stats.spearmanr(d1[cpos[c]], l1[cpos[c]]).statistic,
                     stats.spearmanr(d2[cpos[c]], l2[cpos[c]]).statistic]) for c in present])))
        # The same three readings on the floor-residual estimand. Each half's observed vector is
        # residualized against its arm's FULL-donor floor, so the halves differ in the observed term
        # only and the ceiling is not doubled by floor sampling noise.
        res = {"d1": {}, "d2": {}, "l1": {}, "l2": {}}
        sres = {"d1": {}, "d2": {}, "l1": {}, "l2": {}}
        for c in present:
            k = cpos[c]
            res["d1"][c] = rank_residual(d1[k], fdm[k])
            res["d2"][c] = rank_residual(d2[k], fdm[k])
            res["l1"][c] = rank_residual(l1[k], flm[k])
            res["l2"][c] = rank_residual(l2[k], flm[k])
            # The SAME arm residualized against the OTHER arm's floor. Pairing this against the
            # arm's own-floor residual on the OTHER donor half holds the target fixed and moves only
            # the floor, which is the term the cross-target contrast could otherwise be carrying.
            sres["d1"][c] = rank_residual(d1[k], flm[k])
            sres["d2"][c] = rank_residual(d2[k], flm[k])
            sres["l1"][c] = rank_residual(l1[k], fdm[k])
            sres["l2"][c] = rank_residual(l2[k], fdm[k])
        for key, a, b in (("residual_decline_across_halves", "d1", "d2"),
                          ("residual_level_across_halves", "l1", "l2")):
            split_stats[key].append(float(np.median([
                np.corrcoef(res[a][c], res[b][c])[0, 1] for c in present])))
        split_stats["residual_decline_vs_level_across_halves"].append(float(np.median([
            np.mean([np.corrcoef(res["d1"][c], res["l2"][c])[0, 1],
                     np.corrcoef(res["d2"][c], res["l1"][c])[0, 1]]) for c in present])))
        split_stats["residual_decline_vs_level_same_half"].append(float(np.median([
            np.mean([np.corrcoef(res["d1"][c], res["l1"][c])[0, 1],
                     np.corrcoef(res["d2"][c], res["l2"][c])[0, 1]]) for c in present])))
        for key, a, b in (("floor_swap_decline_across_halves", "d", "d"),
                          ("floor_swap_level_across_halves", "l", "l")):
            split_stats[key].append(float(np.median([
                np.mean([np.corrcoef(res[f"{a}1"][c], sres[f"{b}2"][c])[0, 1],
                         np.corrcoef(res[f"{a}2"][c], sres[f"{b}1"][c])[0, 1]])
                for c in present])))
    ceiling = {k: {"mean_over_splits": round(float(np.mean(v)), 4),
                   "range_over_splits": [round(float(np.min(v)), 4), round(float(np.max(v)), 4)],
                   "n_splits": args.n_splits, "n_donors_per_half": half}
               for k, v in split_stats.items()}
    gap = np.array(split_stats["decline_vs_level_across_halves"]) - 0.5 * (
        np.array(split_stats["decline_across_halves"]) + np.array(split_stats["level_across_halves"]))
    ceiling["target_change_cost_at_matched_n"] = {
        "what": "decline-half-one versus level-half-two MINUS the mean of the two same-target "
                "across-half agreements, paired on the same donor split",
        "mean_over_splits": round(float(gap.mean()), 4),
        "range_over_splits": [round(float(gap.min()), 4), round(float(gap.max()), 4)],
        "n_splits_negative": int((gap < 0).sum()),
    }
    rgap = np.array(split_stats["residual_decline_vs_level_across_halves"]) - 0.5 * (
        np.array(split_stats["residual_decline_across_halves"])
        + np.array(split_stats["residual_level_across_halves"]))
    ceiling["residual_target_change_cost_at_matched_n"] = {
        "what": "the same contrast on the floor-residual estimand",
        "mean_over_splits": round(float(rgap.mean()), 4),
        "range_over_splits": [round(float(rgap.min()), 4), round(float(rgap.max()), 4)],
        "n_splits_negative": int((rgap < 0).sum()),
    }
    # THE NEGATIVE CONTROL FOR THE RESIDUAL ESTIMAND. Each arm is paired with ITSELF on a disjoint
    # donor half, one side residualized against its own floor and the other against the other arm's.
    # The target is identical on both sides, so anything this reaches is agreement the act of
    # subtracting a floor produces on its own. It has to come out near zero for the cross-target
    # figure above to mean what it says.
    for arm in ("decline", "level"):
        swap = np.array(split_stats[f"floor_swap_{arm}_across_halves"])
        same = np.array(split_stats[f"residual_{arm}_across_halves"])
        ceiling[f"floor_swap_cost_{arm}"] = {
            "what": f"the {arm} arm against ITSELF on a disjoint donor half with the other arm's "
                    f"floor removed on one side, minus the same-floor version",
            "mean_over_splits": round(float((swap - same).mean()), 4),
            "range_over_splits": [round(float((swap - same).min()), 4),
                                  round(float((swap - same).max()), 4)],
            "n_splits_negative": int(((swap - same) < 0).sum()),
        }
    # THE EFFECT SIZE. A correlation between two noisy measurements is capped by how well each
    # reproduces itself, and the two arms' residuals reproduce at different rates (the decline arm's
    # cohort is smaller). Dividing by the geometric mean of the two reliabilities gives the share of
    # the REPRODUCIBLE per-gene residual the two targets hold in common, which is the quantity a
    # reader wants and which the raw difference above does not isolate.
    rel_d = np.array(split_stats["residual_decline_across_halves"])
    rel_l = np.array(split_stats["residual_level_across_halves"])
    cross_r = np.array(split_stats["residual_decline_vs_level_across_halves"])
    denom = np.sqrt(np.clip(rel_d * rel_l, 1e-12, None))
    share = cross_r / denom
    ceiling["shared_reproducible_residual_fraction"] = {
        "what": "the cross-target residual agreement divided by the geometric mean of the two "
                "arms' own across-half residual reliabilities, per donor split",
        "mean_over_splits": round(float(share.mean()), 4),
        "range_over_splits": [round(float(share.min()), 4), round(float(share.max()), 4)],
        "reading": "this share is held in common by the two targets; one minus it is the part of "
                   "the reproducible per-gene residual that is specific to one target",
    }
    ceiling["shared_donor_inflation"] = {
        "what": "the cross-arm agreement on the SAME donors minus the same agreement on DISJOINT "
                "donors; the full-cohort headline shares 468 of the level arm's 516 donors, so it "
                "carries this much shared sampling noise while the disjoint-split figures do not",
        "magnitude": round(float(np.mean(split_stats["decline_vs_level_same_half"])
                                 - np.mean(split_stats["decline_vs_level_across_halves"])), 4),
        "residual": round(float(np.mean(split_stats["residual_decline_vs_level_same_half"])
                                - np.mean(split_stats["residual_decline_vs_level_across_halves"])),
                          4),
    }

    report = {
        "question": "Do the GENES the decline prediction relies on differ from the ones the level "
                    "prediction relies on, asked where the estimator has 4,785 units per cell type "
                    "instead of the 16 present cell types that left three earlier comparisons "
                    "unresolved?",
        "estimand": "mean over an arm's own donors of the absolute per-donor Integrated-Gradients "
                    "attribution, per (cell type, gene); the quantity the deployed summaries report "
                    "as mean_abs_attribution",
        "self_check_against_stored_summaries": checks,
        "n": {
            "decline_donors": int(dec_attr.shape[0]),
            "level_donors": int(lev_attr.shape[0]),
            "donors_in_both": n_shared,
            "level_only_donors": int(lev_attr.shape[0]) - n_shared,
            "nesting": "the decline arm's donors are a strict subset of the level arm's",
            "cell_types_in_roster": n_ct,
            "cell_types_present": len(present),
            "genes_per_cell_type": n_genes,
            "units_in_the_primary_ordering": n_genes,
            "units_in_the_pooled_ordering": len(present) * n_genes,
        },
        "READ_THE_PRESENT_ROSTER": "the 31-slot roster is 16 cell types present in DLPFC plus 15 "
                                   "whose median donor carries zero cells; only the 16 are scored "
                                   "here",
        "READ_AGAINST_THE_FLOOR": "marginal_matched is the binding floor at the gene layer: it "
                                  "preserves every (cell type, gene) feature's mean and variance "
                                  "exactly and destroys every joint relationship, so it is the "
                                  "abundance-preserving control. gene_axis destroys gene identity "
                                  "inside each donor row and is the weaker control here. An "
                                  "agreement no larger than a floor reproduces is not evidence.",
        "READ_AGAINST_THE_CEILING": "a floor says what agreement is free, not what is achievable. "
                                    "The across-half figures say what the SAME target reaches on an "
                                    "independent donor sample at half n, and the matched contrast "
                                    "holds n and disjointness fixed while moving only the target.",
        "abundance_hazard": {
            "spearman_attribution_magnitude_vs_expression":
                ABUNDANCE_COUPLING_ZERO_BASELINE,
            "source": "the deployed zero-baseline level arm's own "
                      "attribution_coupling_measured.json",
            "why_it_is_here": "both arms rank genes by attribution MAGNITUDE at a zero Integrated-"
                              "Gradients baseline, and that ranking tracks expression at +0.94, so "
                              "a cross-arm agreement is only informative above what the "
                              "marginal-matched floor already reproduces",
        },
        "READ_THE_RESIDUAL_ESTIMAND": "if the marginal-matched floor reproduces the raw magnitude "
                                      "ordering, then a correlation between two arms' raw orderings "
                                      "is a correlation between their two floors. The residual "
                                      "estimand removes each arm's own floor on ranks first, which "
                                      "is structural_floor's own definition of the input-driven "
                                      "part, and rank_variance_left_after_marginal_floor says what "
                                      "share of each cell type's ordering that residual is.",
        "per_cell_type": per_ct,
        "across_present_cell_types": across_ct,
        "across_present_cell_types_residual_estimand": across_ct_residual,
        "differences_with_intervals": delta_rows,
        "same_phenotype_ceiling": ceiling,
        "sources": {
            "decline": str(args.decline_dir.relative_to(_ROOT)),
            "level": str(args.level_dir.relative_to(_ROOT)),
            "present_roster": str(PRESENT_ROSTER_SOURCE.relative_to(_ROOT)),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")

    print(f"\nacross the {len(present)} present cell types, median of the per-cell-type Spearman "
          f"over {n_genes} genes:")
    for name, _, _ in pairs:
        e = across_ct[name]
        print(f"  {name:36s} {e['median_over_present_cell_types']:+.4f} "
              f"CI [{e['ci95_of_median'][0]:+.4f}, {e['ci95_of_median'][1]:+.4f}]  "
              f"range [{e['min']:+.4f}, {e['max']:+.4f}]  "
              f"pooled(centred) {e['pooled_within_ct_centred']['spearman_within_ct_centred']:+.4f}")
    left = np.array([r["rank_variance_left_after_marginal_floor"]["decline"] for r in per_ct])
    print(f"\nthe marginal-matched floor leaves {100 * left.min():.2f} to {100 * left.max():.2f} "
          f"percent of the decline arm's rank variance; the residual estimand is computed on that:")
    for name, _, _ in residual_pairs:
        e = across_ct_residual[name]
        print(f"  {name:36s} {e['median_over_present_cell_types']:+.4f} "
              f"CI [{e['ci95_of_median'][0]:+.4f}, {e['ci95_of_median'][1]:+.4f}]  "
              f"range [{e['min']:+.4f}, {e['max']:+.4f}]  "
              f"{e['n_cell_types_positive']} of {e['n_cell_types']} positive")
    print("\nthe difference, resampled over genes so both correlations move together:")
    for name, e in delta_rows.items():
        print(f"  {name:36s} {e['median_over_present_cell_types']:+.4f} "
              f"CI [{e['ci95_of_median'][0]:+.4f}, {e['ci95_of_median'][1]:+.4f}]  "
              f"{e['n_cell_types_positive']} of {e['n_cell_types']} cell types positive")
    print(f"\nsame-phenotype ceiling, {args.n_splits} disjoint donor splits at "
          f"{half} donors a side:")
    for k in ("decline_across_halves", "level_across_halves", "decline_vs_level_across_halves",
              "decline_vs_level_same_half",
              "residual_decline_across_halves", "residual_level_across_halves",
              "residual_decline_vs_level_across_halves", "residual_decline_vs_level_same_half",
              "floor_swap_decline_across_halves", "floor_swap_level_across_halves"):
        e = ceiling[k]
        print(f"  {k:40s} {e['mean_over_splits']:+.4f} "
              f"range [{e['range_over_splits'][0]:+.4f}, {e['range_over_splits'][1]:+.4f}]")
    for k, tag in (("target_change_cost_at_matched_n", "cost of changing the target"),
                   ("residual_target_change_cost_at_matched_n",
                    "cost of changing the target, residual"),
                   ("floor_swap_cost_decline", "negative control, decline"),
                   ("floor_swap_cost_level", "negative control, level")):
        g = ceiling[k]
        print(f"  {tag:40s} {g['mean_over_splits']:+.4f} "
              f"range [{g['range_over_splits'][0]:+.4f}, {g['range_over_splits'][1]:+.4f}]  "
              f"{g['n_splits_negative']} of {args.n_splits} splits negative")
    si = ceiling["shared_donor_inflation"]
    print(f"  {'shared-donor inflation':40s} magnitude {si['magnitude']:+.4f}  "
          f"residual {si['residual']:+.4f}")
    sh = ceiling["shared_reproducible_residual_fraction"]
    print(f"  {'share of the reproducible residual':40s} {sh['mean_over_splits']:+.4f} "
          f"range [{sh['range_over_splits'][0]:+.4f}, {sh['range_over_splits'][1]:+.4f}] "
          f"held in common by the two targets")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
