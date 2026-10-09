"""Gene consensus restricted, per population, to the donors carrying that population.

QUESTION. The four moderation procedures read a donor with no nuclei of a population as an
all-zero pseudobulk row. In a population most donors lack, an association can then be carried
by presence against absence of the population. This driver reruns the four procedures and the
consensus with each population's donor set restricted to donors holding at least T nuclei of it.

HOW THE RESTRICTION ENTERS. Donors below T in a population have that population's pseudobulk
slice set to NaN. Every procedure's per-pair finite-value filter then drops them, so each pair is
fitted on its population's carriers with the helper's own n and conditioning guards, while the
global population index, and with it the per-pair seed, is unchanged. Nothing else changes:
``run_cohort_inference._run_one_method``, seed 42, mediation 1,000 bootstraps, inter-quantile
analytic SE, no donor covariates, consensus via ``run_moderation_only_consensus`` (NaN p -> 0.5,
RRA ranks over all pairs, Storey q over all pairs). Mediation runs with ``bca_ci=False`` and
``batched_bootstrap=True``, which leave ``p`` (the only field the consensus reads) unchanged.

STAGES.
  reproduce  The 21 displayed pairs on the UNRESTRICTED array with the fast mediation options
             must reproduce Table S3's four p columns. Exits non-zero otherwise.
  full       All four methods over all pairs for each threshold, then the four- and
             three-method consensus. Restartable: a finished method file is kept.
  compare    Restricted against primary: counts, overlap, displayed pairs, ordering.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit.meta_review_gene_covariates_20261008 import (  # noqa: E402
    COHORT_PARQUET,
    DISPLAY_GENES,
    DISPLAY_POPULATIONS,
    GENE_NAMES,
    MEDIATION_BOOTSTRAP,
    ORIGINAL_METHOD_DIR,
    PRECOMPUTED,
    QUANT_BOOTSTRAP,
    QUANT_MAX_ITER,
    REPRO_ATOL,
    REPRO_RTOL,
    S3,
    _array_sha256,
    _git_sha,
    _sha256,
)
from scripts.audit.moderation_abundance_floor import (  # noqa: E402
    CANONICAL_Q_THRESHOLD,
    CANONICAL_QUANT_SE,
    CANONICAL_SEED,
    CANONICAL_STABILITY_BOOTSTRAP,
)
from scripts.resdec_mhe.resilience_ops.run_cohort_inference import (  # noqa: E402
    _load_inputs,
    _run_one_method,
)
from scripts.resdec_mhe.resilience_ops.run_moderation_only_consensus import (  # noqa: E402
    _MODERATE_Q,
    MODERATION_METHODS,
    build_per_ct_localization,
    build_per_gene_consensus,
    load_moderation_p_matrix,
)
from src.analysis.cohort_inference import (  # noqa: E402
    formal_mediation,
    gcm_independence,
    interaction_term_de,
    quantile_regression,
)
from src.analysis.cohort_inference.consensus_aggregators import rra  # noqa: E402
from src.analysis.cohort_inference.fdr import storey_q_value  # noqa: E402
from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402

OUT = ROOT / "outputs/canonical/review_cycle_20261009/sampling/carriers"
THRESHOLDS = {"carriers_ge1": 1, "carriers_ge10": 10}
FAST_MEDIATION = {"bca_ci": False, "batched_bootstrap": True}
THREE_METHODS = ("gcm_independence", "formal_mediation", "interaction_term_de")
TENTH = 10  # the gene-support statistic: minus log10 of a population's tenth-smallest RRA p


def load_data(load_jobs: int) -> dict:
    pseudobulk, cohort_df, cts, genes = _load_inputs(
        cohort_parquet=COHORT_PARQUET, precomputed_dir=PRECOMPUTED,
        gene_names_npy=GENE_NAMES, n_jobs=load_jobs,
    )
    ids = cohort_df["ROSMAP_IndividualID"].astype(str).tolist()
    counts = load_pseudobulk_matrix(precomputed_dir=PRECOMPUTED, subject_ids=ids,
                                    field="cell_counts", n_jobs=load_jobs, log_every=0)
    if counts.shape != pseudobulk.shape[:2]:
        raise SystemExit(f"cell_counts {counts.shape} does not match {pseudobulk.shape[:2]}")
    return {"pseudobulk": pseudobulk, "cohort_df": cohort_df, "cts": cts, "genes": genes,
            "counts": counts, "ids": ids}


def restricted(pseudobulk: np.ndarray, counts: np.ndarray, threshold: int) -> np.ndarray:
    out = np.array(pseudobulk, dtype=np.float64, copy=True)
    out[counts < threshold] = np.nan  # (donor, population) -> whole gene slice
    return out


def carriers_table(data: dict) -> pd.DataFrame:
    c = data["counts"]
    return pd.DataFrame({
        "cell_type": data["cts"],
        "n_ge1": (c >= 1).sum(axis=0).astype(int),
        "n_ge10": (c >= 10).sum(axis=0).astype(int),
        "median_nuclei_all516": np.median(c, axis=0),
        "median_nuclei_carriers": [float(np.median(c[c[:, j] >= 1, j])) if (c[:, j] >= 1).any()
                                   else float("nan") for j in range(c.shape[1])],
    })


# --- reproduce ----------------------------------------------------------------------------


def _pair(method: str, data: dict, ct_idx: int, g_idx: int, pb: np.ndarray) -> dict:
    df = data["cohort_df"]
    common = {
        "ct_name": data["cts"][ct_idx], "gene_name": data["genes"][g_idx],
        "cogn": df["cogn_global"].to_numpy(dtype=np.float64),
        "path": df["gpath"].to_numpy(dtype=np.float64),
        "gene_vec": pb[:, ct_idx, g_idx], "covariates": None,
    }
    seed = CANONICAL_SEED + ct_idx * 7919 + g_idx
    if method == "gcm_independence":
        return dict(gcm_independence._process_one_pair(**common))
    if method == "formal_mediation":
        return dict(formal_mediation._process_one_pair(
            **common, n_bootstrap=MEDIATION_BOOTSTRAP, seed=seed, **FAST_MEDIATION))
    if method == "interaction_term_de":
        return dict(interaction_term_de._fit_one_pair(**common))
    if method == "quantile_regression":
        return dict(quantile_regression._process_one_pair(
            **common, n_bootstrap=QUANT_BOOTSTRAP, seed=seed,
            se_method=CANONICAL_QUANT_SE, max_iter=QUANT_MAX_ITER))
    raise ValueError(method)


def stage_reproduce(data: dict, out: Path) -> int:
    s3 = pd.read_csv(S3).set_index(["cell_type", "gene"])
    failures, rows, n_exact, n_cmp = [], [], 0, 0
    t_fast = 0.0
    for gene in DISPLAY_GENES:
        g = data["genes"].index(gene)
        for pop in DISPLAY_POPULATIONS:
            c = data["cts"].index(pop)
            for m in MODERATION_METHODS:
                t0 = time.time()
                got = float(_pair(m, data, c, g, data["pseudobulk"])["p"])
                if m == "formal_mediation":
                    t_fast += time.time() - t0
                got = 0.5 if np.isnan(got) else got
                want = float(s3.loc[(pop, gene), f"p_{m}"])
                n_cmp += 1
                n_exact += int(got == want)
                ok = bool(np.isclose(got, want, rtol=REPRO_RTOL, atol=REPRO_ATOL))
                rows.append({"gene": gene, "cell_type": pop, "method": m, "stored_p": want,
                             "recomputed_p": got, "ok": ok})
                if not ok:
                    failures.append(rows[-1])
    out.mkdir(parents=True, exist_ok=True)
    payload = {"stage": "reproduce", "git_sha": _git_sha(),
               "produced_at": datetime.now(tz=timezone.utc).isoformat(),
               "mediation_options": FAST_MEDIATION, "n_compared": n_cmp,
               "n_exactly_equal": n_exact, "rtol": REPRO_RTOL, "atol": REPRO_ATOL,
               "n_failures": len(failures), "failures": failures,
               "fast_mediation_sec_for_21_pairs": t_fast, "rows": rows,
               "comparison_source": str(S3.relative_to(ROOT))}
    (out / "reproduce_21_pairs.json").write_text(json.dumps(payload, indent=2))
    print(f"reproduce: {n_exact}/{n_cmp} exact, {len(failures)} failures, "
          f"fast mediation {t_fast:.1f}s for 21 pairs", flush=True)
    return 1 if failures else 0


# --- full ---------------------------------------------------------------------------------


def stage_full(data: dict, out: Path, arm: str, n_jobs: int) -> None:
    thr = THRESHOLDS[arm]
    pb = restricted(data["pseudobulk"], data["counts"], thr)
    arm_dir = out / arm
    for method in MODERATION_METHODS:
        csv_path = arm_dir / method / "per_ct_gene.csv"
        if csv_path.is_file():
            print(f"{arm}/{method}: present, skipping", flush=True)
            continue
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        overrides = FAST_MEDIATION if method == "formal_mediation" else None
        t0 = time.time()
        result, _per_ct, _rt = _run_one_method(
            method=method, pseudobulk=pb, cohort_df=data["cohort_df"],
            cell_type_names=data["cts"], gene_names=data["genes"],
            n_bootstrap=CANONICAL_STABILITY_BOOTSTRAP, q_threshold=CANONICAL_Q_THRESHOLD,
            n_jobs=n_jobs, seed=CANONICAL_SEED, quant_se_method=CANONICAL_QUANT_SE,
            helper_overrides=overrides,
        )
        main = result["main"]
        tmp = csv_path.with_suffix(".csv.tmp")
        main.to_csv(tmp, index=False)
        tmp.replace(csv_path)
        runtime = time.time() - t0
        (csv_path.parent / "provenance.json").write_text(json.dumps({
            "arm": arm, "threshold_nuclei": thr, "method": method, "runtime_sec": runtime,
            "n_jobs": n_jobs, "seed": CANONICAL_SEED,
            "stability_bootstrap": CANONICAL_STABILITY_BOOTSTRAP,
            "q_threshold": CANONICAL_Q_THRESHOLD, "quant_se_method": CANONICAL_QUANT_SE,
            "helper_overrides": overrides or {}, "n_rows": int(len(main)),
            "n_finite_p": int(np.isfinite(main["p"]).sum()),
            "restricted_pseudobulk_sha256": _array_sha256(pb),
            "git_sha": _git_sha(), "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        }, indent=2))
        print(f"{arm}/{method}: {runtime:.1f}s -> {csv_path}", flush=True)

    key_df, p_matrix, _sign, names = load_moderation_p_matrix(cohort_dir=arm_dir)
    cons = build_per_gene_consensus(key_df, p_matrix, names)
    cons["rra3_q_storey"] = storey_q_value(rra(cons[[f"p_{m}" for m in THREE_METHODS]]
                                               .to_numpy(dtype=np.float64)))
    cons.to_csv(out / f"per_gene_consensus_{arm}.csv", index=False)
    build_per_ct_localization(cons).to_csv(out / f"per_ct_localization_{arm}.csv", index=False)
    print(f"{arm}: {int((cons['rra_q_storey'] < _MODERATE_Q).sum())} pairs at RRA q < "
          f"{_MODERATE_Q}", flush=True)


# --- compare ------------------------------------------------------------------------------


def _strength(cons: pd.DataFrame) -> pd.Series:
    return cons.groupby("cell_type")["rra_p"].apply(
        lambda p: float(-np.log10(np.sort(p.to_numpy())[TENTH - 1])))


def stage_compare(data: dict, out: Path) -> None:
    keys = ["cell_type", "gene"]
    prim = pd.read_csv(S3, usecols=keys + ["rra_p", "rra_q_storey",
                                           "three_method__rra_q_storey__original"])
    prim = prim.rename(columns={"three_method__rra_q_storey__original": "rra3_q_storey"})
    prim_gcm = pd.read_csv(ORIGINAL_METHOD_DIR / "gcm_independence" / "per_ct_gene.csv")
    prim_m = {m: pd.read_csv(ORIGINAL_METHOD_DIR / m / "per_ct_gene.csv").set_index(keys)
              for m in MODERATION_METHODS}
    carriers = carriers_table(data)
    sig_p = set(map(tuple, prim.loc[prim.rra_q_storey < _MODERATE_Q, keys].to_numpy()))
    seven = list(DISPLAY_POPULATIONS)
    payload = {
        "stage": "compare", "git_sha": _git_sha(),
        "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "q_threshold": _MODERATE_Q, "n_pairs": int(len(prim)),
        "n_consensus_primary": len(sig_p),
        "primary_source": {"consensus": str(S3.relative_to(ROOT)), "sha256": _sha256(S3),
                           "methods": str(ORIGINAL_METHOD_DIR.relative_to(ROOT))},
        "carriers": carriers.to_dict(orient="records"),
        "gene_support_statistic": f"-log10 of the {TENTH}th-smallest RRA p per population",
        "arms": {},
    }
    s_prim = _strength(prim)
    n_prim = prim[prim.rra_q_storey < _MODERATE_Q].cell_type.value_counts()
    for arm, thr in THRESHOLDS.items():
        cpath = out / f"per_gene_consensus_{arm}.csv"
        if not cpath.is_file():
            continue
        cons = pd.read_csv(cpath)
        if len(cons) != len(prim):
            raise SystemExit(f"{arm}: {len(cons)} pairs against {len(prim)}")
        arm_m = {m: pd.read_csv(out / arm / m / "per_ct_gene.csv").set_index(keys)
                 for m in MODERATION_METHODS}
        # treatment took: every row's n_used equals the population's carrier count
        exp_n = dict(zip(carriers.cell_type, carriers[f"n_ge{thr}"]))
        took = {}
        for m, f in arm_m.items():
            n_used = f["n_used"].to_numpy()
            want = np.array([exp_n[c] for c in f.index.get_level_values(0)])
            took[m] = {"n_rows": int(len(f)), "n_rows_n_used_mismatch": int((n_used != want).sum()),
                       "n_finite_p_primary": int(np.isfinite(prim_m[m]["p"]).sum()),
                       "n_finite_p_restricted": int(np.isfinite(f["p"]).sum())}
        sig_r = set(map(tuple, cons.loc[cons.rra_q_storey < _MODERATE_Q, keys].to_numpy()))
        sig3_r = set(map(tuple, cons.loc[cons.rra3_q_storey < _MODERATE_Q, keys].to_numpy()))
        s_r = _strength(cons)
        n_r = cons[cons.rra_q_storey < _MODERATE_Q].cell_type.value_counts()
        per_ct = []
        for ct in data["cts"]:
            o = {k for k in sig_p if k[0] == ct}
            r = {k for k in sig_r if k[0] == ct}
            row = carriers.set_index("cell_type").loc[ct]
            per_ct.append({
                "cell_type": ct, "supported_seven": ct in seven,
                "n_donors_at_threshold": int(row[f"n_ge{thr}"]),
                "median_nuclei_all516": float(row["median_nuclei_all516"]),
                "n_primary": len(o), "n_restricted": len(r), "n_both": len(o & r),
                "fraction_primary_retained": (len(o & r) / len(o)) if o else None,
                "n_restricted_only": len(r - o),
                "strength_primary": float(s_prim[ct]), "strength_restricted": float(s_r[ct]),
            })
        per_ct_df = pd.DataFrame(per_ct)
        per_ct_df["rank_strength_primary"] = per_ct_df.strength_primary.rank(ascending=False, method="min").astype(int)
        per_ct_df["rank_strength_restricted"] = per_ct_df.strength_restricted.rank(ascending=False, method="min").astype(int)
        per_ct_df["rank_count_primary"] = per_ct_df.n_primary.rank(ascending=False, method="min").astype(int)
        per_ct_df["rank_count_restricted"] = per_ct_df.n_restricted.rank(ascending=False, method="min").astype(int)
        per_ct_df = per_ct_df.sort_values("rank_strength_restricted")
        per_ct_df.to_csv(out / f"per_population_{arm}.csv", index=False)
        top7_r = set(per_ct_df.nsmallest(7, "rank_strength_restricted").cell_type)
        top7_p = set(per_ct_df.nsmallest(7, "rank_strength_primary").cell_type)

        # displayed pairs
        disp = []
        c_idx = cons.set_index(keys)
        p_idx = prim.set_index(keys)
        for gene in DISPLAY_GENES:
            for pop in seven:
                k = (pop, gene)
                gp, gr = prim_m["gcm_independence"].loc[k], arm_m["gcm_independence"].loc[k]
                ip, ir = prim_m["interaction_term_de"].loc[k], arm_m["interaction_term_de"].loc[k]
                disp.append({
                    "gene": gene, "cell_type": pop,
                    "rra_q_primary": float(p_idx.loc[k, "rra_q_storey"]),
                    "rra_q_restricted": float(c_idx.loc[k, "rra_q_storey"]),
                    "rra3_q_primary": float(p_idx.loc[k, "rra3_q_storey"]),
                    "rra3_q_restricted": float(c_idx.loc[k, "rra3_q_storey"]),
                    "gcm_score_primary": float(gp["T_stat"]) / np.sqrt(float(gp["n_used"])),
                    "gcm_score_restricted": float(gr["T_stat"]) / np.sqrt(float(gr["n_used"]))
                    if gr["n_used"] > 0 else float("nan"),
                    "gcm_q_restricted": float(gr["q_storey"]),
                    "interaction_beta_primary": float(ip["beta_interaction"]),
                    "interaction_beta_restricted": float(ir["beta_interaction"]),
                    "interaction_ci_restricted": [float(ir["beta_interaction_ci_lo_95"]),
                                                  float(ir["beta_interaction_ci_hi_95"])],
                    "n_used_restricted": int(gr["n_used"]),
                })
        # sign agreement over retained pairs
        retained = sorted(sig_p & sig_r)
        sign = {}
        if retained:
            idx = pd.MultiIndex.from_tuples(retained, names=keys)
            for m, col in (("gcm_independence", "T_stat"), ("formal_mediation", "acme"),
                           ("interaction_term_de", "beta_interaction"),
                           ("quantile_regression", "delta_beta")):
                a = prim_m[m].loc[idx, col].to_numpy(dtype=float)
                b = arm_m[m].loc[idx, col].to_numpy(dtype=float)
                ok = np.isfinite(a) & np.isfinite(b)
                sign[m] = {"n_both_finite": int(ok.sum()),
                           "n_same_sign": int((np.sign(a[ok]) == np.sign(b[ok])).sum())}
        both_ct = sorted(set(n_prim.index) | set(n_r.index))
        rho = float(pd.Series([n_prim.get(c, 0) for c in data["cts"]]).corr(
            pd.Series([n_r.get(c, 0) for c in data["cts"]]), method="spearman"))
        payload["arms"][arm] = {
            "threshold_nuclei": thr,
            "treatment_took": took,
            "n_consensus_restricted": len(sig_r),
            "n_primary_retained": len(sig_p & sig_r),
            "n_primary_lost": len(sig_p - sig_r),
            "n_new_in_restricted": len(sig_r - sig_p),
            "n_consensus_three_method_restricted": len(sig3_r),
            "seven_supported_in_seven_by_count": int(sum(n_r.get(c, 0) > 0 for c in seven)),
            "n_restricted_in_seven": int(sum(n_r.get(c, 0) for c in seven)),
            "n_primary_in_seven": int(sum(n_prim.get(c, 0) for c in seven)),
            "ordering": {
                "top7_by_strength_primary": sorted(top7_p),
                "top7_by_strength_restricted": sorted(top7_r),
                "holds": top7_r == set(seven),
                "spearman_counts_primary_vs_restricted_31": rho,
                "n_populations_with_consensus_either_arm": len(both_ct),
            },
            "per_population": per_ct_df.to_dict(orient="records"),
            "displayed_pairs": disp,
            "estimate_sign_over_retained_pairs": sign,
        }
    (out / "compare.json").write_text(json.dumps(payload, indent=2, default=float))
    for arm, a in payload["arms"].items():
        print(f"{arm}: consensus {a['n_consensus_restricted']}, retained "
              f"{a['n_primary_retained']}/{len(sig_p)}, ordering holds {a['ordering']['holds']}",
              flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("carriers", "reproduce", "full", "compare", "all"),
                    required=True)
    ap.add_argument("--arms", nargs="+", choices=tuple(THRESHOLDS), default=list(THRESHOLDS))
    ap.add_argument("--n-jobs", type=int, default=14)
    ap.add_argument("--load-jobs", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(args.load_jobs)
    carriers_table(data).to_csv(out / "carriers_per_population.csv", index=False)
    (out / "provenance.json").write_text(json.dumps({
        "producer": str(Path(__file__).relative_to(ROOT)), "git_sha": _git_sha(),
        "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "n_donors": len(data["ids"]), "thresholds": THRESHOLDS,
        "pseudobulk_float64_sha256": _array_sha256(np.asarray(data["pseudobulk"], np.float64)),
        "cell_counts_sha256": _array_sha256(np.asarray(data["counts"], np.float64)),
        "inputs": {"cohort_parquet": _sha256(COHORT_PARQUET), "table_s3": _sha256(S3)},
        "settings": {"seed": CANONICAL_SEED, "mediation_bootstrap": MEDIATION_BOOTSTRAP,
                     "mediation_options": FAST_MEDIATION, "quant_se": CANONICAL_QUANT_SE,
                     "stability_bootstrap": CANONICAL_STABILITY_BOOTSTRAP,
                     "covariates": "none (primary arm's gpath-only conditioning)"},
    }, indent=2))
    if args.stage == "carriers":
        print(carriers_table(data).to_string(), flush=True)
        return 0
    if args.stage in ("reproduce", "all"):
        if stage_reproduce(data, out):
            print("STOP: the fast path does not reproduce Table S3", flush=True)
            return 1
    if args.stage in ("full", "all"):
        for arm in args.arms:
            stage_full(data, out, arm, args.n_jobs)
    if args.stage in ("compare", "all"):
        stage_compare(data, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
