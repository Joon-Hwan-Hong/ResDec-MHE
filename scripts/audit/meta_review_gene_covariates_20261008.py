"""Do the mixed-method gene relationships survive donor-level covariate adjustment?

QUESTION. The four moderation procedures behind the gene consensus (GCM partial
association, mediation, product-term interaction, inter-quantile regression) condition on
global pathology only. HES4's partial association is positive in all seven supported
neuronal populations, which is also what one shared donor-level factor would produce.
This driver re-runs the four procedures over all 148,335 (population, gene) pairs with an
added covariate set and rebuilds the robust-rank-aggregation consensus.

WHAT CHANGES, AND WHAT DOES NOT. The only change is the covariate set entering every
regression as main effects: GCM residualizes cognition and expression on pathology plus
covariates; mediation adds them to the mediator and outcome models (and to every bootstrap
and jackknife refit); the product-term and both quantile models add them after the
interaction. Seeds, bootstrap counts, the quantile SE method, the eligibility guards, the
NaN-to-0.5 consensus fill, RRA, Cauchy combination and Storey q over all pairs are the
deployed ones, reached through the same entry points (``run_cohort_inference._run_one_method``
and ``run_moderation_only_consensus``). The conditioning guard is evaluated on the design
that is actually fit, so a pair can lose eligibility when covariates make its design
near-singular; the count is reported.

COVARIATES (``src/analysis/cohort_inference/donor_covariates.py``). Age at death, sex,
education, post-mortem interval (one missing value imputed at the median with an
indicator), input source (two indicators against DLPFC-only), and log1p of the donor's
nucleus count in the tested population. Sequencing batch is excluded because the
multiregion component records none.

STAGES.
  reproduce  Rebuild the 21 displayed pairs (SHISA6, HES4, GRM8 x seven populations) with
             an EMPTY covariate set through the per-pair functions and the deployed seeds,
             and compare with Table S3. Exits non-zero if any value fails to reproduce.
             Also records the adjusted values for the same pairs.
  full       All four methods over all pairs with covariates, then the consensus.
  compare    Original against adjusted: the 21 pairs, per-population consensus counts and
             overlap, HES4 partial associations, retention of the original consensus pairs,
             method eligibility.
"""
from __future__ import annotations

import argparse
import hashlib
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
from src.analysis.cohort_inference.donor_covariates import (  # noqa: E402
    build_donor_covariates,
    load_component_assign,
)
from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402

OUT = ROOT / "outputs/canonical/meta_review_20261008/gene_covariates"
COHORT_PARQUET = ROOT / "cache/metadata_cohort_filtered.parquet"
METADATA_CSV = ROOT / "data/metadata_ROSMAP/metadata.csv"
PRECOMPUTED = ROOT / "data/precomputed"
GENE_NAMES = ROOT / "data/precomputed/gene_names.npy"
COMPONENT_MAP = ROOT / "outputs/canonical/interpretability/loco_donor_component_map.json"
S3 = ROOT / "docs/manuscript/supplementary_tables/supplementary_table_S3_complete_gene_consensus.csv"
ORIGINAL_METHOD_DIR = (
    ROOT / "outputs/canonical/cogn_residual/resilience_operationalization/cohort_inference"
)

DISPLAY_GENES = ("SHISA6", "HES4", "GRM8")
DISPLAY_POPULATIONS = (
    "CGE interneuron",
    "MGE interneuron",
    "LAMP5-LHX6 and Chandelier",
    "Deep-layer corticothalamic and 6b",
    "Deep-layer intratelencephalic",
    "Deep-layer near-projecting",
    "Upper-layer intratelencephalic",
)

# Helper defaults that the deployed run used and the per-pair path must match.
MEDIATION_BOOTSTRAP = 1000
QUANT_BOOTSTRAP = 300
QUANT_MAX_ITER = 5000

# Fields compared per method: (S3 column, per-pair row key). The S3 p columns carry the
# consensus loader's NaN -> 0.5 fill, so a NaN p is compared as 0.5.
S3_FIELDS = {
    "gcm_independence": [("p_gcm_independence", "p"),
                         ("gcm_independence__T_stat", "T_stat"),
                         ("gcm_independence__n_used", "n_used")],
    "formal_mediation": [("p_formal_mediation", "p"),
                         ("formal_mediation__acme", "acme"),
                         ("formal_mediation__acme_ci_lo_95", "acme_ci_lo_95"),
                         ("formal_mediation__acme_ci_hi_95", "acme_ci_hi_95"),
                         ("formal_mediation__n_used", "n_used")],
    "interaction_term_de": [("p_interaction_term_de", "p"),
                            ("interaction_term_de__beta_interaction", "beta_interaction"),
                            ("interaction_term_de__beta_interaction_ci_lo_95",
                             "beta_interaction_ci_lo_95"),
                            ("interaction_term_de__beta_interaction_ci_hi_95",
                             "beta_interaction_ci_hi_95"),
                            ("interaction_term_de__n_used", "n_used")],
    "quantile_regression": [("p_quantile_regression", "p"),
                            ("quantile_regression__delta_beta", "delta_beta"),
                            ("quantile_regression__delta_beta_ci_lo_95", "delta_beta_ci_lo_95"),
                            ("quantile_regression__delta_beta_ci_hi_95", "delta_beta_ci_hi_95"),
                            ("quantile_regression__n_used", "n_used")],
}

# Reproduction tolerance. The per-pair path recomputes deterministic OLS / QuantReg fits and
# a seeded bootstrap on the same arrays; the stored values went through a CSV round trip
# and may have been computed under a different BLAS thread count, which reassociates sums.
# 1e-9 relative is seven orders above double-precision reassociation drift on these fits
# and far below any scientifically meaningful change; exact-match counts are reported too.
REPRO_RTOL = 1e-9
REPRO_ATOL = 1e-12


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _git_sha() -> str:
    from src.utils.provenance import git_sha

    return git_sha(ROOT)


def load_everything(load_jobs: int | None) -> dict:
    """Pseudobulk, cohort table with covariates, names, and input fingerprints."""
    pseudobulk, cohort_df, cell_type_names, gene_names = _load_inputs(
        cohort_parquet=COHORT_PARQUET, precomputed_dir=PRECOMPUTED,
        gene_names_npy=GENE_NAMES, n_jobs=load_jobs,
    )
    ids = cohort_df["ROSMAP_IndividualID"].astype(str).tolist()
    cell_counts = load_pseudobulk_matrix(
        precomputed_dir=PRECOMPUTED, subject_ids=ids, field="cell_counts",
        n_jobs=load_jobs, log_every=0,
    )
    aug, cov_cols, ct_cols, defs = build_donor_covariates(
        cohort_df, component_assign=load_component_assign(COMPONENT_MAP),
        cell_counts=cell_counts, cell_type_names=cell_type_names,
    )
    return {
        "pseudobulk": pseudobulk, "cohort_df": aug, "cell_type_names": cell_type_names,
        "gene_names": gene_names, "cell_counts": cell_counts, "covariate_cols": cov_cols,
        "ct_covariate_cols": ct_cols, "definitions": defs,
        "fingerprints": {
            "pseudobulk_float64_sha256": _array_sha256(pseudobulk),
            "pseudobulk_shape": list(pseudobulk.shape),
            "cell_counts_float64_sha256": _array_sha256(cell_counts),
            "donor_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        },
    }


def input_files() -> dict:
    files = {
        "cohort_parquet": COHORT_PARQUET, "metadata_csv_upstream_of_parquet": METADATA_CSV,
        "gene_names": GENE_NAMES, "component_map": COMPONENT_MAP, "table_s3": S3,
    }
    for m in MODERATION_METHODS:
        files[f"original_{m}_per_ct_gene"] = ORIGINAL_METHOD_DIR / m / "per_ct_gene.csv"
    return {k: {"path": str(v.relative_to(ROOT)), "sha256": _sha256(v)} for k, v in files.items()}


# --- per-pair path (deployed seeds) --------------------------------------------------------


def pair_row(method: str, data: dict, ct_idx: int, g_idx: int, *, adjusted: bool) -> dict:
    """One method's row for one pair, through the helper's own per-pair function.

    The seed is the helper's per-pair seed, ``seed + ct_idx * 7919 + g_idx``, so a single
    pair reproduces the row the full-grid run would emit for it.
    """
    df = data["cohort_df"]
    ct = data["cell_type_names"][ct_idx]
    covs = None
    if adjusted:
        cols = list(data["covariate_cols"]) + list(data["ct_covariate_cols"].get(ct, []))
        covs = df[cols].to_numpy(dtype=np.float64)
    common = {
        "ct_name": ct, "gene_name": data["gene_names"][g_idx],
        "cogn": df["cogn_global"].to_numpy(dtype=np.float64),
        "path": df["gpath"].to_numpy(dtype=np.float64),
        "gene_vec": data["pseudobulk"][:, ct_idx, g_idx], "covariates": covs,
    }
    seed = CANONICAL_SEED + ct_idx * 7919 + g_idx
    if method == "gcm_independence":
        return dict(gcm_independence._process_one_pair(**common))
    if method == "formal_mediation":
        return dict(formal_mediation._process_one_pair(
            **common, n_bootstrap=MEDIATION_BOOTSTRAP, seed=seed))
    if method == "interaction_term_de":
        return dict(interaction_term_de._fit_one_pair(**common))
    if method == "quantile_regression":
        return dict(quantile_regression._process_one_pair(
            **common, n_bootstrap=QUANT_BOOTSTRAP, seed=seed,
            se_method=CANONICAL_QUANT_SE, max_iter=QUANT_MAX_ITER))
    raise ValueError(method)


def _close(a: float, b: float) -> bool:
    if np.isnan(a) and np.isnan(b):
        return True
    return bool(np.isclose(a, b, rtol=REPRO_RTOL, atol=REPRO_ATOL))


def stage_reproduce(data: dict, out: Path) -> int:
    s3 = pd.read_csv(S3).set_index(["cell_type", "gene"])
    cts, genes = data["cell_type_names"], data["gene_names"]
    records, failures, n_exact, n_compared = [], [], 0, 0
    max_rel = 0.0
    t0 = time.time()
    for gene in DISPLAY_GENES:
        g_idx = genes.index(gene)
        for pop in DISPLAY_POPULATIONS:
            ct_idx = cts.index(pop)
            stored = s3.loc[(pop, gene)]
            rec = {"cell_type": pop, "gene": gene}
            for method, fields in S3_FIELDS.items():
                orig = pair_row(method, data, ct_idx, g_idx, adjusted=False)
                adj = pair_row(method, data, ct_idx, g_idx, adjusted=True)
                for s3_col, key in fields:
                    got = float(orig[key])
                    if key == "p" and np.isnan(got):
                        got = 0.5  # the consensus loader's fill, which S3 carries
                    want = float(stored[s3_col])
                    n_compared += 1
                    n_exact += int(got == want or (np.isnan(got) and np.isnan(want)))
                    if np.isfinite(got) and np.isfinite(want) and want != 0:
                        max_rel = max(max_rel, abs(got - want) / abs(want))
                    if not _close(got, want):
                        failures.append({"cell_type": pop, "gene": gene, "method": method,
                                         "field": key, "stored": want, "recomputed": got})
                    rec[f"{method}__{key}__stored"] = want
                    rec[f"{method}__{key}__recomputed_empty_set"] = got
                for key, val in adj.items():
                    if key not in ("cell_type", "gene"):
                        rec[f"{method}__{key}__adjusted"] = val
            records.append(rec)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out / "reproduce_21_pairs.csv", index=False)
    payload = {
        "stage": "reproduce", "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "git_sha": _git_sha(), "n_pairs": len(records), "n_values_compared": n_compared,
        "n_values_exactly_equal": n_exact, "max_relative_difference": max_rel,
        "rtol": REPRO_RTOL, "atol": REPRO_ATOL, "n_failures": len(failures),
        "failures": failures, "runtime_sec": time.time() - t0,
        "comparison_source": str(S3.relative_to(ROOT)),
    }
    (out / "reproduce_21_pairs.json").write_text(json.dumps(payload, indent=2))
    print(f"reproduce: {n_exact}/{n_compared} exact, max rel diff {max_rel:.3e}, "
          f"{len(failures)} failures", flush=True)
    return 1 if failures else 0


# --- full grid ------------------------------------------------------------------------------


def stage_full(data: dict, out: Path, n_jobs: int) -> None:
    adj_dir = out / "adjusted"
    for method in MODERATION_METHODS:
        csv_path = adj_dir / method / "per_ct_gene.csv"
        if csv_path.is_file():
            print(f"{method}: present, skipping", flush=True)
            continue
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        result, _per_ct, _rt = _run_one_method(
            method=method, pseudobulk=data["pseudobulk"], cohort_df=data["cohort_df"],
            cell_type_names=data["cell_type_names"], gene_names=data["gene_names"],
            n_bootstrap=CANONICAL_STABILITY_BOOTSTRAP, q_threshold=CANONICAL_Q_THRESHOLD,
            n_jobs=n_jobs, seed=CANONICAL_SEED, quant_se_method=CANONICAL_QUANT_SE,
            covariate_cols=data["covariate_cols"], ct_covariate_cols=data["ct_covariate_cols"],
        )
        main = result["main"]
        tmp = csv_path.with_suffix(".csv.tmp")
        main.to_csv(tmp, index=False)
        tmp.replace(csv_path)
        runtime = time.time() - t0
        (csv_path.parent / "provenance.json").write_text(json.dumps({
            "method": method, "runtime_sec": runtime, "n_jobs": n_jobs,
            "seed": CANONICAL_SEED, "stability_bootstrap": CANONICAL_STABILITY_BOOTSTRAP,
            "q_threshold": CANONICAL_Q_THRESHOLD, "quant_se_method": CANONICAL_QUANT_SE,
            "covariate_cols": data["covariate_cols"],
            "ct_covariate_cols": data["ct_covariate_cols"],
            "n_rows": int(len(main)), "n_finite_p": int(np.isfinite(main["p"]).sum()),
            "n_used_distribution": {
                str(int(k)): int(v)
                for k, v in main["n_used"].value_counts().sort_index().items()
            },
            "git_sha": _git_sha(),
            "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        }, indent=2, default=int))
        print(f"{method}: {runtime:.1f}s -> {csv_path}", flush=True)

    key_df, p_matrix, _sign, names = load_moderation_p_matrix(cohort_dir=adj_dir)
    consensus = build_per_gene_consensus(key_df, p_matrix, names)
    per_ct = build_per_ct_localization(consensus)
    consensus.to_csv(out / "per_gene_consensus_adjusted.csv", index=False)
    per_ct.to_csv(out / "per_ct_localization_adjusted.csv", index=False)
    print(f"consensus: {int((consensus['rra_q_storey'] < _MODERATE_Q).sum())} pairs at "
          f"RRA q < {_MODERATE_Q}", flush=True)


# --- comparison -----------------------------------------------------------------------------

ESTIMATES = {
    # method: (estimate column, interval lo, interval hi); GCM has no interval.
    "gcm_independence": ("T_stat", None, None),
    "formal_mediation": ("acme", "acme_ci_lo_95", "acme_ci_hi_95"),
    "interaction_term_de": ("beta_interaction", "beta_interaction_ci_lo_95",
                            "beta_interaction_ci_hi_95"),
    "quantile_regression": ("delta_beta", "delta_beta_ci_lo_95", "delta_beta_ci_hi_95"),
}


def stage_compare(out: Path) -> None:
    keys = ["cell_type", "gene"]
    orig_c = pd.read_csv(S3)
    adj_c = pd.read_csv(out / "per_gene_consensus_adjusted.csv")
    orig_m = {m: pd.read_csv(ORIGINAL_METHOD_DIR / m / "per_ct_gene.csv") for m in MODERATION_METHODS}
    adj_m = {m: pd.read_csv(out / "adjusted" / m / "per_ct_gene.csv") for m in MODERATION_METHODS}
    for frames in (orig_m, adj_m):
        for m, f in frames.items():
            frames[m] = f.set_index(keys)
    orig_c = orig_c.set_index(keys)
    adj_c = adj_c.set_index(keys)
    if len(orig_c) != len(adj_c) or not orig_c.index.sort_values().equals(adj_c.index.sort_values()):
        raise SystemExit("original and adjusted consensus cover different pairs")

    # 1. the 21 displayed pairs
    rows = []
    for gene in DISPLAY_GENES:
        for pop in DISPLAY_POPULATIONS:
            k = (pop, gene)
            r = {"gene": gene, "cell_type": pop}
            for m, (est, lo, hi) in ESTIMATES.items():
                for tag, frame in (("orig", orig_m[m]), ("adj", adj_m[m])):
                    row = frame.loc[k]
                    r[f"{m}__est__{tag}"] = float(row[est])
                    if m == "gcm_independence":
                        r[f"{m}__score__{tag}"] = float(row["T_stat"]) / np.sqrt(float(row["n_used"]))
                    if lo:
                        r[f"{m}__lo__{tag}"] = float(row[lo])
                        r[f"{m}__hi__{tag}"] = float(row[hi])
                    r[f"{m}__p__{tag}"] = float(row["p"])
                    r[f"{m}__q__{tag}"] = float(row["q_storey"])
                    r[f"{m}__n__{tag}"] = int(row["n_used"])
            r["rra_q__orig"] = float(orig_c.loc[k, "rra_q_storey"])
            r["rra_q__adj"] = float(adj_c.loc[k, "rra_q_storey"])
            r["rra_p__orig"] = float(orig_c.loc[k, "rra_p"])
            r["rra_p__adj"] = float(adj_c.loc[k, "rra_p"])
            rows.append(r)
    pairs21 = pd.DataFrame(rows)
    pairs21.to_csv(out / "pairs21_original_vs_adjusted.csv", index=False)

    # 2. consensus pairs per population, and overlap
    sig_o = set(orig_c.index[orig_c["rra_q_storey"] < _MODERATE_Q])
    sig_a = set(adj_c.index[adj_c["rra_q_storey"] < _MODERATE_Q])
    cts = sorted({k[0] for k in orig_c.index})
    per_ct = []
    for ct in cts:
        o = {k for k in sig_o if k[0] == ct}
        a = {k for k in sig_a if k[0] == ct}
        per_ct.append({"cell_type": ct, "n_original": len(o), "n_adjusted": len(a),
                       "n_both": len(o & a), "n_original_only": len(o - a),
                       "n_adjusted_only": len(a - o)})
    per_ct_df = pd.DataFrame(per_ct).sort_values(["n_original", "n_adjusted"], ascending=False)
    per_ct_df.to_csv(out / "consensus_counts_per_population.csv", index=False)

    retained = sorted(sig_o & sig_a)
    lost = sorted(sig_o - sig_a)
    gained = sorted(sig_a - sig_o)
    pd.DataFrame(
        [{"cell_type": k[0], "gene": k[1], "status": s,
          "rra_q_original": float(orig_c.loc[k, "rra_q_storey"]),
          "rra_q_adjusted": float(adj_c.loc[k, "rra_q_storey"])}
         for s, ks in (("retained", retained), ("lost", lost), ("gained", gained)) for k in ks]
    ).to_csv(out / "consensus_pair_status.csv", index=False)

    # 3. HES4 partial association in the seven populations
    hes4 = []
    for pop in DISPLAY_POPULATIONS:
        k = (pop, "HES4")
        o, a = orig_m["gcm_independence"].loc[k], adj_m["gcm_independence"].loc[k]
        hes4.append({
            "cell_type": pop,
            "score_original": float(o["T_stat"]) / np.sqrt(float(o["n_used"])),
            "score_adjusted": float(a["T_stat"]) / np.sqrt(float(a["n_used"])),
            "T_original": float(o["T_stat"]), "T_adjusted": float(a["T_stat"]),
            "q_original": float(o["q_storey"]), "q_adjusted": float(a["q_storey"]),
            "n_used_adjusted": int(a["n_used"]),
        })

    # 4. method eligibility (finite p) before and after
    elig = {}
    for m in MODERATION_METHODS:
        fo = np.isfinite(orig_m[m]["p"].to_numpy(dtype=float))
        fa_series = adj_m[m]["p"].reindex(orig_m[m].index)
        fa = np.isfinite(fa_series.to_numpy(dtype=float))
        in_sig = orig_m[m].index.isin(list(sig_o))
        elig[m] = {
            "n_finite_original": int(fo.sum()), "n_finite_adjusted": int(fa.sum()),
            "n_lost_eligibility": int((fo & ~fa).sum()),
            "n_gained_eligibility": int((~fo & fa).sum()),
            "n_original_consensus_pairs_that_lost_eligibility": int((fo & ~fa & in_sig).sum()),
            "n_used_adjusted_min": int(adj_m[m]["n_used"].min()),
            "n_used_adjusted_max": int(adj_m[m]["n_used"].max()),
        }

    # sign agreement of the method estimates over the original consensus pairs
    sign_agree = {}
    sig_index = pd.MultiIndex.from_tuples(sorted(sig_o), names=keys)
    for m, (est, _lo, _hi) in ESTIMATES.items():
        eo = orig_m[m].loc[sig_index, est].to_numpy(dtype=float)
        ea = adj_m[m].loc[sig_index, est].to_numpy(dtype=float)
        ok = np.isfinite(eo) & np.isfinite(ea)
        sign_agree[m] = {"n_both_finite": int(ok.sum()),
                         "n_same_sign": int((np.sign(eo[ok]) == np.sign(ea[ok])).sum()),
                         "spearman_estimates": float(pd.Series(eo[ok]).corr(pd.Series(ea[ok]), method="spearman"))}

    payload = {
        "stage": "compare", "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "git_sha": _git_sha(), "q_threshold": _MODERATE_Q, "n_pairs": int(len(orig_c)),
        "n_consensus_original": len(sig_o), "n_consensus_adjusted": len(sig_a),
        "n_original_retained": len(retained), "n_original_lost": len(lost),
        "n_new_in_adjusted": len(gained),
        "consensus_per_population": per_ct_df.to_dict(orient="records"),
        "hes4_partial_association": hes4,
        "method_eligibility": elig,
        "estimate_sign_agreement_over_original_consensus_pairs": sign_agree,
        "pairs21_csv": "pairs21_original_vs_adjusted.csv",
        "original_source": {"consensus": str(S3.relative_to(ROOT)),
                            "methods": str(ORIGINAL_METHOD_DIR.relative_to(ROOT))},
    }
    (out / "compare.json").write_text(json.dumps(payload, indent=2))
    print(f"consensus original {len(sig_o)}, adjusted {len(sig_a)}, retained {len(retained)}",
          flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=("reproduce", "full", "compare", "all"), required=True)
    ap.add_argument("--n-jobs", type=int, default=48,
                    help="joblib workers per method (default 48 of the 64 cores).")
    ap.add_argument("--load-jobs", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    if args.stage in ("reproduce", "full", "all"):
        data = load_everything(args.load_jobs)
        prov = {
            "producer": str(Path(__file__).relative_to(ROOT)), "git_sha": _git_sha(),
            "produced_at": datetime.now(tz=timezone.utc).isoformat(),
            "inputs": input_files(), "loaded_arrays": data["fingerprints"],
            "n_donors": int(len(data["cohort_df"])),
            "outcome": "cogn_global", "pathology": "gpath",
            "covariate_cols": data["covariate_cols"],
            "ct_covariate_cols": data["ct_covariate_cols"],
            "covariate_definitions": data["definitions"],
            "method_settings": {
                "seed": CANONICAL_SEED, "stability_bootstrap": CANONICAL_STABILITY_BOOTSTRAP,
                "q_threshold": CANONICAL_Q_THRESHOLD, "quant_se_method": CANONICAL_QUANT_SE,
                "mediation_bootstrap": MEDIATION_BOOTSTRAP, "quant_max_iter": QUANT_MAX_ITER,
                "conditioning_guard": "is_ill_conditioned on the fitted design, cond > 1e3",
            },
        }
        (out / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))

    if args.stage in ("reproduce", "all"):
        rc = stage_reproduce(data, out)
        if rc:
            print("STOP: the empty covariate set does not reproduce Table S3", flush=True)
            return rc
    if args.stage in ("full", "all"):
        stage_full(data, out, args.n_jobs)
    if args.stage in ("compare", "all"):
        stage_compare(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
