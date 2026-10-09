"""Diagnose the inter-quantile p inflation under the meta-review covariate set.

Under the covariate-adjusted run, inter-quantile pairs at Storey q < 0.10 went from 175 to
15,167 (Splatter control 5 to 182) while the other three methods did not inflate. This
script measures, on a seeded fixed sample of pairs from three populations:

1. leave-one-covariate-out: the share of sampled pairs at analytic p < 0.01 for the full set,
   each set with one covariate group removed, the empty set, and each group alone;
2. for 30 pairs, the deployed analytic (iid Koenker, Hall-Sheather sparsity) SE and p
   against a donor-bootstrap SD and add-one p (500 resamples refitting both quantile models,
   the helper's own ``_bootstrap_delta_diff``), under the inflating and the empty set;
3. fit diagnostics: non-convergence (NaN rows), raw design condition number, gene zero
   share, the sparsity estimates s(0.9) and s(0.5), the Hall-Sheather bandwidths, the count
   of exactly-zero residuals, and the residual scale.

Every fit goes through the deployed per-pair functions; nothing here changes the method.
All configurations use the same 515 donors (the PMI-missing donor is dropped everywhere),
so differences between configurations are due to the covariates alone.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tools.sm_exceptions import IterationLimitWarning

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit.meta_review_gene_covariates_20261008 import load_everything  # noqa: E402
from src.analysis.cohort_inference import quantile_regression as qr  # noqa: E402
from src.analysis.cohort_inference._bootstrap import empirical_two_sided_p  # noqa: E402

OUT = ROOT / "outputs/canonical/meta_review_20261008/gene_covariates/quantile_diagnosis"
POPULATIONS = ("Splatter", "Fibroblast", "Deep-layer intratelencephalic")
N_PER_POP = 200
SAMPLE_SEED = 20261008
N_BOOT = 500
N_BOOT_PAIRS = 30

GROUPS = {
    "age": ["cov_age_death_z"],
    "sex": ["cov_msex"],
    "education": ["cov_educ_z"],
    "pmi": ["cov_pmi_z"],
    "source": ["cov_source_multiregion_only", "cov_source_both"],
    "nucleus_count": ["__ct__"],  # resolved per population
}


def _cols(group_names, ct_cols):
    out = []
    for g in group_names:
        for c in GROUPS[g]:
            out.extend(ct_cols if c == "__ct__" else [c])
    return out


def configs() -> dict[str, list[str]]:
    allg = list(GROUPS)
    cfg = {"full": allg, "none": []}
    for g in allg:
        cfg[f"minus_{g}"] = [h for h in allg if h != g]
        cfg[f"only_{g}"] = [g]
    return cfg


def fit_diag(y, X, tau):
    """QuantReg at one tau with the deployed settings, plus its sparsity internals."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", IterationLimitWarning)
        try:
            r = QuantReg(y, X).fit(q=tau, vcov="iid", max_iter=5000)
        except IterationLimitWarning:
            return None
    e = y - X @ r.params
    return {"delta": float(r.params[3]), "sparsity": float(r.sparsity),
            "bandwidth": float(r.bandwidth), "iterations": int(r.iterations),
            "n_zero_resid": int((np.abs(e) < 1e-9).sum()),
            "resid_iqr": float(np.subtract(*np.percentile(e, [75, 25])))}


def one_pair(y, path, gene, Z, *, boot_seed=None, n_boot=0):
    """Deployed analytic row plus diagnostics; optional bootstrap with the helper's function."""
    row = qr._process_one_pair(ct_name="", gene_name="", cogn=y, path=path, gene_vec=gene,
                               n_bootstrap=300, seed=0, se_method="analytic", max_iter=5000,
                               covariates=Z)
    X = qr._design_matrix(path, gene, Z)
    out = {"p": float(row["p"]), "delta": float(row["delta_beta"]),
           "se_analytic": float((row["delta_beta_ci_hi_95"] - row["delta_beta"]) / qr._Z_95)
           if np.isfinite(row["delta_beta_ci_hi_95"]) else float("nan"),
           "cond": float(np.linalg.cond(X)),
           "ill_conditioned": bool(qr.is_ill_conditioned(X)),
           "gene_zero_share": float((gene == 0).mean())}
    hi, lo = fit_diag(y, X, 0.9), fit_diag(y, X, 0.5)
    out["converged"] = hi is not None and lo is not None
    if out["converged"]:
        for tag, d in (("hi", hi), ("lo", lo)):
            for k, v in d.items():
                out[f"{k}_{tag}"] = v
    if n_boot:
        boot = qr._bootstrap_delta_diff(y, path, gene, n_boot, boot_seed, max_iter=5000,
                                        covariates=Z)
        out["n_boot_used"] = int(boot.size)
        out["boot_sd"] = float(np.std(boot, ddof=1)) if boot.size > 1 else float("nan")
        out["p_boot"] = float(empirical_two_sided_p(boot)) if boot.size else float("nan")
    return out


def _run_pair(arrays, meta, boot_seed=None, n_boot=0):
    r = one_pair(*arrays, boot_seed=boot_seed, n_boot=n_boot)
    r.update(meta)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--populations", nargs="+", default=list(POPULATIONS))
    ap.add_argument("--boot-populations", nargs="+", default=None,
                    help="populations the 30 bootstrap pairs are drawn from (default all)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_everything(16)
    df = data["cohort_df"]
    keep = np.isfinite(df["cov_pmi_z"].to_numpy())
    y = df["cogn_global"].to_numpy(float)[keep]
    path = df["gpath"].to_numpy(float)[keep]
    cts, genes = data["cell_type_names"], data["gene_names"]
    rng = np.random.default_rng(SAMPLE_SEED)
    sample = [(pop, int(g)) for pop in args.populations
              for g in np.sort(rng.choice(len(genes), N_PER_POP, replace=False))]
    cfg = configs()

    def args_for(pop, g, cname):
        ct = cts.index(pop)
        cols = _cols(cfg[cname], data["ct_covariate_cols"][pop])
        Z = df[cols].to_numpy(float)[keep] if cols else None
        return (y, path, np.ascontiguousarray(data["pseudobulk"][keep, ct, g]), Z)

    jobs = [(pop, g, c) for (pop, g) in sample for c in cfg]
    rows = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(_run_pair)(args_for(pop, g, c),
                           {"cell_type": pop, "gene": genes[g], "config": c})
        for pop, g, c in jobs)
    res = pd.DataFrame(rows)
    res.to_csv(args.out_dir / "loco_sample_rows.csv", index=False)

    summ = (res.assign(p01=res["p"] < 0.01, p05=res["p"] < 0.05, finite=np.isfinite(res["p"]))
            .groupby(["config", "cell_type"])
            .agg(n=("p", "size"), n_finite=("finite", "sum"),
                 share_p_lt_0_01=("p01", "mean"), share_p_lt_0_05=("p05", "mean"),
                 median_sparsity_hi=("sparsity_hi", "median"),
                 median_sparsity_lo=("sparsity_lo", "median"),
                 median_se=("se_analytic", "median"),
                 median_abs_delta=("delta", lambda s: s.abs().median()),
                 median_cond=("cond", "median"),
                 n_nonconverged=("converged", lambda s: int((~s.astype(bool)).sum())))
            .reset_index())
    summ.to_csv(args.out_dir / "loco_summary.csv", index=False)

    # Bootstrap on 30 pairs: the full-set pairs with the smallest analytic p, spread over
    # the three populations (10 each), under the full set and the empty set.
    boot_pops = args.boot_populations or args.populations
    full = res[(res.config == "full") & np.isfinite(res.p) & res.cell_type.isin(boot_pops)]
    picks = (full.sort_values("p").groupby("cell_type").head(N_BOOT_PAIRS // len(boot_pops)))
    bjobs = []
    for _, r in picks.iterrows():
        g = genes.index(r["gene"])
        seed = 42 + cts.index(r["cell_type"]) * 7919 + g
        for c in ("full", "none"):
            bjobs.append((r["cell_type"], g, c, seed))
    brows = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(_run_pair)(args_for(pop, g, c),
                           {"cell_type": pop, "gene": genes[g], "config": c},
                           boot_seed=sd, n_boot=N_BOOT)
        for pop, g, c, sd in bjobs)
    boot = pd.DataFrame(brows)
    boot["se_ratio_analytic_over_boot"] = boot["se_analytic"] / boot["boot_sd"]
    boot.to_csv(args.out_dir / "bootstrap_30_pairs.csv", index=False)

    payload = {
        "producer": str(Path(__file__).relative_to(ROOT)), "sample_seed": SAMPLE_SEED,
        "populations": args.populations, "boot_populations": boot_pops,
        "zero_count_share": {pop: float((data["cell_counts"][keep, cts.index(pop)] == 0).mean())
                             for pop in args.populations}, "n_per_population": N_PER_POP, "n_donors": int(keep.sum()),
        "n_boot": N_BOOT, "runtime_sec": time.time() - t0,
        "share_p_lt_0_01_by_config": res.assign(p01=res.p < 0.01).groupby("config")["p01"]
        .mean().to_dict(),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
