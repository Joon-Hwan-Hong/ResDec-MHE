"""Check the stacked mediation bootstrap against stored floor draws on real donors.

Recomputes the mediation ``p`` and ``effect_sign`` of sampled (population, gene) pairs with
``batched_bootstrap=True`` from the same inputs, permutation and per-pair seed as a stored
draw of the covariate-adjusted donor-reassignment run, and compares them with that draw's
``formal_mediation/per_ct_gene.csv``. Also times the reference and stacked paths on the
same pairs. Writes one JSON per call.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.audit.moderation_abundance_floor import CANONICAL_SEED, donor_permutation  # noqa: E402
from scripts.resdec_mhe.resilience_ops.run_cohort_inference import _load_inputs  # noqa: E402
from src.analysis.cohort_inference import formal_mediation as fm  # noqa: E402
from src.analysis.cohort_inference._helpers import covariate_blocks  # noqa: E402
from src.analysis.cohort_inference.donor_covariates import (  # noqa: E402
    build_donor_covariates,
    load_component_assign,
)
from src.analysis.pseudobulk_io import load_pseudobulk_matrix  # noqa: E402

DRAWS = ROOT / "outputs/canonical/meta_review_20261008/gene_covariates/abundance_floor"


def load(draw: int):
    pb, cohort, cts, genes = _load_inputs(
        cohort_parquet=ROOT / "cache/metadata_cohort_filtered.parquet",
        precomputed_dir=ROOT / "data/precomputed",
        gene_names_npy=ROOT / "data/precomputed/gene_names.npy",
        n_jobs=8, outcome_col="cogn_global", pathology_col="gpath",
    )
    counts = load_pseudobulk_matrix(
        precomputed_dir=ROOT / "data/precomputed",
        subject_ids=cohort["ROSMAP_IndividualID"].astype(str).tolist(),
        field="cell_counts", n_jobs=8, log_every=0,
    )
    cohort, cov_cols, ct_cov_cols, _ = build_donor_covariates(
        cohort,
        component_assign=load_component_assign(
            ROOT / "outputs/canonical/interpretability/loco_donor_component_map.json"),
        cell_counts=counts, cell_type_names=cts,
    )
    perm = donor_permutation(pb.shape[0], draw)
    pb = pb[perm]
    bound = sorted({c for cols in ct_cov_cols.values() for c in cols})
    cohort = cohort.copy()
    cohort[bound] = cohort[bound].to_numpy()[perm]
    blocks = covariate_blocks(cohort, cts, covariate_cols=cov_cols, ct_covariate_cols=ct_cov_cols)
    return pb, cohort, cts, genes, blocks


def one(pb, cohort, blocks, cts, genes, ct, g, batched):
    t0 = time.perf_counter()
    with np.errstate(all="ignore"):
        row = fm._process_one_pair(
            ct_name=cts[ct], gene_name=genes[g],
            cogn=cohort["cogn_global"].to_numpy(float), path=cohort["gpath"].to_numpy(float),
            gene_vec=pb[:, ct, g], n_bootstrap=1000, seed=CANONICAL_SEED + ct * 7919 + g,
            covariates=blocks[ct], bca_ci=False, batched_bootstrap=batched,
        )
    return row["p"], row["effect_sign"], time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--draw", type=int, required=True)
    ap.add_argument("--n-pairs", type=int, default=800)
    ap.add_argument("--n-timed-reference", type=int, default=40)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pb, cohort, cts, genes, blocks = load(args.draw)
    stored = pd.read_csv(DRAWS / f"draw_{args.draw:03d}/formal_mediation/per_ct_gene.csv")
    stored = stored.set_index(["cell_type", "gene"])
    rng = np.random.default_rng(args.draw)
    # Half uniform over all pairs, half from the five populations with most donors at zero nuclei.
    zero_share = (pb.sum(axis=2) == 0).mean(axis=0)
    sparse = np.argsort(zero_share)[-5:]
    picks = [(int(rng.integers(len(cts))), int(rng.integers(len(genes)))) for _ in range(args.n_pairs // 2)]
    picks += [(int(rng.choice(sparse)), int(rng.integers(len(genes)))) for _ in range(args.n_pairs - len(picks))]

    batched = Parallel(n_jobs=args.n_jobs)(
        delayed(one)(pb, cohort, blocks, cts, genes, ct, g, True) for ct, g in picks)
    timed = picks[: args.n_timed_reference]
    reference = Parallel(n_jobs=args.n_jobs)(
        delayed(one)(pb, cohort, blocks, cts, genes, ct, g, False) for ct, g in timed)

    rows = []
    for (ct, g), (p, sign, sec) in zip(picks, batched):
        s = stored.loc[(cts[ct], genes[g])]
        rows.append({"cell_type": cts[ct], "gene": genes[g], "p_stored": float(s["p"]),
                     "p_batched": p, "sign_stored": float(s["effect_sign"]), "sign_batched": sign,
                     "sec_batched": sec})
    df = pd.DataFrame(rows)
    both_nan = df["p_stored"].isna() & df["p_batched"].isna()
    dp = (df["p_batched"] - df["p_stored"]).abs()
    report = {
        "draw": args.draw,
        "n_pairs": len(df),
        "sparse_populations": [cts[i] for i in sparse],
        "p_equal": int(((df["p_batched"] == df["p_stored"]) | both_nan).sum()),
        "p_max_abs_diff": float(dp.max()),
        "p_diff_pairs": df.loc[dp > 0, ["cell_type", "gene", "p_stored", "p_batched"]].to_dict("records"),
        "sign_equal": int(((df["sign_batched"] == df["sign_stored"]) | both_nan).sum()),
        "sec_per_pair_batched_median": float(df["sec_batched"].median()),
        "sec_per_pair_reference_median_same_pairs": float(np.median([r[2] for r in reference])),
        "sec_per_pair_batched_median_same_pairs": float(df["sec_batched"].iloc[: len(timed)].median()),
        "p_equal_reference_rerun": int(sum(
            (r[0] == df["p_stored"].iloc[i]) or (np.isnan(r[0]) and np.isnan(df["p_stored"].iloc[i]))
            for i, r in enumerate(reference))),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "p_diff_pairs"}, indent=1))


if __name__ == "__main__":
    main()
