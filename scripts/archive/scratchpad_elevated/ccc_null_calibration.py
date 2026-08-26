"""Does the CCC permutation null straddle zero, or is it one-signed?

The SEA-AD MTG probe returned every tested channel with a POSITIVE moderation
coefficient, against 69.6% positive on ROSMAP. Rescaling cannot flip a sign, so the
question is whether the within-strata X-permutation actually breaks the association
it is meant to break.

If the PERMUTED betas are themselves one-signed, the p-values are meaningless and the
all-protective result is an artifact of the null. If they straddle zero and the
observed beta sits far outside, the effect is real and the finding is about the
roster.

Also varies the stratum count G, which is min(10, n_used // 20) and therefore 4 on
this roster against 10 on ROSMAP, to see whether the stratification drives it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.cohort_inference.ccc_moderation import (  # noqa: E402
    _permute_within_strata,
    _zscore,
    fit_ccc_channel,
)

PROBE = Path(".scratchpad/ccc_seam/seaad_mtg_probe")
N_CHANNELS = 6
N_PERM = 200
SEED = 42


def _load_cohort_vectors():
    """cogn / gpath / confounds for the MTG roster, from the production cohort."""
    from src.analysis.whole_model.batch_provider import seaad_region_roster
    from src.data.cohorts.seaad import SeaadCohort

    cohort = SeaadCohort.from_config("configs/cohorts/seaad.yaml", region="MTG")
    roster = list(seaad_region_roster(cohort))
    cogn = cohort.outcome("harmonized_composite").reindex(roster).to_numpy(float)
    gpath = cohort.pathology("neuropath_gpath_mirror").reindex(roster).to_numpy(float)
    return roster, cogn, gpath


def main() -> int:
    # Reconstruct through the producer's own reader contract: the channel keys are
    # stored as COLUMNS in the transpose form, not as an index.
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import (
        _CACHE_N_DETECTED, _CACHE_N_USED, _CHANNEL_KEYS,
    )

    cache = pd.read_parquet(PROBE / "_assembled.parquet").set_index(_CHANNEL_KEYS)
    cache.pop(_CACHE_N_DETECTED)
    cache.pop(_CACHE_N_USED)
    xwide = cache.T
    per_channel = pd.read_csv(PROBE / "per_channel.csv")
    tested = per_channel.dropna(subset=["beta_int"]).head(N_CHANNELS)
    print(f"assembled matrix: {xwide.shape[0]} subjects x {xwide.shape[1]} channels")

    roster, cogn, gpath = _load_cohort_vectors()
    shared = [s for s in xwide.index if s in roster]
    idx = [roster.index(s) for s in shared]
    cogn, gpath = cogn[idx], gpath[idx]
    xwide = xwide.loc[shared]
    print(f"aligned cohort: n={len(shared)}")

    # The REAL confounds, from the production builder. A placeholder block with
    # comp_s == comp_t == size makes the ten-column design rank-deficient and every
    # fit returns non-finite, so the shortcut of "the exact values do not matter for a
    # sign check" is false: it removes the fit entirely.
    from src.analysis.cohort_inference.ccc_moderation import build_confounds

    confounds = build_confounds(
        Path("outputs/replication/seaad/pseudobulk/MTG"), shared
    )

    n_used = len(shared)
    print(f"production G would be min(10, {n_used}//20) = {min(10, n_used // 20)}\n")

    rng_master = np.random.default_rng(SEED)
    for g_force in (min(10, n_used // 20), 10):
        print(f"=== stratum count G = {g_force} ===")
        base = np.asarray(confounds["log1p_total"], dtype=float)
        M = np.column_stack([_zscore(base), _zscore(base), _zscore(base)])
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        pc1 = M @ Vt[0]
        try:
            strata = np.asarray(pd.qcut(pc1, g_force, labels=False, duplicates="drop"))
        except ValueError:
            print("  qcut failed at this G, skipping\n")
            continue
        n_strata = len(np.unique(strata))
        print(f"  realised strata: {n_strata}")

        for _, row in tested.iterrows():
            col = (row["source"], row["target"], row["ligand_complex"],
                   row["receptor_complex"])
            if col not in xwide.columns:
                continue
            X = np.asarray(xwide[col], dtype=float)
            src_ct, tgt_ct = str(row["source"]), str(row["target"])
            comp_s = np.asarray(confounds[f"log1p_{src_ct}"], dtype=float)
            comp_t = np.asarray(confounds[f"log1p_{tgt_ct}"], dtype=float)
            size = np.asarray(confounds["log1p_total"], dtype=float)
            obs = fit_ccc_channel(
                cogn=cogn, gpath=gpath, X=X,
                comp_s=comp_s, comp_t=comp_t, size=size,
            )["beta_int"]
            rng = np.random.default_rng(rng_master.integers(1 << 30))
            perm = np.array([
                fit_ccc_channel(
                    cogn=cogn, gpath=gpath,
                    X=_permute_within_strata(X, strata, rng),
                    comp_s=comp_s, comp_t=comp_t, size=size,
                )["beta_int"]
                for _ in range(N_PERM)
            ])
            fin = perm[np.isfinite(perm)]
            if fin.size == 0:
                print(f"  {row['source'][:12]:12s}->{row['target'][:12]:12s} all-nan null")
                continue
            frac_pos = float((fin > 0).mean())
            print(
                f"  {str(row['source'])[:11]:11s}->{str(row['target'])[:11]:11s} "
                f"obs={obs:+.4f}  null median={np.median(fin):+.4f}  "
                f"null %positive={100*frac_pos:5.1f}%  "
                f"obs percentile={100*(fin < obs).mean():5.1f}"
            )
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
