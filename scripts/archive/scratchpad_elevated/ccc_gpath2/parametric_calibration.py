"""Is the PARAMETRIC CCC test itself calibrated? (#430, after D223)

Three fixes targeted the permutation shuffle and all failed. The free comparison in D223
showed why: the parametric `p_hc3`, which involves no shuffle at all, is ALREADY
left-shifted (KS 0.0565 against the permutation's 0.1007, frac p<0.05 = 0.0797). So the
residual is a property of the parametric fit.

Two candidates remain and this separates them:

  (A) widespread weak TRUE moderation -> under a genuine null, p_hc3 becomes UNIFORM;
  (B) an HC3 fit whose t-statistics are inflated -> p_hc3 stays left-shifted even under
      a genuine null.

The null used here PERMUTES THE OUTCOME (cognition) across subjects, which destroys every
real relationship the outcome has with anything while leaving the design matrix, the
confound structure and the channel scores exactly as they are. Under (A) that must
restore uniformity. Under (B) it cannot.

This is NOT another candidate replacement null for the analysis. It is a calibration
test OF the existing parametric test, which is what D223 re-pointed the question at.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import kstest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.analysis.cohort_inference.ccc_moderation import (  # noqa: E402
    counts_to_confounds,
    fit_ccc_channel,
    load_cell_counts,
)
from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import _load_cohort  # noqa: E402

N_CHANNELS = 400
N_REPS = 3
SEED = 42
CACHE = ROOT / "outputs/canonical/ccc_moderation_gpath_squared/_assembled.parquet"


def main() -> int:
    subject_ids, cogn, gpath = _load_cohort(
        cohort="rosmap", region=None,
        precomputed_dir=ROOT / "data/precomputed",
        liana_dir=ROOT / "data/liana_cache/rosmap",
        metadata_csv=ROOT / "data/metadata_ROSMAP/metadata.csv",
    )
    confounds = counts_to_confounds(load_cell_counts(ROOT / "data/precomputed", subject_ids))
    wide = pd.read_parquet(CACHE)

    tested = pd.read_csv(ROOT / "outputs/canonical/ccc_moderation/per_channel.csv")
    tested = tested[tested["status"] == "ok"][
        ["source", "target", "ligand_complex", "receptor_complex"]
    ]
    keyed = wide.merge(tested, on=list(tested.columns), how="inner")
    rng = np.random.default_rng(SEED)
    sample = keyed.iloc[rng.choice(len(keyed), min(N_CHANNELS, len(keyed)), replace=False)]
    print(f"cohort n={len(subject_ids)}   sampled {len(sample)} tested channels")

    sid_cols = [c for c in wide.columns if c in set(subject_ids)]
    print(f"subject columns located: {len(sid_cols)}")
    size = confounds["log1p_total"].to_numpy()

    def run(cogn_vec):
        ps = []
        for _, row in sample.iterrows():
            x = row[sid_cols].to_numpy(dtype=float)
            got = fit_ccc_channel(
                cogn=cogn_vec, gpath=gpath, X=x,
                comp_s=confounds[f"log1p_{row['source']}"].to_numpy(),
                comp_t=confounds[f"log1p_{row['target']}"].to_numpy(),
                size=size, min_n=50,
            )
            ps.append(got["p_hc3"])
        p = np.asarray(ps, float)
        return p[np.isfinite(p)]

    obs = run(np.asarray(cogn, float))
    print(f"\nOBSERVED cognition:  n={obs.size}  mean {obs.mean():.4f}  "
          f"frac<0.05 {(obs < 0.05).mean():.4f}  KS {kstest(obs, 'uniform').statistic:.4f}")

    print("\nPERMUTED cognition (a genuine null):")
    allp = []
    for r in range(N_REPS):
        pr = np.random.default_rng(1000 + r).permutation(np.asarray(cogn, float))
        p = run(pr)
        allp.append(p)
        print(f"  rep {r}: n={p.size}  mean {p.mean():.4f}  frac<0.05 {(p < 0.05).mean():.4f}  "
              f"KS {kstest(p, 'uniform').statistic:.4f}")
    pooled = np.concatenate(allp)
    ks = kstest(pooled, "uniform")
    print(f"\n  POOLED: n={pooled.size}  mean {pooled.mean():.4f}  median {np.median(pooled):.4f}  "
          f"frac<0.05 {(pooled < 0.05).mean():.4f}  KS {ks.statistic:.4f} (p={ks.pvalue:.3g})")

    print("\n=== READING ===")
    if (pooled < 0.05).mean() > 0.075 or ks.statistic > 0.04:
        print("  p_hc3 stays LEFT-SHIFTED under a genuine null.")
        print("  => reading (B): the HC3 t-statistics are INFLATED. The observed shift is")
        print("     not evidence of widespread moderation, and no shuffle fix can repair it.")
    else:
        print("  p_hc3 becomes UNIFORM under a genuine null.")
        print("  => the parametric test IS calibrated, so the observed left shift reflects")
        print("     real widespread weak moderation rather than a modelling artifact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
