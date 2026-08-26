"""How collinear is the CCC channel matrix, in ROSMAP and in SEA-AD MTG?

The SEA-AD MTG probe returned every channel with a POSITIVE moderation coefficient
against 69.6% positive on ROSMAP, and the permutation null was shown to be sound
(38-42% of permuted betas are negative at the production stratum count). A remaining
candidate mechanism is that the SEA-AD channel matrix is far more collinear than
ROSMAP's, so its channels carry many fewer independent tests than their count suggests.

A bare "PC1 explains 39.0% on MTG" answers nothing without a ROSMAP number measured the
same way, and "the same way" is not "the same code": the PC1 variance share of ANY
matrix rises as the subject count falls, and ROSMAP has 516 subjects against MTG's 81.
A ROSMAP number at n=516 would therefore be lower than MTG's whether or not SEA-AD is
more collinear, so it bounds nothing. The arm that answers the question is ROSMAP
SUBSAMPLED to MTG's subject count, at a matched channel count.

RETENTION RULE, stated once and applied identically to both cohorts:
  1. drop subjects missing more than half their channels (these are donors with almost
     no detected communication; in ROSMAP a handful are missing EVERY channel, which is
     why a channel-first rule retains nothing there),
  2. keep channels finite across every retained subject and with nonzero variance.
What each cohort keeps under the rule is reported, not buried.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CACHES = {
    "ROSMAP": Path(".scratchpad/ccc_seam/final/_assembled.parquet"),
    "SEAAD_MTG": Path(".scratchpad/ccc_seam/seaad_mtg_probe/_assembled.parquet"),
}
MAX_SUBJECT_MISSING = 0.5
N_DRAWS = 20
N_CHAN_TARGET = 500
SEED = 42


def load_matrix(path: Path) -> pd.DataFrame:
    """subjects x channels, through the producer's own reader contract."""
    from scripts.resdec_mhe.resilience_ops.run_ccc_moderation import (
        _CACHE_N_DETECTED, _CACHE_N_USED, _CHANNEL_KEYS,
    )

    cache = pd.read_parquet(path).set_index(_CHANNEL_KEYS)
    cache.pop(_CACHE_N_DETECTED)
    cache.pop(_CACHE_N_USED)
    return cache.T


def retain(arr: np.ndarray) -> np.ndarray:
    finite = np.isfinite(arr)
    keep_sub = (1.0 - finite.mean(axis=1)) <= MAX_SUBJECT_MISSING
    sub = arr[keep_sub]
    keep_chan = np.isfinite(sub).all(axis=0) & (sub.std(axis=0) > 0.0)
    return sub[:, keep_chan]


def collinearity(block: np.ndarray) -> tuple[float, float]:
    """median |r| over channel pairs, and PC1's share of total variance."""
    z = (block - block.mean(axis=0)) / block.std(axis=0)
    corr = (z.T @ z) / block.shape[0]
    iu = np.triu_indices(corr.shape[0], k=1)
    med_abs_r = float(np.median(np.abs(corr[iu])))
    # PC1 of the CORRELATION matrix, so the share is not driven by scale differences
    # between channels. Eigenvalues of a p x p correlation matrix sum to p.
    ev = np.linalg.eigvalsh(corr)
    p = corr.shape[0]
    # Participation ratio of the eigenvalue spectrum: the number of channels an
    # UNCORRELATED matrix would need to carry this much spread. It converts a
    # collinearity share into the quantity the sign question actually needs, namely
    # how many independent tests the channel count is worth.
    n_eff = float(ev.sum() ** 2 / (ev ** 2).sum())
    return med_abs_r, float(ev[-1] / p), n_eff


def sweep(block: np.ndarray, n_sub: int, n_chan: int, rng) -> tuple[list, list, list]:
    meds, pc1s, neffs = [], [], []
    for _ in range(N_DRAWS):
        rows = rng.choice(block.shape[0], size=n_sub, replace=False)
        cols = rng.choice(block.shape[1], size=n_chan, replace=False)
        sel = block[np.ix_(rows, cols)]
        sel = sel[:, sel.std(axis=0) > 0.0]
        m, p, n_eff = collinearity(sel)
        meds.append(m)
        pc1s.append(p)
        neffs.append(n_eff)
    return meds, pc1s, neffs


def _report(label: str, meds: list, pc1s: list, neffs: list) -> None:
    print(f"  {label:38s} median|r| {np.median(meds):.4f} "
          f"[{np.min(meds):.4f}, {np.max(meds):.4f}]   "
          f"PC1 {100*np.median(pc1s):5.1f}% "
          f"[{100*np.min(pc1s):.1f}, {100*np.max(pc1s):.1f}]   "
          f"n_eff {np.median(neffs):6.1f} of {N_CHAN_TARGET}")


def main() -> int:
    blocks = {}
    for name, path in CACHES.items():
        arr = load_matrix(path).to_numpy(dtype=float)
        block = retain(arr)
        blocks[name] = block
        print(f"=== {name} ===")
        print(f"  raw {arr.shape[0]} subjects x {arr.shape[1]} channels")
        print(f"  retained {block.shape[0]} subjects x {block.shape[1]} channels")
    print()

    n_sub = min(b.shape[0] for b in blocks.values())
    n_chan = min(min(b.shape[1] for b in blocks.values()), N_CHAN_TARGET)
    print(f"matched draw: {n_sub} subjects x {n_chan} channels, "
          f"{N_DRAWS} draws, seed {SEED}\n")

    rng = np.random.default_rng(SEED)
    for name, block in blocks.items():
        _report(f"{name} @ matched {n_sub}x{n_chan}",
                *sweep(block, n_sub, n_chan, rng))

    # The native arm is reported too, so the dimension effect is visible rather than
    # asserted: if ROSMAP-at-516 and ROSMAP-at-81 differ, that difference is exactly
    # the reason the matched arm is the one that bounds the SEA-AD number.
    ros = blocks["ROSMAP"]
    _report(f"ROSMAP @ native {ros.shape[0]}x{n_chan}",
            *sweep(ros, ros.shape[0], n_chan, rng))
    return 0


if __name__ == "__main__":
    sys.exit(main())
