"""How many INDEPENDENT dimensions do MTG's 7,497 cell-communication channels actually occupy?

D484 gave a rank BOUND (at most n_donors) and D486 retracted the reassurance attached to it. The
bound says "not more than 81". It does not say how many are really there. This script measures it.

Method. The channel matrix is subjects x channels. Standardise each channel across subjects, then
take the SVD. The non-zero eigenvalues of the M x M channel correlation matrix are the squared
singular values divided by (n - 1); the remaining M - rank eigenvalues are exactly zero. So the full
spectrum is recoverable from an SVD of an 81 x 7497 matrix, which is instant, instead of forming and
diagonalising a 7497 x 7497 matrix, which is not.

Two published estimators of the effective number of independent tests, both computed on that
spectrum:

  Li and Ji (2005)      Meff = sum_i [ I(|lambda_i| >= 1) + (|lambda_i| - floor(|lambda_i|)) ]
  Cheverud and Nyholt   Meff = 1 + (M - 1) * (1 - Var(lambda) / M)

Neither is a significance test. They estimate how many independent hypotheses a correlated set is
worth, which is the quantity needed to say whether "2,039 significant channels" is 2,039 findings or
a much smaller number counted repeatedly.

This does NOT re-test anything and cannot rescue or refute D470's 2,039. EXP-092 separately showed
MTG's permutation null is miscalibrated (p_perm median 0.1019 against an expected 0.5), and a
miscalibrated null is not fixed by counting dimensions.

WHY THIS FILE MOVED, 2026-09-09. It lived in `.scratchpad/ccc_manifest/`, which `.gitignore:13`
excludes and which tracks zero files, while Results paragraph 49 leans on its `top_eigenvalue_share`
to say a single component carried most of the variance. A number a manuscript cites cannot come from
an untracked producer writing an untracked artifact beside itself: nothing reproduces it, the number
ledger cannot point at it, and a workspace move would take both. The producer and its output are
unchanged in every other respect.

RUN: .venv/bin/python -u scripts/audit/effective_channel_independence.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE_N_DETECTED = "__n_detected__"
CACHE_N_USED = "__n_used__"
OUT = ROOT / "outputs/canonical/effective_independence.json"

ARMS = {
    "seaad_copath_MTG": ROOT / "outputs/replication/seaad_copath/ccc_moderation/MTG",
    "seaad_uncorrected_MTG": ROOT / "outputs/replication/seaad/ccc_moderation/MTG",
    "rosmap_shipped": ROOT / "outputs/canonical/ccc_moderation",
}


def spectrum(X: np.ndarray) -> np.ndarray:
    """Full eigenvalue spectrum of the channel correlation matrix, length = n_channels.

    X is subjects x channels, already restricted to complete rows/columns. Channels with zero
    variance are dropped by the caller, so every column standardises.
    """
    n, m = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    sd = Xc.std(axis=0, ddof=1)
    Xs = Xc / sd
    sv = np.linalg.svd(Xs, compute_uv=False)
    eig = (sv**2) / (n - 1)
    full = np.zeros(m, dtype=float)
    full[: eig.size] = eig
    return full


def li_ji(eig: np.ndarray) -> float:
    a = np.abs(eig)
    return float(np.sum((a >= 1.0).astype(float) + (a - np.floor(a))))


def cheverud_nyholt(eig: np.ndarray) -> float:
    m = eig.size
    return float(1.0 + (m - 1) * (1.0 - np.var(eig, ddof=1) / m))


def analyse(name: str, d: Path) -> dict | None:
    pq = d / "_assembled.parquet"
    pc = d / "per_channel.csv"
    if not pq.exists() or not pc.exists():
        return {"skipped": f"missing inputs under {d}"}

    # The cache stores channel ROWS: the four key columns, then one column per subject, then the
    # two count columns. Verified against the file rather than assumed from the docstring.
    keys = ["source", "target", "ligand_complex", "receptor_complex"]
    t = pd.read_parquet(pq)
    subject_cols = [c for c in t.columns if c not in keys + [CACHE_N_DETECTED, CACHE_N_USED]]
    t = t.set_index(keys)

    res = pd.read_csv(pc, low_memory=False)
    tested = res[~res["status"].isin(["too_sparse", "too_few_subjects"])]
    with_null = res[np.isfinite(res["p_perm"].to_numpy(dtype=float))]

    # Restrict to the channels that actually carried a test, then to complete data.
    want = pd.MultiIndex.from_frame(with_null[keys])
    keep = t.index.intersection(want)
    X = t.loc[keep, subject_cols].to_numpy(dtype=float).T  # subjects x channels
    subj_ok = ~np.isnan(X).any(axis=1)
    X = X[subj_ok]
    var_ok = np.nanstd(X, axis=0) > 0
    X = X[:, var_ok]

    n, m = X.shape
    if n < 5 or m < 5:
        return {"skipped": f"too small after filtering: {n} subjects x {m} channels"}

    eig = spectrum(X)
    tot = eig.sum()
    csum = np.cumsum(np.sort(eig)[::-1])
    def n_for(frac: float) -> int:
        return int(np.searchsorted(csum, frac * tot) + 1)

    return {
        "dir": str(d),
        "n_channels_in_per_channel": int(len(res)),
        "n_tested": int(len(tested)),
        "n_with_finite_p_perm": int(len(with_null)),
        "matrix_used": {"n_subjects": int(n), "n_channels": int(m)},
        "rank_bound_min_n_minus_1_m": int(min(n - 1, m)),
        "n_eigen_above_1": int((eig >= 1.0).sum()),
        "meff_li_ji": round(li_ji(eig), 2),
        "meff_cheverud_nyholt": round(cheverud_nyholt(eig), 2),
        "n_components_for_50pct_variance": n_for(0.50),
        "n_components_for_80pct_variance": n_for(0.80),
        "n_components_for_95pct_variance": n_for(0.95),
        "top_eigenvalue_share": round(float(eig.max() / tot), 4),
        "top5_eigenvalue_share": round(float(np.sort(eig)[::-1][:5].sum() / tot), 4),
    }


def main() -> None:
    report: dict[str, object] = {}
    for name, d in ARMS.items():
        try:
            report[name] = analyse(name, d)
        except Exception as exc:  # record rather than abort the other arms
            report[name] = {"error": f"{type(exc).__name__}: {exc}"}
        print(name, json.dumps(report[name], indent=2), flush=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
