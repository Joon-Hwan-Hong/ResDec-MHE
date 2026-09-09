"""Ante-mortem serum as FiLM conditioning, so the encoder reads tissue in the light of the blood.

WHAT THIS IS FOR. Every serum result in the manuscript today is a regression fitted beside the deep
model: the metabolome correlates with the resilience target, and the two are compared at the end as
two finished scores. The model itself has never seen a living measurement. This puts the serum
signature into the FiLM vector that conditions the encoder, so the 64-dim donor representation is
FORMED with the blood rather than compared against it afterwards.

WHY FiLM IS THE NATIVE SEAM AND NOT AN AUXILIARY HEAD. The deployed metadata vector is APOE, sex and
age with an explicit missingness bit per field group, and FiLM modulates the encoder's output before
the head sees it. Partial coverage is what that missingness pattern exists for, which matters here:
253 of 516 donors carry a serum metabolome. The auxiliary-head route was tried and measured, and the
head never learned the signature on held-out donors in any of four configurations, which is what
pointed at feeding the blood in while the representation forms instead of hanging a decoder off one
already fitted for something else.

THE SIGNATURE IS ALREADY PER FOLD AND ALREADY LEAK-FREE. `serum_signature_per_fold.npz` holds
`[5, 516, k]` standardised within each fold's TRAINING donors, with a `[5, 516]` coverage mask. A
donor without serum gets a zero block and its missingness bit set, which is the same encoding the
metadata vector already uses for a missing age, and FiLM initialises gamma=1 beta=0 so a zero block
is a near-identity no-op rather than an asserted value.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def serum_field_names(k: int) -> list[str]:
    """The appended FiLM field names, mirroring `METADATA_FIELDS`'s value-then-missing shape."""
    return [f"serum_{i}" for i in range(k)] + ["serum_missing"]


def load_serum_film_block(
    path: Path | str, fold: int, subject_ids: list[str]
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """`{subject id: [k+1] tensor}` for one fold, plus the field names.

    The last entry is the missingness bit. A donor absent from the signature file, or present
    without serum, gets zeros and a 1.
    """
    z = np.load(Path(path), allow_pickle=True)
    sig, has = np.asarray(z["signature"]), np.asarray(z["has_serum"])
    ids = [str(s) for s in z["subject_ids"]]
    if fold >= sig.shape[0]:
        raise IndexError(f"{path} carries {sig.shape[0]} folds; fold {fold} was requested")
    k = int(sig.shape[2])
    pos = {s: i for i, s in enumerate(ids)}
    out: dict[str, torch.Tensor] = {}
    for s in subject_ids:
        v = torch.zeros(k + 1, dtype=torch.float32)
        i = pos.get(s)
        if i is None or not bool(has[fold, i]):
            v[k] = 1.0
        else:
            v[:k] = torch.as_tensor(sig[fold, i], dtype=torch.float32)
        out[s] = v
    return out, serum_field_names(k)
