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

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class BloodTokenLayout:
    """Where each platform's components and its missingness bit sit inside the block.

    Every field is read from the artifact. The deployed key carries five platforms at one component
    each in a block ten wide, and all three of those numbers belong to that file rather than to the
    seam: the full-panel rung changes the component count per platform, and a cohort with a
    different assay menu changes the platform count. A reader that writes any of them down
    mis-slices the next block instead of failing on it.
    """

    platforms: tuple[str, ...]
    slices: tuple[tuple[int, int], ...]
    bit_index: tuple[int, ...]
    width: int

    @property
    def n_platforms(self) -> int:
        return len(self.platforms)

    @property
    def component_columns(self) -> list[int]:
        """Every column that carries a value rather than a missingness bit."""
        return [i for start, stop in self.slices for i in range(start, stop)]


def load_blood_token_layout(path: Path | str) -> BloodTokenLayout:
    """The per-platform layout of an ante-mortem block, read from the npz that holds it.

    `component_slices`, `bit_index`, `platforms` and `k_per_platform` are the file's own record of
    how its `signature` array is laid out. They are cross-checked against each other and against the
    stored width here, so a block whose slices do not tile it raises at load rather than producing a
    token built from the wrong columns.
    """
    with np.load(Path(path), allow_pickle=True) as z:
        missing = [k for k in ("component_slices", "bit_index", "platforms", "k_per_platform",
                               "signature") if k not in z.files]
        if missing:
            raise KeyError(
                f"{path} carries no {missing}; a blood-token arm needs the per-platform layout, "
                f"which the stacked-key builder writes and the 8-component-per-platform block "
                f"does not")
        plats = tuple(str(p) for p in z["platforms"])
        slices = tuple((int(a), int(b)) for a, b in np.asarray(z["component_slices"]))
        bits = tuple(int(b) for b in np.asarray(z["bit_index"]))
        ks = [int(k) for k in np.asarray(z["k_per_platform"])]
        width = int(np.asarray(z["signature"]).shape[2])

    if not (len(plats) == len(slices) == len(bits) == len(ks)):
        raise ValueError(
            f"{path} disagrees with itself: {len(plats)} platforms, {len(slices)} slices, "
            f"{len(bits)} bits, {len(ks)} component counts")
    for p, (start, stop), k in zip(plats, slices, ks):
        if stop - start != k:
            raise ValueError(
                f"{path}: platform {p} has slice [{start}, {stop}) of width {stop - start} but "
                f"k_per_platform says {k}")
    covered = [i for start, stop in slices for i in range(start, stop)]
    if sorted(covered + list(bits)) != list(range(width)):
        raise ValueError(
            f"{path}: the {len(covered)} component columns and the {len(bits)} missingness bits do "
            f"not tile the block's {width} columns exactly once")
    return BloodTokenLayout(platforms=plats, slices=slices, bit_index=bits, width=width)


def content_shuffle_block(
    block: dict[str, torch.Tensor], layout: BloodTokenLayout, seed: int
) -> tuple[dict[str, torch.Tensor], str]:
    """Permute WHICH donor carries WHICH blood row, holding every donor's coverage pattern fixed.

    THIS IS THE ARM'S CONTROL AND THE ONE THING IT MAY NOT DO IS DIFFER IN TWO PLACES. Token count,
    mask structure, parameter count and optimiser path have to be identical to the arm's, so the
    permutation runs WITHIN each exact coverage pattern rather than over the cohort: a donor
    carrying metabolome and monocyte receives a row from another donor carrying metabolome and
    monocyte, and their missingness bits are untouched. Permuting across patterns would move which
    token positions are unmasked, and the control would then differ from the arm in the mask as well
    as in the pairing.

    WITHIN A PATTERN GROUP THE PERMUTATION IS A DERANGEMENT, so no covered donor keeps their own
    row by chance. A plain shuffle leaves about one donor per group paired with their own blood,
    which is treatment that did not happen in a control whose whole purpose is that it did not.
    Donors whose pattern is unique to them cannot be moved at all and keep their own row; they are
    counted in the digest's own record rather than hidden.

    Returns the permuted block and the sha256 of the permutation itself, so the run's output records
    which permutation it trained under rather than only that one happened.
    """
    ids = list(block)
    bits = list(layout.bit_index)
    patterns: dict[tuple[int, ...], list[int]] = {}
    for i, sid in enumerate(ids):
        key = tuple(int(v) for v in block[sid][bits].tolist())
        patterns.setdefault(key, []).append(i)

    rng = np.random.default_rng(seed)
    target_of = list(range(len(ids)))          # target_of[i] = row index donor i receives
    for key in sorted(patterns):
        rows = patterns[key]
        if len(rows) < 2:
            continue
        order = list(rng.permutation(rows))
        # A rotation of a shuffled group is a derangement of that group for any size >= 2.
        rotated = order[1:] + order[:1]
        for dst, src in zip(order, rotated):
            target_of[dst] = src

    comps = layout.component_columns
    out: dict[str, torch.Tensor] = {}
    for i, sid in enumerate(ids):
        v = block[sid].clone()
        v[comps] = block[ids[target_of[i]]][comps]
        out[sid] = v

    digest = hashlib.sha256(
        np.asarray(target_of, dtype=np.int64).tobytes()
        + b"|" + "\x00".join(ids).encode("utf-8")
    ).hexdigest()
    return out, digest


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


def load_multiassay_film_block(
    path: Path | str, fold: int, subject_ids: list[str]
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """`{subject id: [45] tensor}` for one fold, from all five ante-mortem platforms.

    THE REASON THIS EXISTS. Every earlier seam used the metabolome alone, 8 dimensions over 253
    donors, and three "no effect" results were written about ante-mortem blood on that basis. The
    cohort carries 346 donors with at least one assay across five platforms, so those seams were one
    experiment on one platform. This block is 5 x 8 components plus one missingness bit per platform.

    ABSENT COMPONENTS ARE ZERO-FILLED HERE AND ARE NaN ON DISK, AND BOTH ARE RIGHT. NaN on disk stops
    a mask-blind consumer inventing a donor at the cohort centre. Zero here is required because the
    encoder cannot take a NaN, and it is safe for the same reason it is safe for a missing age: FiLM
    initialises gamma=1 and beta=0, so a zero block is a near-identity no-op, and the platform's own
    bit is what asserts the absence.
    """
    z = np.load(Path(path), allow_pickle=True)
    sig, hp = np.asarray(z["signature"]), np.asarray(z["has_platform"])
    plats = [str(x) for x in z["platforms"]]
    ks = [int(k) for k in np.asarray(z["k_per_platform"])]
    ids = [str(s) for s in z["subject_ids"]]
    if fold >= sig.shape[0]:
        raise IndexError(f"{path} carries {sig.shape[0]} folds; fold {fold} was requested")
    width = sig.shape[2]
    if width != sum(ks) + len(plats):
        raise ValueError(f"{path} width {width} is not sum(k)={sum(ks)} plus one bit per "
                         f"platform ({len(plats)}); the layout is not what this reader assumes")
    pos = {s: i for i, s in enumerate(ids)}
    names = [f"{p}_{i}" for p, k in zip(plats, ks) for i in range(k)] + \
            [f"{p}_missing" for p in plats]
    out: dict[str, torch.Tensor] = {}
    for s in subject_ids:
        i = pos.get(s)
        if i is None:
            v = torch.zeros(width, dtype=torch.float32)
            v[-len(plats):] = 1.0        # absent from the file at all: every platform missing
        else:
            row = np.nan_to_num(sig[fold, i], nan=0.0)
            v = torch.as_tensor(row, dtype=torch.float32)
        out[s] = v
    return out, names

