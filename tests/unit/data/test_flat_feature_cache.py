"""Guards for the flat-pseudobulk feature cache.

WHY IT EXISTS, measured 2026-08-13. `load_flat_features` does one `torch.load` per subject. The 516
`.pt` files have an apparent total of **46.5 GB** and the loader traverses essentially all of it
(syscall rchar 48.16 GB, so amplification 1.0x, each file read once) to produce a 516 x 148,335
float32 matrix of about **306 MB**. Every one of the 20 permutations in the T1 null paid that load for
a matrix that is IDENTICAL across permutations, because a permutation shuffles the TARGET.

TWO NUMBERS FROM THE FIRST WRITE-UP ARE RETRACTED, and both errors are instructive. "10 min 43 s per
load" was measured while both GPUs trained and another project saturated the box; quiet it is 18.6 to
24.3 s, so that was a fact about the machine, not the code. "3x read amplification" compared
read_bytes against `du -sh`, which reports DISK BLOCKS rather than the apparent bytes a reader
traverses; against the right denominator it is 1.0x and there is no re-read defect.

THE DANGEROUS FAILURE MODE IS NOT A SLOW CACHE, IT IS A STALE ONE: silently serving features that no
longer match `precomputed_dir` would corrupt every downstream number while looking fast and healthy.
So the cache carries a fingerprint of its source files and REFUSES itself on any mismatch rather than
trusting its own name. These tests exist mostly to pin that refusal.

The speedup must be value-preserving: this is a CACHING change, not a method change, so a cached load
must be `array_equal` to an uncached one, not merely close.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.feature_loaders import (
    build_flat_feature_cache,
    flat_cache_path,
    load_flat_features,
)


def _make_precomputed(tmp_path: Path, sids, dim: int = 8, seed: int = 0) -> Path:
    """Write minimal .pt files shaped like the real pseudobulk tensors."""
    d = tmp_path / "precomputed"
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for sid in sids:
        # flatten_pseudobulk consumes a dict with a pseudobulk matrix; a 2-D tensor
        # flattens to dim*rows, which is all these tests need.
        torch.save({"pseudobulk": torch.tensor(rng.normal(size=(2, dim)), dtype=torch.float32)},
                   d / f"{sid}.pt")
    return d


def test_cached_load_is_ARRAY_EQUAL_to_the_uncached_load(tmp_path):
    """The whole point: a caching change must not move any number."""
    sids = ["A", "B", "C"]
    d = _make_precomputed(tmp_path, sids)
    uncached = load_flat_features(d, sids)
    build_flat_feature_cache(d, sids)
    cached = load_flat_features(d, sids)
    assert set(cached) == set(uncached)
    for sid in sids:
        assert np.array_equal(cached[sid], uncached[sid]), f"{sid} differs through the cache"


def test_with_no_cache_the_behaviour_is_unchanged(tmp_path):
    """Opt-in by existence: every caller that never builds a cache keeps the old path."""
    sids = ["A", "B"]
    d = _make_precomputed(tmp_path, sids)
    assert not flat_cache_path(d).exists()
    out = load_flat_features(d, sids)
    assert set(out) == {"A", "B"}


def test_a_STALE_cache_is_refused_and_the_correct_values_are_returned(tmp_path):
    """THE defect this guards. If a .pt changes after the cache was built, serving the cache would
    feed stale features into every downstream number while looking fast and healthy."""
    sids = ["A", "B"]
    d = _make_precomputed(tmp_path, sids, seed=1)
    build_flat_feature_cache(d, sids)
    # Rewrite one subject with different values, which changes its size and/or mtime.
    torch.save({"pseudobulk": torch.full((2, 8), 99.0, dtype=torch.float32)}, d / "A.pt")

    out = load_flat_features(d, sids)
    assert np.allclose(out["A"], 99.0), "stale cache was served instead of the changed file"


def test_a_cache_covering_MORE_subjects_returns_only_the_requested_ones(tmp_path):
    sids = ["A", "B", "C", "D"]
    d = _make_precomputed(tmp_path, sids)
    build_flat_feature_cache(d, sids)
    out = load_flat_features(d, ["B", "D"])
    assert set(out) == {"B", "D"}


def test_a_cache_MISSING_a_requested_subject_does_not_silently_drop_it(tmp_path):
    """A partial cache must not look like a cohort that legitimately lacks those subjects: the
    caller intersects on what comes back, so a silent drop would shrink n without saying so."""
    sids = ["A", "B", "C"]
    d = _make_precomputed(tmp_path, sids)
    build_flat_feature_cache(d, ["A", "B"])          # cache built WITHOUT C
    out = load_flat_features(d, sids)
    assert set(out) == {"A", "B", "C"}, "subject absent from the cache was dropped instead of loaded"
    direct = load_flat_features(d, ["C"])
    assert np.array_equal(out["C"], direct["C"])


def test_a_genuinely_missing_pt_file_is_still_skipped_not_invented(tmp_path):
    """Pre-existing contract: missing .pt files are skipped with a warning, never fabricated."""
    sids = ["A", "B"]
    d = _make_precomputed(tmp_path, sids)
    build_flat_feature_cache(d, sids)
    out = load_flat_features(d, ["A", "B", "NOPE"])
    assert set(out) == {"A", "B"}


def test_the_cache_file_lives_beside_the_data_dir_not_inside_it(tmp_path):
    """Inside the directory it would be picked up by any glob over *.pt siblings and would change
    the fingerprint of the very tree it describes."""
    d = _make_precomputed(tmp_path, ["A"])
    p = flat_cache_path(d)
    assert p.parent == d.parent
    assert d.name in p.name
