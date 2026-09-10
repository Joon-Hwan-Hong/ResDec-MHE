"""The per-platform layout of the ante-mortem block, and the control that permutes its contents.

WHY THE LAYOUT IS READ AND NEVER WRITTEN DOWN. The deployed key carries five platforms at one
component each and a width of ten, and every one of those three numbers is a property of the file
rather than of the seam. A second rung using the full panels changes all three at once, so a reader
that hardcodes any of them silently mis-slices that block instead of failing on it.

WHAT THE CONTENT SHUFFLE HAS TO PRESERVE. The control exists to destroy the pairing between a donor
and their own blood and nothing else, so token count, mask structure, parameter count and optimiser
path have to be identical to the arm's. That means a donor's own coverage PATTERN survives, not just
its count: moving a somascan-only donor's row onto a metabolome-only donor would change which token
positions are unmasked and the control would then differ from the arm in two things at once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.serum_film import (
    content_shuffle_block,
    load_blood_token_layout,
    load_multiassay_film_block,
)
from tests.conftest import WORKTREE_ROOT

KEY = WORKTREE_ROOT / "outputs/canonical/antemortem_stacked_key_per_fold.npz"
pytestmark = pytest.mark.skipif(
    not Path(KEY).exists(), reason=f"{KEY} is not present in this checkout")


@pytest.fixture(scope="module")
def layout():
    return load_blood_token_layout(KEY)


@pytest.fixture(scope="module")
def subject_ids() -> list[str]:
    with np.load(KEY, allow_pickle=True) as z:
        return [str(s) for s in z["subject_ids"]]


def test_the_component_slices_sum_to_the_width_minus_one_bit_per_platform(layout):
    """Every column of the block is either a component of some platform or a platform's own bit."""
    components = sum(stop - start for start, stop in layout.slices)
    assert components == layout.width - len(layout.platforms)
    assert len(layout.slices) == len(layout.platforms) == len(layout.bit_index)


def test_no_slice_overlaps_a_missingness_bit(layout):
    covered = [i for start, stop in layout.slices for i in range(start, stop)]
    assert len(set(covered)) == len(covered)
    assert not set(covered) & set(layout.bit_index)
    assert sorted(covered + list(layout.bit_index)) == list(range(layout.width))


def test_the_layout_is_read_from_the_file_rather_than_assumed(layout):
    """The deployed key's own numbers, so a change in the file is a change in the layout."""
    with np.load(KEY, allow_pickle=True) as z:
        assert list(layout.platforms) == [str(p) for p in z["platforms"]]
        assert [stop - start for start, stop in layout.slices] == [
            int(k) for k in z["k_per_platform"]]
        assert list(layout.bit_index) == [int(b) for b in z["bit_index"]]
        assert layout.width == int(np.asarray(z["signature"]).shape[2])


def test_the_content_shuffle_preserves_every_donors_coverage_pattern(layout, subject_ids):
    block, _ = load_multiassay_film_block(KEY, 0, subject_ids)
    shuffled, digest = content_shuffle_block(block, layout, seed=42)
    assert set(shuffled) == set(block)
    bits = list(layout.bit_index)
    for sid in subject_ids:
        assert torch.equal(block[sid][bits], shuffled[sid][bits]), sid
    covered = sum(1 for v in block.values() if float(v[bits].min()) == 0.0)
    assert covered == sum(
        1 for v in shuffled.values() if float(v[bits].min()) == 0.0) == 346
    assert isinstance(digest, str) and len(digest) == 64


def test_the_content_shuffle_moves_the_values_of_most_covered_donors(layout, subject_ids):
    """A permutation that leaves a donor with their own row is a donor the control does not treat."""
    block, _ = load_multiassay_film_block(KEY, 0, subject_ids)
    shuffled, _ = content_shuffle_block(block, layout, seed=42)
    comps = [i for start, stop in layout.slices for i in range(start, stop)]
    moved = [sid for sid in subject_ids
             if not torch.equal(block[sid][comps], shuffled[sid][comps])]
    covered = [sid for sid in subject_ids
               if float(block[sid][list(layout.bit_index)].min()) == 0.0]
    assert len(moved) >= 1
    assert len(moved) >= 0.9 * len(covered), (
        f"only {len(moved)} of {len(covered)} covered donors changed row; a control that leaves "
        f"most donors paired with their own blood is not a content shuffle")


def test_an_uncovered_donor_keeps_an_all_zero_component_block(layout, subject_ids):
    block, _ = load_multiassay_film_block(KEY, 0, subject_ids)
    shuffled, _ = content_shuffle_block(block, layout, seed=42)
    comps = [i for start, stop in layout.slices for i in range(start, stop)]
    for sid in subject_ids:
        if float(block[sid][list(layout.bit_index)].min()) != 0.0:
            assert float(shuffled[sid][comps].abs().max()) == 0.0, sid


def test_the_digest_is_reproducible_from_the_seed_and_moves_with_it(layout, subject_ids):
    block, _ = load_multiassay_film_block(KEY, 0, subject_ids)
    a, da = content_shuffle_block(block, layout, seed=42)
    b, db = content_shuffle_block(block, layout, seed=42)
    _, dc = content_shuffle_block(block, layout, seed=21)
    assert da == db
    assert da != dc
    for sid in subject_ids:
        assert torch.equal(a[sid], b[sid])
