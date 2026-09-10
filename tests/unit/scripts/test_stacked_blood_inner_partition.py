"""The inner split must be drawn once, because the null differs from the observation only in pairing.

WHY THIS FILE EXISTS. `stacked_blood_vs_model_representation.py` had no test of any kind, and it
carried a comment promising "A FIXED inner partition, drawn once and reused for the observation and
every permuted draw, so the null differs from the observation only in the donor pairing and not in
the split" while drawing that split inside the per-draw function. `rng_inner` is one generator, so
every call advanced it and every draw got a different split. The two observed statistics rested on
different partitions from each other, and the null carried split variance the observation did not.

THE GUARD IS IN TWO PARTS BECAUSE THE PROPERTY HAS TWO HALVES. `fixed_inner_partition` has to return
a real partition, and the per-draw function has to not draw one of its own. The second half is a
source check for the same reason the sibling temporal producer's is: the drawing happened inside a
closure, and a closure's behaviour across thousands of calls is what no unit call can observe.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "scripts/connection/modalities/stacked_blood_vs_model_representation.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("stacked_blood_probe", SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_every_donor_lands_in_exactly_one_inner_group(mod):
    folds = np.array([0] * 40 + [1] * 40)
    part = mod.fixed_inner_partition(folds, np.random.default_rng(7), 5)
    for f in (0, 1):
        seen = np.concatenate(part[f])
        assert sorted(seen.tolist()) == np.flatnonzero(folds == f).tolist(), (
            "the inner split is not a partition of that fold's donors")


def test_a_fold_too_small_returns_none_rather_than_a_degenerate_split(mod):
    folds = np.array([0] * 40 + [1] * 5)
    part = mod.fixed_inner_partition(folds, np.random.default_rng(7), 5)
    assert part[1] is None
    assert part[0] is not None


def test_the_split_is_drawn_once_and_never_inside_the_per_draw_function(mod):
    """The defect this file exists for: a split drawn where it is USED advances the generator.

    Reading it from the source is the only way to see it. A single call cannot distinguish one
    partition reused from a fresh partition drawn, and the failure only shows across the thousands
    of calls the permutation loop makes.
    """
    body = SRC.read_text()
    directed = re.search(r"\n    def _directed\(.*?\n    def _directed_stat", body, re.S)
    assert directed, "could not locate _directed; this guard must be re-pointed, never deleted"
    assert "permutation(" not in directed.group(0), (
        "_directed draws its own split, so every permuted draw and each of the two observed "
        "statistics runs on a different partition, which is exactly what the module's own comment "
        "says the design avoids")
    # The module permutes in three places: the inner split, and the two nulls' donor draws. Only
    # the split is an `array_split`, so counting that counts the number of places a split is built.
    assert body.count("array_split(") == 1, (
        "an inner split is built in more than one place, so it is not the fixed one this design "
        "requires")
    assert "def fixed_inner_partition" in body.split("array_split(")[0][-900:], (
        "the one split is built somewhere other than fixed_inner_partition")


def test_the_same_generator_seed_gives_the_same_partition(mod):
    folds = np.array([0] * 40 + [1] * 40)
    a = mod.fixed_inner_partition(folds, np.random.default_rng(11), 5)
    b = mod.fixed_inner_partition(folds, np.random.default_rng(11), 5)
    for f in (0, 1):
        for ga, gb in zip(a[f], b[f]):
            assert ga.tolist() == gb.tolist()
