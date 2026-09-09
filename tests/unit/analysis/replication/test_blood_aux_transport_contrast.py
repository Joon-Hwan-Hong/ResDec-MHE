"""The contrast must take its base from the base transport, not from the arm's own npz.

WHY THIS TEST EXISTS. The full-stack driver reuses the `compute_outer` schema, whose prediction
field is called `y_tabpfn`, and writes the fold-ensemble COMPOSITE into it. Reading that field as
the base term is a defect that hides: every arm then appears to carry its own base, the arms look
unpaired on a quantity they actually share, and the composite reproduces the "base" exactly because
they are the same array. Nothing raises and every number that follows is wrong.

So the property under test is that `fold_residuals` is the composite minus the base loaded from the
Phase-2 base transport, on a fixture where the two differ.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.resdec_mhe.resilience_ops import blood_aux_transport_contrast as mod

DONORS = ["D1", "D2", "D3", "D4"]
N_FOLDS = 3


def _write_base(root, donor_order):
    """A base transport whose donor order differs from the arm's, so the gather is exercised."""
    base = root / "raw"
    base.mkdir(parents=True)
    values = {}
    for f in range(N_FOLDS):
        vals = np.arange(len(donor_order), dtype=float) + 10.0 * f
        np.savez(base / f"tabpfn_outer_fold{f}.npz",
                 val_subject_ids=np.array(donor_order, dtype=object),
                 y_tabpfn=vals, sigma_tabpfn=np.ones(len(donor_order)),
                 y_true=np.zeros(len(donor_order)))
        values[f] = dict(zip(donor_order, vals))
    return values


def _write_arm(path, composites, y_true):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path,
             val_subject_ids=np.array(DONORS, dtype=object),
             y_true=np.asarray(y_true, dtype=np.float32),
             # Deliberately NOT the base: this is the field the driver fills with the composite.
             y_tabpfn=np.asarray(composites, dtype=np.float32).mean(axis=0),
             sigma_tabpfn=np.ones(len(DONORS), dtype=np.float32),
             fold_composites=np.asarray(composites, dtype=np.float32))


@pytest.fixture
def planted(tmp_path, monkeypatch):
    # The base is listed in a different donor order than the arm, so a positional read would give
    # the wrong values rather than merely the wrong array.
    base_values = _write_base(tmp_path / "base", list(reversed(DONORS)))
    monkeypatch.setattr(mod, "BASE_DIR", tmp_path / "base")
    composites = np.array([[base_values[f][d] + 0.5 * (i + 1) for i, d in enumerate(DONORS)]
                           for f in range(N_FOLDS)])
    arm = tmp_path / "arm/raw/composite_faithful/ensemble.npz"
    _write_arm(arm, composites, y_true=[1.0, 2.0, 3.0, 4.0])
    return arm, composites, base_values


def test_the_residual_is_the_composite_minus_the_base_transport(planted):
    arm, composites, base_values = planted
    loaded = mod.load_arm(arm)

    expected_base = np.array([[base_values[f][d] for d in DONORS] for f in range(N_FOLDS)])
    np.testing.assert_allclose(loaded["base"], expected_base)
    np.testing.assert_allclose(loaded["fold_residuals"], composites - expected_base, atol=1e-6)
    # The planted residual is a per-donor ramp, which the arm npz's own `y_tabpfn` field cannot
    # produce; recovering it is what shows the base came from the base transport.
    np.testing.assert_allclose(loaded["fold_residuals"][0], [0.5, 1.0, 1.5, 2.0], atol=1e-6)


def test_a_donor_missing_from_the_base_raises_rather_than_scoring_a_partial_set(planted, tmp_path):
    arm, composites, _ = planted
    short = tmp_path / "short/raw"
    short.mkdir(parents=True)
    for f in range(N_FOLDS):
        np.savez(short / f"tabpfn_outer_fold{f}.npz",
                 val_subject_ids=np.array(DONORS[:-1], dtype=object),
                 y_tabpfn=np.zeros(len(DONORS) - 1), sigma_tabpfn=np.ones(len(DONORS) - 1),
                 y_true=np.zeros(len(DONORS) - 1))
    mod.BASE_DIR = tmp_path / "short"
    with pytest.raises(KeyError):
        mod.load_arm(arm)


def test_the_seeded_generator_does_not_depend_on_what_ran_before_it():
    """Two labels give different streams and the same label gives the same one, in any order.

    A shared generator makes a bootstrap interval depend on how many draws preceded it, so adding an
    arm silently moves an interval computed on unchanged data.
    """
    first = mod.seeded("arm-a").integers(0, 100, 5)
    _ = mod.seeded("arm-b").integers(0, 100, 500)
    again = mod.seeded("arm-a").integers(0, 100, 5)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, mod.seeded("arm-b").integers(0, 100, 5))

