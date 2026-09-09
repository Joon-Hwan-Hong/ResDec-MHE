"""The per-visit trajectory target producer, on a hand-built cohort with known answers.

The fixture is synthetic and tiny so every number below is derived by hand rather than read off a
run. Two properties carry the arm and each has a test that a plausible wrong implementation fails:

  * the target is the composite minus a pathology-expected LINE, evaluated at the visit's own lag,
    so the rate half of the subtraction must actually depend on the lag;
  * the floor's permutation happens AFTER the subtraction. Permuting first would leave the
    pathology line's own time term paired to the reported lag, which hands the floor a real
    within-donor time signal that has nothing to do with the trajectory and blunts the very
    comparison the floor exists for.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts.resdec_mhe.cogn_residual.compute_trajectory_target import main as produce

N_DONORS = 24
VISITS = [1, 2, 3, 4, 5, 6]  # cycled, so the cohort spans the 1-visit and deep cases


@pytest.fixture
def cohort(tmp_path):
    """A cohort whose visits, ages and pathology are all known, written where the producer looks."""
    rng = np.random.default_rng(0)
    ids = [f"D{i:03d}" for i in range(N_DONORS)]
    n_visits = {sid: VISITS[i % len(VISITS)] for i, sid in enumerate(ids)}

    age_death = {sid: 80.0 + i * 0.5 for i, sid in enumerate(ids)}
    rows = []
    for i, sid in enumerate(ids):
        n = n_visits[sid]
        for v in range(n):
            fu = float(v * 1.5)
            rows.append({
                "projid": 1000 + i,
                "fu_year": fu,
                "age_at_visit": age_death[sid] - (n - 1) * 1.5 + fu,
                "cogn_global": float(rng.normal(0.0, 1.0)),
            })
    long_csv = tmp_path / "long.csv"
    pd.DataFrame(rows).to_csv(long_csv, index=False)

    clinical_csv = tmp_path / "clinical.csv"
    pd.DataFrame({"projid": [1000 + i for i in range(N_DONORS)],
                  "individualID": ids}).to_csv(clinical_csv, index=False)

    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    pd.DataFrame({
        "ROSMAP_IndividualID": ids,
        "age_death": [age_death[s] for s in ids],
        "cogn_global": rng.normal(0.0, 1.0, N_DONORS),
        "gpath": rng.uniform(0.0, 2.0, N_DONORS),
        "cvda_4gp2": rng.integers(0, 4, N_DONORS).astype(float),
    }).to_csv(meta_dir / "metadata.csv", index=False)

    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps({
        "train_val_pool": ids,
        "folds": [{"train": ids[:16], "val": ids[16:]}],
    }))
    return {
        "ids": ids, "n_visits": n_visits, "long": long_csv,
        "clinical": clinical_csv, "meta": meta_dir, "splits": splits_path,
        "tmp": tmp_path,
    }


def _run(cohort, out_dir, extra=()):
    argv = [
        "--variant-name", "test",
        "--axes", "gpath", "cvda_4gp2",
        "--metadata-path", str(cohort["meta"]),
        "--splits-path", str(cohort["splits"]),
        "--long-csv", str(cohort["long"]),
        "--clinical-csv", str(cohort["clinical"]),
        "--out-dir", str(out_dir),
        *extra,
    ]
    assert produce(argv) == 0
    return np.load(out_dir / "trajectory_target_fold0.npz", allow_pickle=True)


def _by_donor(z):
    sids = [str(s) for s in z["subject_ids"]]
    off = z["visit_offsets"]
    return {
        sid: (z["visit_lag"][int(off[i]):int(off[i + 1])],
              z["visit_target"][int(off[i]):int(off[i + 1])])
        for i, sid in enumerate(sids)
    }


def test_every_donor_and_every_visit_is_carried(cohort, tmp_path):
    """Including the one-visit donors the decline arm has to drop."""
    z = _run(cohort, tmp_path / "out")
    per = _by_donor(z)
    assert set(per) == set(cohort["ids"])
    for sid, (lag, target) in per.items():
        assert len(lag) == cohort["n_visits"][sid]
        assert len(target) == cohort["n_visits"][sid]
    assert int(z["visit_offsets"][-1]) == sum(cohort["n_visits"].values())
    assert np.isfinite(z["visit_target"]).all()
    assert np.isfinite(z["visit_lag"]).all()


def test_a_donor_with_one_visit_still_gets_a_pathology_expected_rate(cohort, tmp_path):
    """The rate FIT needs a slope; the rate PREDICTION needs only the pathology columns.

    Donors with fewer than three visits have no slope, so their own residual rate is NaN, and the
    expectation applied to them is finite anyway. That asymmetry is the mechanism by which this arm
    covers donors the decline arm cannot.
    """
    z = _run(cohort, tmp_path / "out")
    assert np.isfinite(z["expected_rate"]).all()
    shallow = [i for i, s in enumerate(str(x) for x in z["subject_ids"])
               if cohort["n_visits"][s] < 3]
    assert shallow, "fixture must contain donors below the slope threshold"
    assert np.isnan(z["rate_target"][shallow]).all()
    deep = [i for i in range(len(z["subject_ids"])) if i not in shallow]
    assert np.isfinite(z["rate_target"][deep]).all()


def test_the_target_is_a_line_and_not_a_constant_subtraction(cohort, tmp_path):
    """Reconstruct the target by hand from the stored expectations and the stored lags.

    An implementation that subtracts a single death-time expectation at every lag, which is the flat
    construction the existing temporal producer uses, drops the ``+ expected_rate * lag`` term and
    fails here for every donor whose visits are not all at lag zero.
    """
    z = _run(cohort, tmp_path / "out")
    sids = [str(s) for s in z["subject_ids"]]
    off = z["visit_offsets"]
    e_level = dict(zip(sids, z["expected_level"]))
    e_rate = dict(zip(sids, z["expected_rate"]))
    comp = z["visit_composite"]
    for i, sid in enumerate(sids):
        lo, hi = int(off[i]), int(off[i + 1])
        lag = z["visit_lag"][lo:hi]
        want = comp[lo:hi] - (e_level[sid] - e_rate[sid] * lag)
        assert z["visit_target"][lo:hi] == pytest.approx(want, abs=1e-5)


def test_the_stored_lag_is_years_before_death_and_never_negative(cohort, tmp_path):
    z = _run(cohort, tmp_path / "out")
    assert float(z["visit_lag"].min()) >= 0.0


# --------------------------------------------------------------------------------------------
# The floor, and the order that makes it a floor
# --------------------------------------------------------------------------------------------
def test_the_floor_permutes_the_lags_and_leaves_every_target_value_untouched(cohort, tmp_path):
    """THE ORDER IS THE TEST. Permuting BEFORE the subtraction fails both assertions.

    Permuting after the target is built moves only which target value belongs to which time, so the
    target vector is element-wise IDENTICAL to the real arm's and the lag vector is a permutation of
    the real one. An implementation that permutes the composites first, then subtracts the
    pathology line at the reported lag, changes the target values and leaves the pathology line's
    own time term correctly paired, which is exactly the contamination this order avoids.
    """
    real = _run(cohort, tmp_path / "real")
    floor = _run(cohort, tmp_path / "floor", extra=["--permute-lags-within-donor"])

    assert bool(real["lags_permuted_within_donor"]) is False
    assert bool(floor["lags_permuted_within_donor"]) is True

    assert np.array_equal(real["visit_target"], floor["visit_target"])
    assert np.array_equal(real["visit_offsets"], floor["visit_offsets"])

    r, f = _by_donor(real), _by_donor(floor)
    moved = 0
    for sid in r:
        assert sorted(r[sid][0].tolist()) == pytest.approx(sorted(f[sid][0].tolist()))
        assert np.array_equal(r[sid][1], f[sid][1])
        if not np.array_equal(r[sid][0], f[sid][0]):
            moved += 1
    assert moved > 0, "the permutation moved no donor's lags, so the floor is the arm"


def test_the_floor_preserves_each_donors_mean_target_exactly(cohort, tmp_path):
    """Which is why the floor's LEVEL output is expected to survive while its rate is not.

    A floor whose level also collapses would have broken more than the trajectory, and its result
    would be uninterpretable in either direction. The manipulation is checked here rather than
    assumed at reading time.
    """
    real = _by_donor(_run(cohort, tmp_path / "real"))
    floor = _by_donor(_run(cohort, tmp_path / "floor", extra=["--permute-lags-within-donor"]))
    for sid in real:
        assert float(real[sid][1].mean()) == pytest.approx(float(floor[sid][1].mean()), abs=1e-7)


def test_the_floor_seed_is_recorded_and_changes_the_permutation(cohort, tmp_path):
    a = _run(cohort, tmp_path / "a", extra=["--permute-lags-within-donor", "--permute-seed", "1"])
    b = _run(cohort, tmp_path / "b", extra=["--permute-lags-within-donor", "--permute-seed", "2"])
    assert int(a["permute_seed"]) == 1 and int(b["permute_seed"]) == 2
    assert not np.array_equal(a["visit_lag"], b["visit_lag"])


def test_the_rate_cache_is_written_in_the_deployed_scalar_format(cohort, tmp_path):
    """So the existing TabPFN and RF base builders consume it with no change to either."""
    out = tmp_path / "out"
    rate = tmp_path / "rate"
    _run(cohort, out, extra=["--rate-cache-dir", str(rate)])
    z = np.load(rate / "residual_target_fold0.npz", allow_pickle=True)
    assert {"subject_ids", "target", "alpha", "fold"} <= set(z.files)
    assert len(z["subject_ids"]) == N_DONORS
    summary = json.loads((rate / "summary.json").read_text())
    assert summary["axes"] == ["gpath", "cvda_4gp2"]
    assert summary["n_donors_with_a_slope"] < N_DONORS
