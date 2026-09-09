"""Per-visit collation: opt-in, padded, masked, and refusing what it cannot represent."""
from __future__ import annotations

import pytest
import torch

from src.data.collate import _collate_visits
from src.data.datasets import _visit_tensors


def _sample(sid: str, lags, targets):
    s = {"subject_id": sid}
    if lags is not None:
        s["visit_lag"] = torch.tensor(lags, dtype=torch.float32)
        s["visit_target"] = torch.tensor(targets, dtype=torch.float32)
    return s


def test_no_visit_keys_means_no_new_batch_keys():
    """The opt-in contract at the collate level: an arm without the target gets today's batch."""
    batch = [_sample("A", None, None), _sample("B", None, None)]
    assert _collate_visits(batch) == {}


def test_visit_tensors_returns_nothing_when_no_records_were_supplied():
    assert _visit_tensors(None, "A") == {}


def test_a_donor_missing_from_the_record_set_raises_rather_than_contributing_nothing():
    """A per-visit loss that silently skipped donors would score a cohort nobody chose."""
    with pytest.raises(KeyError, match="no visit record"):
        _visit_tensors({"A": ([0.1], [0.2])}, "B")


def test_padding_and_mask_reflect_each_donors_own_depth():
    batch = [
        _sample("A", [0.5], [1.0]),
        _sample("B", [0.2, 3.0, 7.5], [0.1, -0.2, 0.3]),
    ]
    out = _collate_visits(batch)
    assert out["visit_lag"].shape == (2, 3)
    assert out["visit_mask"].tolist() == [[True, False, False], [True, True, True]]
    assert out["visit_lag"][0].tolist() == pytest.approx([0.5, 0.0, 0.0])
    assert out["visit_target"][1].tolist() == pytest.approx([0.1, -0.2, 0.3])


def test_the_pad_value_is_not_a_sentinel_and_a_real_zero_lag_survives():
    """A visit AT death has lag exactly 0.0, which is also the pad value.

    Nothing downstream may infer validity from the value, and this is the case that would break a
    consumer that tried: donor A's single real visit is at lag 0.0 and its mask entry is True,
    while donor B's padded entry is at lag 0.0 and its mask entry is False.
    """
    batch = [_sample("A", [0.0], [0.4]), _sample("B", [1.0, 2.0], [0.1, 0.2])]
    out = _collate_visits(batch)
    assert out["visit_lag"][0, 0].item() == 0.0
    assert bool(out["visit_mask"][0, 0]) is True
    assert out["visit_lag"][1, 0].item() == 1.0
    assert bool(out["visit_mask"][0, 1]) is False


def test_a_batch_that_mixes_donors_with_and_without_visits_raises():
    """Half the cohort on the trajectory loss and half padded to nothing is not an arm."""
    batch = [_sample("A", [0.5], [1.0]), _sample("B", None, None)]
    with pytest.raises(KeyError, match="carry no visit_lag while others do"):
        _collate_visits(batch)


def test_a_donor_with_an_empty_visit_vector_is_refused_by_name():
    batch = [_sample("A", [], []), _sample("B", [1.0], [0.2])]
    with pytest.raises(ValueError, match="carries zero visits"):
        _collate_visits(batch)


def test_collate_for_hgt_passes_visits_through_without_disturbing_anything_else():
    """The integration point, on the collate the deployed dataloader actually uses."""
    from src.data.collate import collate_for_hgt

    def _full(sid, lags, targets):
        s = {
            "subject_id": sid,
            "pseudobulk": torch.zeros(3, 5),
            "cell_type_mask": torch.ones(3, dtype=torch.bool),
            "cell_counts": torch.ones(3, dtype=torch.long),
            "region_mask": torch.ones(2, dtype=torch.bool),
            "pathology": torch.zeros(3),
            "cognition": torch.zeros(1),
            "cell_data": torch.zeros(0, 5),
            "cell_offsets": torch.zeros(4, dtype=torch.long),
            "ccc_edge_index": torch.zeros(2, 0, dtype=torch.long),
            "ccc_edge_type": torch.zeros(0, dtype=torch.long),
            "ccc_edge_attr": torch.zeros(0, 4),
        }
        if lags is not None:
            s["visit_lag"] = torch.tensor(lags, dtype=torch.float32)
            s["visit_target"] = torch.tensor(targets, dtype=torch.float32)
        return s

    plain = collate_for_hgt([_full("A", None, None), _full("B", None, None)])
    assert "visit_lag" not in plain and "visit_mask" not in plain

    withv = collate_for_hgt([_full("A", [0.5], [1.0]), _full("B", [1.0, 2.0], [0.1, 0.2])])
    assert withv["visit_mask"].tolist() == [[True, False], [True, True]]
    # and every key the deployed batch carries is still there and unchanged
    for key in plain:
        assert key in withv
