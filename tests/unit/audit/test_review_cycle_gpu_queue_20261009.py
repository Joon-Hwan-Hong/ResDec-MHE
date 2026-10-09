"""The three 9 October GPU-queue analyses: the code each adds, each test failing on a named wrong version.

Blood content control (`build_blood_content_shuffled_precomputed.py`)
1. A shuffle across coverage patterns: the control would then differ from the arm in its mask.
2. A plain shuffle inside a pattern, leaving donors paired with their own blood by chance.
3. Blood crossing the fold split (a validation donor receiving a training donor's block).
4. Moving the mask or graph with the content, or moving only some of the content blocks.
5. A permutation seed that is not the datamodule's `seed x 1000 + fold`.

Edge zeroing (`review_cycle_edge_zeroing_20261009.py`)
6. Filtering the index but not the type/attribute arrays (pairing lost), or removing other families.
7. Counting edges per donor without the batch's node offsets.

Nested decline splits (`build_splits_slope468_nested.py`)
8. Re-carving the inner split, or letting a scored donor into selection.

Scorers
9. A contrast that is not arm minus reference, or a premium of the wrong sign.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def blood():
    return _load(ROOT / "scripts/resdec_mhe/resilience_ops/build_blood_content_shuffled_precomputed.py",
                 "build_blood_content_shuffled_precomputed")


@pytest.fixture(scope="module")
def edges():
    return _load(ROOT / "scripts/audit/review_cycle_edge_zeroing_20261009.py",
                 "review_cycle_edge_zeroing_20261009")


@pytest.fixture(scope="module")
def nested():
    return _load(ROOT / "scripts/audit/build_splits_slope468_nested.py", "build_splits_slope468_nested")


@pytest.fixture(scope="module")
def contrast():
    return _load(ROOT / "scripts/resdec_mhe/resilience_ops/blood_content_shuffle_contrast.py",
                 "blood_content_shuffle_contrast")


@pytest.fixture(scope="module")
def decline():
    return _load(ROOT / "scripts/audit/review_cycle_decline_nested_score_20261009.py",
                 "review_cycle_decline_nested_score_20261009")


def _masks():
    pats = {"A": [1, 1, 0, 0, 0], "B": [1, 0, 1, 0, 1], "C": [0, 1, 1, 1, 1], "U": [1, 1, 1, 1, 1]}
    ids, masks = [], {}
    for p, n in (("A", 6), ("B", 4), ("C", 2), ("U", 1)):
        for i in range(n):
            sid = f"R{p}{i}"
            ids.append(sid)
            masks[sid] = np.array(pats[p], dtype=bool)
    return ids, masks


# --- 1, 2, 5: the permutation ------------------------------------------------------------------
def test_sources_stay_in_pattern_and_derange(blood):
    ids, masks = _masks()
    src, _, info = blood.draw_sources(ids, masks, seed=blood.permutation_seed(42, 3))
    blood.check_sources(src, masks)
    for r, s in src.items():
        assert np.array_equal(masks[r], masks[s])
        assert (r != s) or r == "RU0"          # only the unique-pattern donor keeps its row
    assert src["RU0"] == "RU0"
    assert info["n_fixed_points"] == 1 and info["n_unique_pattern_donors"] == 1
    assert info["pattern_group_sizes"] == [6, 4, 2, 1]


def test_check_sources_rejects_wrong_permutations(blood):
    ids, masks = _masks()
    across = {sid: sid for sid in ids}
    across["RA0"], across["RB0"] = "RB0", "RA0"
    with pytest.raises(AssertionError, match="across coverage patterns"):
        blood.check_sources(across, masks)
    identity = {sid: sid for sid in ids}
    with pytest.raises(AssertionError, match="keeps its own blood"):
        blood.check_sources(identity, masks)


def test_permutation_seed_is_the_datamodules(blood):
    assert blood.permutation_seed(2000, 4) == 2000 * 1000 + 4
    ids, masks = _masks()
    a, _, _ = blood.draw_sources(ids, masks, seed=blood.permutation_seed(42, 0))
    b, _, _ = blood.draw_sources(ids, masks, seed=blood.permutation_seed(42, 0))
    c, _, _ = blood.draw_sources(ids, masks, seed=blood.permutation_seed(21, 0))
    assert a == b and a != c


# --- 3, 4: the written tree ----------------------------------------------------------------------
def _record(mask, value):
    pb = torch.full((5, 3), float(value))
    m = torch.as_tensor(mask, dtype=torch.bool)
    return {"pseudobulk": pb, "cell_type_mask": m, "cell_counts": m.float(),
            "region_mask": torch.ones(1, dtype=torch.bool),
            "ccc_edge_index": torch.tensor([[0, 1], [1, 0]]), "ccc_edge_type": torch.zeros(2, dtype=torch.long),
            "ccc_edge_attr": torch.ones(2, 1), "cell_data": pb.clone(),
            "cell_offsets": torch.arange(6), "cell_type_order": list("abcde"),
            "region_0_pseudobulk": pb.clone(), "available_regions": [0]}


def test_shuffled_record_moves_all_content_and_nothing_else(blood):
    m = np.array([1, 1, 0, 0, 0], bool)
    r, s = _record(m, 1.0), _record(m, 7.0)
    out = blood.shuffled_record(r, s)
    for k in blood.CONTENT_KEYS:
        assert torch.equal(out[k], s[k])
    for k in blood.FIXED_KEYS:
        assert out[k] is r[k]
    with pytest.raises(AssertionError, match="cell_type_mask"):
        blood.shuffled_record(r, _record(np.array([1, 0, 1, 0, 0], bool), 7.0))


def test_build_keeps_each_split_side_separate(blood, tmp_path):
    ids, masks = _masks()
    src_root = tmp_path / "src"
    (src_root / "fold0").mkdir(parents=True)
    for i, sid in enumerate(ids):
        torch.save(_record(masks[sid], i), src_root / "fold0" / f"{sid}.pt")
    val = ["RA0", "RA1", "RB0", "RB1", "RC0"]
    train = [s for s in ids if s not in val]
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"folds": [{"train": train, "val": val}]}))
    man = blood.build(src_root, tmp_path / "out", splits, (42,))
    run = man["runs"]["seed42_fold0"]
    for side, members in (("train", train), ("val", val)):
        assert set(run[side]["source_of"].values()) == set(members)
    value = {sid: i for i, sid in enumerate(ids)}
    for side in ("train", "val"):
        for r, s in run[side]["source_of"].items():
            got = torch.load(tmp_path / "out/seed42/fold0" / f"{r}.pt", weights_only=False)
            assert float(got["pseudobulk"][0, 0]) == value[s]
            assert torch.equal(got["cell_type_mask"], torch.as_tensor(masks[r]))
    # RC0 is alone in its pattern on the val side, RC1 alone on the train side
    assert run["val"]["source_of"]["RC0"] == "RC0"


# --- 6, 7: edge removal --------------------------------------------------------------------------
def _batch():
    # two donors, 31 nodes each; donor 1's node indices are offset by 31
    ei = torch.tensor([[0, 1, 2, 31, 32, 33, 34], [1, 2, 0, 32, 33, 34, 31]])
    et = torch.tensor([0, 2, 4, 0, 1, 4, 4])
    ea = torch.arange(7, dtype=torch.float32).view(7, 1)
    return {"ccc_edge_index": ei, "ccc_edge_type": et, "ccc_edge_attr": ea, "subject_ids": ["a", "b"]}


def test_drop_edge_families_keeps_pairing(edges):
    b = _batch()
    out = edges.drop_edge_families(b, (4,))
    assert out["ccc_edge_type"].tolist() == [0, 2, 0, 1]
    assert out["ccc_edge_attr"].view(-1).tolist() == [0.0, 1.0, 3.0, 4.0]
    assert out["ccc_edge_index"].tolist() == [[0, 1, 31, 32], [1, 2, 32, 33]]
    assert b["ccc_edge_type"].numel() == 7                       # input untouched
    assert edges.drop_edge_families(b, ())["ccc_edge_index"] is b["ccc_edge_index"]
    assert edges.drop_edge_families(b, tuple(range(5)))["ccc_edge_index"].shape == (2, 0)


def test_family_coverage_counts_donors_by_offset(edges):
    cov = edges.family_coverage([_batch()])
    assert cov["n_donors"] == 2
    assert cov["Secreted Signaling"]["donors_with_edges"] == 2
    assert cov["ECM-Receptor"]["donors_with_edges"] == 1
    assert cov["Cell-Cell Contact"]["donors_with_edges"] == 1
    assert cov["Novel/Uncharacterized"] == {"donors_with_edges": 2, "mean_edges_per_donor": 1.5}
    assert edges.INTERVENTIONS[-1] == ("All edges", (0, 1, 2, 3, 4))


# --- 8: nested decline splits --------------------------------------------------------------------
def _nested_and_slope():
    nested = {"train_val_pool": list("abcdefghij"), "metadata": {"seed": 1},
              "folds": [{"train": list("abcdef"), "val": list("gh"), "scored_val_from_canonical": list("ij")}]}
    slope = {"train_val_pool": list("abcdeghi"),
             "folds": [{"train": list("abcdegh"), "val": list("i")}]}
    return nested, slope


def test_nested_restriction_keeps_every_donor_in_place(nested):
    n, s = _nested_and_slope()
    out = nested.derive(n, s)
    f = out["folds"][0]
    assert f == {"train": list("abcde"), "val": list("gh"), "scored_val_from_canonical": ["i"]}
    assert out["metadata"]["n_excluded"] == 2


def test_nested_restriction_refuses_a_mismatched_cohort(nested):
    n, s = _nested_and_slope()
    s["folds"][0]["train"] = list("abcdeg")          # h dropped from slope training only
    with pytest.raises(AssertionError, match="training donors"):
        nested.derive(n, s)
    n, s = _nested_and_slope()
    s["folds"][0]["val"] = list("ih")                # a selection donor marked as scored
    with pytest.raises(AssertionError):
        nested.derive(n, s)


# --- 9: scorer arithmetic ------------------------------------------------------------------------
def test_contrast_is_arm_minus_reference(contrast):
    a = {"rho": np.array([0.4, 0.5, 0.6, 0.3])}
    b = {"rho": np.array([0.1, 0.1, 0.2, 0.2])}
    assert contrast.fold_contrast(a, b) == pytest.approx(0.3)


def test_premium_is_scored_minus_nested(decline):
    scored = {s: {"r2": [0.1, 0.1, 0.1, 0.1, 0.1]} for s in (42, 21)}
    nest = {s: {"r2": [0.05, 0.05, 0.05, 0.05, 0.05]} for s in (42, 21)}
    p = decline.premium(scored, nest)
    assert p["estimate"] == pytest.approx(0.05) and p["folds_scored_above_nested"] == 5
    assert decline.fisher_z_mean([0.2, 0.2]) == pytest.approx(0.2)


def test_a_partial_arm_is_not_scored(contrast, tmp_path):
    for f in contrast.FOLDS:
        for s in contrast.SEEDS:
            d = tmp_path / f"fold{f}_seed{s}" / f"fold{f}"
            d.mkdir(parents=True)
            if not (f == 2 and s == 67):
                (d / "summary.json").write_text("{}")
    assert not contrast.complete(tmp_path)          # fold4_seed2000 exists, fold2_seed67 does not
    (tmp_path / "fold2_seed67/fold2/summary.json").write_text("{}")
    assert contrast.complete(tmp_path)
    assert contrast.CONTRASTS["blood_contribution"] == ("observed_rerun", "content_shuffled")
