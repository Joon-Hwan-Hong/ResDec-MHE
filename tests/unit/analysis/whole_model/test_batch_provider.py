"""Real-data tests for the SEA-AD whole-model interpretability batch provider.

These assert that ``build_seaad_region_batch`` assembles, from the Phase-0 SEA-AD
outputs, a batch dict STRUCTURALLY IDENTICAL to a ROSMAP
``collate_for_hgt_multiregion`` batch (the val-dataloader collate), so the deployed
attribution code runs unchanged on SEA-AD. The CCC edges must come from
``build_subject_ccc_features`` on the RAW LIANA parquet (no magnitude_rank
threshold), and each source region must land in ITS OWN native anatomical slot
(D28: DFC->PFC, AnG->AG, MTG/ITG/STG->MTC, MEC/LEC->EC, HIP->HC; V1C/FI, with no
anatomical analog, fall back to the PFC slot with a logged caveat).

LEC (34 donors) is the small test region; MTG is a second region used to show a
different source region lands in a DIFFERENT native slot (not the same slot, and
not PFC). Real Phase-0 outputs are required, so these tests skip cleanly if the
substrate is absent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.analysis.whole_model.batch_provider import (
    DEFAULT_CELL_TENSORS_ROOT,
    DEFAULT_LIANA_ROOT,
    DEFAULT_PSEUDOBULK_ROOT,
    build_seaad_region_batch,
)
from src.analysis.replication.seaad_batch import _N_GENES_CHECKPOINT
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES, N_REGIONS, PFC_REGION_IDX
from src.data.liana_processing import build_subject_ccc_features

_CONFIG = "configs/cohorts/seaad.yaml"
_G = _N_GENES_CHECKPOINT  # 4785
# Arbitrary ROSMAP-like fold-train age stats; the tests check structure, not the
# metadata values, so any finite stats exercise the faithful metadata path.
_AGE_MEAN = 85.0
_AGE_STD = 7.0


def _substrate_present(region: str) -> bool:
    pb = DEFAULT_PSEUDOBULK_ROOT / region
    ct = DEFAULT_CELL_TENSORS_ROOT / region
    liana = DEFAULT_LIANA_ROOT / f"seaad_{region}"
    return pb.is_dir() and ct.is_dir() and liana.is_dir()


pytestmark = pytest.mark.skipif(
    not _substrate_present("LEC"),
    reason="SEA-AD Phase-0 LEC substrate not present",
)


def _cohort(region: str):
    from src.data.cohorts.seaad import SeaadCohort

    return SeaadCohort.from_config(_CONFIG, region=region)


def _roster(region: str, n: int) -> list[str]:
    """First ``n`` donor .pt stems (sorted), matching the cohort roster order."""
    stems = sorted(p.stem for p in (DEFAULT_PSEUDOBULK_ROOT / region).glob("*.pt"))
    return stems[:n]


@pytest.fixture(scope="module")
def lec_donors() -> list[str]:
    return _roster("LEC", 3)


@pytest.fixture(scope="module")
def lec_batch(lec_donors):
    cohort = _cohort("LEC")
    return build_seaad_region_batch(
        "LEC",
        cohort,
        donors=lec_donors,
        age_mean=_AGE_MEAN,
        age_std=_AGE_STD,
    )


def test_required_keys_shapes_dtypes(lec_batch, lec_donors):
    b = lec_batch
    B = len(lec_donors)

    # Every key a ROSMAP collate_for_hgt_multiregion batch carries.
    required = {
        "pseudobulk", "cell_type_mask", "cell_counts", "pathology", "cognition",
        "ccc_edge_index", "ccc_edge_type", "ccc_edge_attr",
        "cell_data", "cell_offsets", "region_pseudobulk", "region_mask",
        "subject_ids",
    }
    assert required.issubset(b.keys()), required - set(b.keys())

    assert b["pseudobulk"].shape == (B, N_CELL_TYPES, _G)
    assert b["pseudobulk"].dtype == torch.float32
    assert b["cell_type_mask"].shape == (B, N_CELL_TYPES)
    assert b["cell_type_mask"].dtype == torch.bool
    assert b["cell_counts"].shape == (B, N_CELL_TYPES)
    assert b["cell_counts"].dtype == torch.int64
    assert b["pathology"].shape == (B, 3)
    assert b["pathology"].dtype == torch.float32
    assert b["cognition"].shape == (B, 1)
    assert b["cognition"].dtype == torch.float32
    assert b["metadata"].shape == (B, 8)
    assert b["metadata"].dtype == torch.float32

    # region tensors: single-region, PFC slot only.
    assert b["region_pseudobulk"].shape == (B, N_REGIONS, N_CELL_TYPES, _G)
    assert b["region_pseudobulk"].dtype == torch.float32
    assert b["region_mask"].shape == (B, N_REGIONS)
    assert b["region_mask"].dtype == torch.bool

    # ccc edge tensors.
    assert b["ccc_edge_index"].shape[0] == 2
    assert b["ccc_edge_index"].dtype == torch.int64
    E = b["ccc_edge_index"].shape[1]
    assert b["ccc_edge_type"].shape == (E,)
    assert b["ccc_edge_type"].dtype == torch.int64
    assert b["ccc_edge_attr"].shape == (E, 1)
    assert b["ccc_edge_attr"].dtype == torch.float32

    # subject_ids are the plural-key donor list the attribution code reads.
    assert b["subject_ids"] == list(lec_donors)


def test_cell_offsets_flat_invariant(lec_batch):
    b = lec_batch
    B = b["pseudobulk"].shape[0]
    total = b["cell_data"].shape[0]
    assert b["cell_data"].shape == (total, _G)
    assert b["cell_offsets"].shape == (B, N_CELL_TYPES + 1)
    assert b["cell_offsets"].dtype == torch.int64
    flat = b["cell_offsets"].reshape(-1)
    assert int(flat[0]) == 0
    assert int(flat[-1]) == total
    assert torch.all(torch.diff(flat) >= 0)


def _native_slot(region: str, donor: str) -> int:
    """The region_slot Phase 0 stamped into a donor's pseudobulk .pt (D28)."""
    pt = torch.load(
        DEFAULT_PSEUDOBULK_ROOT / region / f"{donor}.pt", weights_only=False
    )
    return int(pt["region_slot"])


def test_region_pseudobulk_native_slot_only(lec_batch, lec_donors):
    """LEC's own region_slot (EC) is populated; every other slot is exactly zero."""
    b = lec_batch
    rpb = b["region_pseudobulk"]
    rmask = b["region_mask"]
    B = rpb.shape[0]
    native = _native_slot("LEC", lec_donors[0])
    assert native != PFC_REGION_IDX  # LEC routes to EC, not PFC (D28)
    assert all(_native_slot("LEC", d) == native for d in lec_donors)
    assert torch.equal(rpb[:, native], b["pseudobulk"])
    for s in range(N_REGIONS):
        if s == native:
            assert torch.all(rmask[:, s])
        else:
            assert not torch.any(rmask[:, s])
            assert torch.count_nonzero(rpb[:, s]) == 0
    assert rmask.sum().item() == B  # exactly one True per donor


def test_ccc_faithful_to_build_subject_ccc_features(lec_batch, lec_donors):
    """Batch edges == build_subject_ccc_features on the raw parquet, node-offset 31*i."""
    b = lec_batch
    B = len(lec_donors)

    # Independently reproduce each donor's edges from its raw parquet.
    per_donor = []
    for donor in lec_donors:
        path = DEFAULT_LIANA_ROOT / "seaad_LEC" / f"liana_{donor}.parquet"
        df = pd.read_parquet(path)
        feats = build_subject_ccc_features(
            df, CELL_TYPE_ORDER, compute_adjacency=False,
        )
        per_donor.append((df, feats))

    # At least one donor must have real (non-empty) edges, not the empty fallback.
    assert any(f["edge_index"].shape[1] > 0 for _, f in per_donor)

    # Reconstruct the expected batched edges with the deployed per-donor node offset.
    exp_idx, exp_type, exp_attr = [], [], []
    for i, (_, f) in enumerate(per_donor):
        if f["edge_index"].shape[1] == 0:
            continue
        exp_idx.append(f["edge_index"] + i * N_CELL_TYPES)
        exp_type.append(f["edge_type"])
        exp_attr.append(f["edge_attr"])
    exp_idx = np.concatenate(exp_idx, axis=1)
    exp_type = np.concatenate(exp_type)
    exp_attr = np.concatenate(exp_attr, axis=0)

    np.testing.assert_array_equal(b["ccc_edge_index"].numpy(), exp_idx)
    np.testing.assert_array_equal(b["ccc_edge_type"].numpy(), exp_type)
    np.testing.assert_allclose(b["ccc_edge_attr"].numpy(), exp_attr, rtol=0, atol=0)

    # Donor 0 unshifted node indices are in [0, 31); edge_attr == 1 - magnitude_rank.
    df0, f0 = per_donor[0]
    if f0["edge_index"].shape[1] > 0:
        assert f0["edge_index"].min() >= 0
        assert f0["edge_index"].max() < N_CELL_TYPES
        # The deployed helper inverts magnitude_rank; confirm on the valid raw rows.
        ct = set(CELL_TYPE_ORDER)
        valid = (
            df0["source"].isin(ct)
            & df0["target"].isin(ct)
            & df0["magnitude_rank"].notna()
            & df0["magnitude_rank"].between(0.0, 1.0)
        )
        expected_attr = (1.0 - df0.loc[valid, "magnitude_rank"].to_numpy()).astype(
            np.float32
        )
        np.testing.assert_allclose(
            f0["edge_attr"].ravel(), expected_attr, rtol=0, atol=0
        )
        assert np.all(f0["edge_attr"] >= 0.0) and np.all(f0["edge_attr"] <= 1.0)


def test_region_lands_in_its_own_native_slot(lec_batch, lec_donors):
    """LEC .pt carries region_slot=EC, and the batch places it there (D28), not PFC."""
    b = lec_batch
    native_slot = _native_slot("LEC", lec_donors[0])
    assert native_slot != PFC_REGION_IDX  # LEC's native slot is NOT the PFC slot
    assert torch.equal(b["region_pseudobulk"][:, native_slot], b["pseudobulk"])
    assert torch.all(b["region_mask"][:, native_slot])
    # The PFC slot (not LEC's native slot) is the one that must be zero-filled.
    assert torch.count_nonzero(b["region_pseudobulk"][:, PFC_REGION_IDX]) == 0
    assert not torch.any(b["region_mask"][:, PFC_REGION_IDX])


@pytest.mark.skipif(
    not _substrate_present("MTG"),
    reason="SEA-AD Phase-0 MTG substrate not present",
)
def test_second_region_lands_in_its_own_different_native_slot():
    """A different source region (MTG->MTC) lands in ITS slot, not LEC's or PFC's."""
    donors = _roster("MTG", 2)
    cohort = _cohort("MTG")
    b = build_seaad_region_batch(
        "MTG", cohort, donors=donors, age_mean=_AGE_MEAN, age_std=_AGE_STD,
    )
    native_slot = _native_slot("MTG", donors[0])
    assert native_slot != PFC_REGION_IDX  # MTG routes to MTC, not PFC (D28)
    assert native_slot != _native_slot("LEC", _roster("LEC", 1)[0])  # different region, different slot
    assert torch.equal(b["region_pseudobulk"][:, native_slot], b["pseudobulk"])
    assert torch.all(b["region_mask"][:, native_slot])
    assert b["region_mask"].sum().item() == len(donors)  # only MTG's native slot True


@pytest.mark.skipif(
    not _substrate_present("V1C"),
    reason="SEA-AD Phase-0 V1C substrate not present",
)
def test_ood_region_falls_back_to_pfc_slot_with_caveat(caplog):
    """V1C has no anatomical analog (OOD sentinel) -> falls back to PFC, logged."""
    donors = _roster("V1C", 2)
    cohort = _cohort("V1C")
    native_slot = _native_slot("V1C", donors[0])
    assert native_slot == N_REGIONS  # the OOD sentinel, not a real 0..5 slot
    with caplog.at_level("WARNING"):
        b = build_seaad_region_batch(
            "V1C", cohort, donors=donors, age_mean=_AGE_MEAN, age_std=_AGE_STD,
        )
    assert torch.equal(b["region_pseudobulk"][:, PFC_REGION_IDX], b["pseudobulk"])
    assert torch.all(b["region_mask"][:, PFC_REGION_IDX])
    assert b["region_mask"].sum().item() == len(donors)  # only the PFC fallback True
    assert any("OOD" in rec.message for rec in caplog.records)


def test_missing_parquet_yields_empty_edges_without_crash(lec_donors, tmp_path):
    """A donor with no LIANA parquet gets empty edges (no crash)."""
    cohort = _cohort("LEC")
    # Point liana_root at an empty tmp dir so every donor's parquet is missing.
    b = build_seaad_region_batch(
        "LEC",
        cohort,
        donors=lec_donors,
        age_mean=_AGE_MEAN,
        age_std=_AGE_STD,
        liana_root=tmp_path,
    )
    assert b["ccc_edge_index"].shape == (2, 0)
    assert b["ccc_edge_type"].shape == (0,)
    assert b["ccc_edge_attr"].shape == (0, 1)
    # The rest of the batch is still well-formed.
    assert b["pseudobulk"].shape[0] == len(lec_donors)


def test_cohort_vectors_wired_to_the_batch(lec_batch, lec_donors):
    """cognition / pathology / metadata carry the cohort values in donor row order.

    The underlying vector builders are unit-tested elsewhere; this pins the WIRING
    (correct construct, correct donor reindex, correct slot) inside the provider.
    """
    from src.data.tabpfn_input import METADATA_FIELDS

    cohort = _cohort("LEC")
    b = lec_batch

    # cognition[i] == harmonized_composite for donor i (reindexed, NaN passthrough).
    # The batch stores float32, so compare against the float32-cast cohort value.
    cog = cohort.outcome("harmonized_composite").reindex(lec_donors).to_numpy(dtype=np.float32)
    np.testing.assert_allclose(
        b["cognition"].numpy().ravel(), cog, rtol=0, atol=0, equal_nan=True
    )

    # pathology[:,0] == gpath-mirror; the amyl/tang slots are exactly 0 (composite mode).
    gpath = (
        cohort.pathology("neuropath_gpath_mirror")
        .reindex(lec_donors)
        .to_numpy(dtype=np.float32)
    )
    np.testing.assert_allclose(
        b["pathology"][:, 0].numpy(), gpath, rtol=0, atol=0, equal_nan=True
    )
    assert torch.all(b["pathology"][:, 1:] == 0)

    # metadata faithful layout: apoe_missing==1 all donors; sex passthrough; age
    # z-scored on the PASSED ROSMAP stats (never a SEA-AD statistic).
    covs = cohort.covariates().reindex(lec_donors)
    sex = covs["sex"].to_numpy(dtype=float)
    age = covs["age"].to_numpy(dtype=float)
    md = b["metadata"].numpy()
    assert np.all(md[:, METADATA_FIELDS.index("apoe_missing")] == 1.0)
    finite_sex = ~np.isnan(sex)
    np.testing.assert_allclose(
        md[finite_sex, METADATA_FIELDS.index("sex")], sex[finite_sex], rtol=0, atol=0
    )
    finite_age = ~np.isnan(age)
    np.testing.assert_allclose(
        md[finite_age, METADATA_FIELDS.index("age")],
        (age[finite_age] - _AGE_MEAN) / _AGE_STD,
        rtol=1e-5,
        atol=1e-6,
    )


def test_default_roster_matches_pt_stems():
    """donors=None uses the cohort roster, which equals the region's sorted .pt stems
    (so the default path loads every donor with a .pt -- none missing, none extra).

    Asserts the alignment invariant directly (it is not code-enforced) rather than
    building the full 34-donor batch.
    """
    cohort = _cohort("LEC")
    roster = list(cohort.outcome("harmonized_composite").index)
    pb_stems = sorted(p.stem for p in (DEFAULT_PSEUDOBULK_ROOT / "LEC").glob("*.pt"))
    ct_stems = sorted(p.stem for p in (DEFAULT_CELL_TENSORS_ROOT / "LEC").glob("*.pt"))
    assert roster == pb_stems
    assert roster == ct_stems  # cell-tensors present for every roster donor too


def test_zeros_modes_zero_the_film_and_pathology(lec_donors):
    """metadata_mode/pathology_mode='zeros' zero those vectors; the rest is unaffected."""
    cohort = _cohort("LEC")
    b = build_seaad_region_batch(
        "LEC",
        cohort,
        donors=lec_donors,
        age_mean=_AGE_MEAN,
        age_std=_AGE_STD,
        metadata_mode="zeros",
        pathology_mode="zeros",
    )
    assert torch.all(b["metadata"] == 0.0)
    assert torch.all(b["pathology"] == 0.0)
    assert b["pseudobulk"].shape[0] == len(lec_donors)  # expression path untouched
