"""Tests for the full-stack 5-fold ensemble transport driver (Analysis 2, Task 4.3).

The checkpoint load + GPU forward are stubbed (``load_fold_module`` monkeypatched
to a stub whose ``forward`` returns a known residual), the ROSMAP-side heavy hooks
(``fold_age_stats`` / ``compute_rosmap_gene_stats``) are monkeypatched, and the
Phase-2 base cache is planted as tiny NPZs -- so NO GPU / real ckpt / real ROSMAP
data is exercised. The batch is assembled by the REAL ``build_seaad_batch`` from
tiny synthetic SEA-AD ``.pt`` fixtures (on the real 4785-gene checkpoint panel so
the panel build-gate passes). Covers: donor-order fixing + cross-fold id check,
the ``residual + base`` composite with donor alignment, the fold ensemble mean, the
``compute_outer`` NPZ schema, the 5-config sensitivity grid
(primary/pathology/metadata/bracket/multiregion), scale-align actually rescaling the
encoder inputs, the multi-region region_pseudobulk with a per-donor MEC mask, and the
loud raise when a donor is missing from a fold's base.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.resdec_mhe.resilience_ops import run_fullstack_transport as rft
from src.data.constants import CELL_TYPE_ORDER, N_CELL_TYPES
from src.data.enriched_features import PATHOLOGY_COLUMNS
from src.data.tabpfn_input import METADATA_FIELDS

_N_GENES = 4785
_REPO_ROOT = Path(__file__).resolve().parents[3]
_REAL_GENE_NAMES = _REPO_ROOT / "data" / "precomputed" / "gene_names.npy"

_DONORS = ["D0", "D1", "D2"]
_CELL_COUNTS = {"D0": 5, "D1": 3, "D2": 4}
_N_PRESENT_CT = 20  # CT 0..19 present, 20..30 absent (structural-zero rows)

_GPATH_SLOT = PATHOLOGY_COLUMNS.index("gpath")
_APOE_MISSING_IDX = METADATA_FIELDS.index("apoe_missing")
_SEX_IDX = METADATA_FIELDS.index("sex")


# --------------------------------------------------------------------------- #
# Fixture builders
# --------------------------------------------------------------------------- #
def _write_pseudobulk_pt(pseudobulk_dir: Path, donor: str, rng: np.random.Generator) -> None:
    pb = np.zeros((N_CELL_TYPES, _N_GENES), dtype=np.float32)
    pb[:_N_PRESENT_CT] = rng.random((_N_PRESENT_CT, _N_GENES)).astype(np.float32) + 0.1
    mask = np.zeros(N_CELL_TYPES, dtype=bool)
    mask[:_N_PRESENT_CT] = True
    torch.save(
        {
            "pseudobulk": torch.from_numpy(pb),
            "cell_type_mask": torch.from_numpy(mask),
            "cell_counts": torch.zeros(N_CELL_TYPES, dtype=torch.int64),
            "cell_type_order": list(CELL_TYPE_ORDER),
            "donor_id": donor,
        },
        pseudobulk_dir / f"{donor}.pt",
    )


def _write_cell_tensor_pt(
    cell_tensor_dir: Path, donor: str, n_cells: int, rng: np.random.Generator
) -> None:
    cell_data = rng.random((n_cells, _N_GENES)).astype(np.float32) + 0.1
    # All cells attributed to CT0: offsets[0]=0, offsets[1..31]=n_cells.
    offsets = np.zeros(N_CELL_TYPES + 1, dtype=np.int64)
    offsets[1:] = n_cells
    torch.save(
        {
            "cell_data": torch.from_numpy(cell_data),
            "cell_offsets": torch.from_numpy(offsets),
            "donor_id": donor,
            "cell_type_order": list(CELL_TYPE_ORDER),
        },
        cell_tensor_dir / f"{donor}.pt",
    )


class _FakeCohort:
    """Minimal cohort: covariates() (sex/age/pmi) + pathology(gpath-mirror)."""

    def __init__(self, donor_ids, sex, age, gpath):
        idx = pd.Index(donor_ids, name="subject_id")
        self._cov = pd.DataFrame(
            {"sex": sex, "age": age, "pmi": [3.0] * len(donor_ids)}, index=idx
        )
        self._gpath = pd.Series(gpath, index=idx, name="neuropath_gpath_mirror")

    def covariates(self):
        return self._cov.copy()

    def pathology(self, name):
        assert name == "neuropath_gpath_mirror", name
        return self._gpath.copy()


class _StubModule:
    """Records the batch fed to it; returns a DONOR-VARYING residual (100 + donor idx).

    The residual varies with the batch row (``100 + i`` for donor ``i``) rather than a
    constant, so the composite/ensemble assertions verify ``residual[i]`` maps to
    ``donor[i]``: a permuted or constant residual would change the expected composite
    and fail ``test_primary_composite_and_ensemble``.
    """

    RESIDUAL_BASE = 100.0

    def __init__(self):
        self.received: list[dict] = []

    def forward(self, batch):
        self.received.append(
            {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        )
        b = int(batch["region_pseudobulk"].shape[0])
        return {"prediction": self.RESIDUAL_BASE + torch.arange(b, dtype=torch.float32)}


def _write_base(
    base_dir: Path,
    donor_ids,
    *,
    n_folds: int = 5,
    y_fn=lambda fold, i: float(fold * 1000 + i),
    sigma: float = 0.3,
    y_true_fn=lambda fold, i: 10.0 + i,
    ids_per_fold=None,
) -> None:
    """Plant the Phase-2 base cache (raw bracket), compute_outer schema, per fold.

    ``y_true_fn`` takes ``(fold, donor_idx)`` so a test can plant a fold-varying
    scored outcome (the driver requires y_true identical across folds).
    """
    raw = Path(base_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for fold in range(n_folds):
        ids = list(donor_ids) if ids_per_fold is None else list(ids_per_fold(fold))
        idxs = [donor_ids.index(d) for d in ids]
        np.savez(
            raw / f"tabpfn_outer_fold{fold}.npz",
            val_subject_ids=np.array(ids, dtype=object),
            y_true=np.array([y_true_fn(fold, i) for i in idxs], dtype=np.float32),
            y_tabpfn=np.array([y_fn(fold, i) for i in idxs], dtype=np.float32),
            sigma_tabpfn=np.full(len(ids), sigma, dtype=np.float32),
        )


@pytest.fixture
def synth(tmp_path, monkeypatch):
    """Wire synthetic SEA-AD .pt + planted base + stubbed heavy hooks."""
    rng = np.random.default_rng(0)
    pseudobulk_dir = tmp_path / "pb" / "DFC"
    cell_tensor_dir = tmp_path / "ct" / "DFC"
    pseudobulk_dir.mkdir(parents=True)
    cell_tensor_dir.mkdir(parents=True)
    for donor in _DONORS:
        _write_pseudobulk_pt(pseudobulk_dir, donor, rng)
        _write_cell_tensor_pt(cell_tensor_dir, donor, _CELL_COUNTS[donor], rng)

    base_dir = tmp_path / "base"
    _write_base(base_dir, _DONORS)

    out_dir = tmp_path / "full"
    sex = np.array([1.0, 0.0, 1.0])
    age = np.array([80.0, 90.0, 85.0])
    gpath = np.array([0.5, 1.5, -0.3])
    cohort = _FakeCohort(_DONORS, sex, age, gpath)

    inputs = rft.load_seaad_inputs(
        pseudobulk_dir=pseudobulk_dir,
        cell_tensor_dir=cell_tensor_dir,
        gene_names_npy=_REAL_GENE_NAMES,
        cohort=cohort,
        donor_ids=_DONORS,
    )

    splits = {"folds": [{"train": [f"R{f}", f"R{f}b"]} for f in range(5)]}

    stub = _StubModule()
    monkeypatch.setattr(rft, "load_fold_module", lambda *a, **k: stub)
    monkeypatch.setattr(rft, "fold_age_stats", lambda csv, ids: (85.0, 6.0))
    monkeypatch.setattr(
        rft,
        "compute_rosmap_gene_stats",
        lambda pdir, ids: (np.full(_N_GENES, 2.0), np.full(_N_GENES, 3.0)),
    )

    ns = SimpleNamespace(
        tmp_path=tmp_path,
        pseudobulk_dir=pseudobulk_dir,
        cell_tensor_dir=cell_tensor_dir,
        base_dir=base_dir,
        out_dir=out_dir,
        inputs=inputs,
        splits=splits,
        stub=stub,
        cohort=cohort,
        sex=sex,
        age=age,
        gpath=gpath,
    )

    def call(bracket, pathology_mode, metadata_mode, *, inputs=inputs, base_dir=base_dir):
        return rft.fullstack_transport_region(
            region="DFC",
            bracket=bracket,
            pathology_mode=pathology_mode,
            metadata_mode=metadata_mode,
            inputs=inputs,
            base_dir=base_dir,
            splits=splits,
            rosmap_precomputed_dir=tmp_path / "rosmap_pc",
            rosmap_metadata_csv=tmp_path / "meta.csv",
            ckpt_root=tmp_path / "ckpts",
            canonical_config_path=tmp_path / "canonical.yaml",
            default_config_path=tmp_path / "default.yaml",
            out_dir=out_dir,
            device="cpu",
            n_folds=5,
        )

    ns.call = call
    return ns


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_load_seaad_inputs_shapes(synth):
    inp = synth.inputs
    assert inp.donor_ids == _DONORS
    assert inp.pseudobulk.shape == (3, N_CELL_TYPES, _N_GENES)
    assert inp.cell_type_mask.shape == (3, N_CELL_TYPES)
    assert inp.cell_type_mask[:, :_N_PRESENT_CT].all()
    assert not inp.cell_type_mask[:, _N_PRESENT_CT:].any()
    assert [cd.shape for cd in inp.cell_data] == [(5, _N_GENES), (3, _N_GENES), (4, _N_GENES)]
    assert [off.shape for off in inp.cell_offsets] == [(N_CELL_TYPES + 1,)] * 3
    np.testing.assert_array_equal(inp.sex, synth.sex)
    np.testing.assert_array_equal(inp.age, synth.age)
    np.testing.assert_array_equal(inp.gpath_mirror, synth.gpath)


def test_missing_cell_tensor_raises(synth):
    (synth.cell_tensor_dir / "D1.pt").unlink()
    with pytest.raises(FileNotFoundError, match="cell-tensor .pt for scored donor 'D1'"):
        rft.load_seaad_inputs(
            pseudobulk_dir=synth.pseudobulk_dir,
            cell_tensor_dir=synth.cell_tensor_dir,
            gene_names_npy=_REAL_GENE_NAMES,
            cohort=synth.cohort,
            donor_ids=_DONORS,
        )


def test_primary_composite_and_ensemble(synth):
    # base y_tabpfn[fold, i] = fold*1000 + i; stub residual[i] = 100 + i (donor-varying).
    # composite_fold[i] = (100 + i) + (fold*1000 + i) = 100 + fold*1000 + 2*i;
    # ensemble[i]      = 100 + mean_f(fold*1000) + 2*i.
    summary = synth.call("raw", "composite", "faithful")
    ens = np.load(Path(summary["out_path"]), allow_pickle=True)

    assert [str(s) for s in ens["val_subject_ids"]] == _DONORS
    np.testing.assert_allclose(ens["y_true"], [10.0, 11.0, 12.0])

    i = np.arange(3)
    mean_fold_term = np.mean([f * 1000 for f in range(5)])  # 2000
    expected = 100.0 + mean_fold_term + 2 * i
    np.testing.assert_allclose(ens["y_tabpfn"], expected, rtol=1e-5)

    assert ens["fold_composites"].shape == (5, 3)
    for f in range(5):
        np.testing.assert_allclose(
            ens["fold_composites"][f], 100.0 + f * 1000 + 2 * i, rtol=1e-5
        )

    # Pooled sigma = sqrt(mean_f base_sigma^2 + var_f composite_f); the donor-varying
    # residual (100 + i) is constant across folds, so between-fold variance is unchanged.
    expected_sigma = np.sqrt(0.3 ** 2 + np.var([f * 1000 for f in range(5)]))
    np.testing.assert_allclose(ens["sigma_tabpfn"], np.full(3, expected_sigma), rtol=1e-4)


def test_batch_built_by_real_build_seaad_batch(synth):
    synth.call("raw", "composite", "faithful")
    batch = synth.stub.received[0]
    assert batch["region_pseudobulk"].shape == (3, 6, N_CELL_TYPES, _N_GENES)
    assert batch["region_mask"].shape == (3, 6)
    assert bool(batch["region_mask"][0, 0]) and not bool(batch["region_mask"][0, 1])
    assert batch["pathology"].shape == (3, 3)
    assert batch["metadata"].shape == (3, len(METADATA_FIELDS))
    assert batch["cell_type_mask"].shape == (3, N_CELL_TYPES)
    # cell_offsets flat: starts 0, ends total cells (5+3+4=12).
    assert int(batch["cell_offsets"].reshape(-1)[0]) == 0
    assert int(batch["cell_offsets"].reshape(-1)[-1]) == 12
    assert batch["cell_data"].shape == (12, _N_GENES)


def test_pathology_composite_vs_zeros(synth):
    synth.call("raw", "composite", "faithful")
    path_comp = synth.stub.received[0]["pathology"].numpy()
    np.testing.assert_allclose(path_comp[:, _GPATH_SLOT], synth.gpath)
    other = [c for c in range(3) if c != _GPATH_SLOT]
    np.testing.assert_allclose(path_comp[:, other], 0.0)

    synth.stub.received.clear()
    synth.call("raw", "zeros", "faithful")
    np.testing.assert_allclose(synth.stub.received[0]["pathology"].numpy(), 0.0)


def test_metadata_faithful_vs_zeros(synth):
    synth.call("raw", "composite", "faithful")
    md = synth.stub.received[0]["metadata"].numpy()
    np.testing.assert_allclose(md[:, _APOE_MISSING_IDX], 1.0)  # APOE always missing
    np.testing.assert_allclose(md[:, _SEX_IDX], synth.sex)

    synth.stub.received.clear()
    synth.call("raw", "composite", "zeros")
    np.testing.assert_allclose(synth.stub.received[0]["metadata"].numpy(), 0.0)


def test_scale_align_rescales_encoder_inputs(synth):
    synth.call("raw", "composite", "faithful")
    raw_pb = synth.stub.received[0]["region_pseudobulk"].numpy()
    raw_cd = synth.stub.received[0]["cell_data"].numpy()

    synth.stub.received.clear()
    synth.call("scale-align", "composite", "faithful")
    sa_pb = synth.stub.received[0]["region_pseudobulk"].numpy()
    sa_cd = synth.stub.received[0]["cell_data"].numpy()

    # Present-CT PFC-slot rows are rescaled (differ from raw); cell_data rescaled.
    assert not np.allclose(raw_pb[:, 0, :_N_PRESENT_CT], sa_pb[:, 0, :_N_PRESENT_CT])
    assert not np.allclose(raw_cd, sa_cd)
    # Absent-CT structural-zero rows stay zero under the mask gate.
    np.testing.assert_allclose(sa_pb[:, 0, _N_PRESENT_CT:], 0.0)
    np.testing.assert_allclose(raw_pb[:, 0, _N_PRESENT_CT:], 0.0)


def test_compute_rosmap_gene_stats_reshape_and_stats(monkeypatch):
    # Exercises the REAL compute_rosmap_gene_stats (not the fixture's monkeypatch):
    # its [n, 31*G] -> [n, 31, G] row-major reshape + per-gene (mean, std) reduction
    # over the (donor, cell-type) rows. load_flat_features is stubbed so no real
    # ROSMAP .pt is read.
    G = rft._N_GENES_CHECKPOINT
    n = 2
    rng = np.random.default_rng(1)
    known = rng.random((n, N_CELL_TYPES, G)).astype(np.float32)  # [n, 31, G] ground truth
    # Flatten each donor row-major (C order) to a [31*G] flat feature-set-"A" vector.
    flat = {f"S{d}": known[d].reshape(-1) for d in range(n)}
    monkeypatch.setattr(rft, "load_flat_features", lambda pdir, ids: flat)

    mean, std = rft.compute_rosmap_gene_stats("unused_dir", ["S0", "S1"])

    # Reference: per-gene stats over all n*31 (donor, cell-type) rows, population std.
    ref_rows = known.astype(np.float64).reshape(n * N_CELL_TYPES, G)
    assert mean.shape == (G,) and std.shape == (G,)
    np.testing.assert_allclose(mean, ref_rows.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(std, ref_rows.std(axis=0, ddof=0), rtol=1e-6)


def test_cross_fold_missing_donor_raises(synth):
    # Drop D1 from fold-2's base cache -> the composite must raise loudly.
    _write_base(
        synth.base_dir,
        _DONORS,
        ids_per_fold=lambda f: [d for d in _DONORS if not (f == 2 and d == "D1")],
    )
    with pytest.raises(KeyError, match="fold 2 base cache"):
        synth.call("raw", "composite", "faithful")


def test_cross_fold_y_true_mismatch_raises(synth):
    # Fold 2's base y_true differs from fold 0 -> the driver must raise loudly:
    # the scored outcome must be identical across folds (same scored donors).
    _write_base(
        synth.base_dir,
        _DONORS,
        y_true_fn=lambda fold, i: 10.0 + i + (100.0 if fold == 2 else 0.0),
    )
    with pytest.raises(ValueError, match="y_true differs from fold 0"):
        synth.call("raw", "composite", "faithful")


def test_inputs_order_must_match_base(synth):
    reordered = rft.SeaadFullstackInputs(
        donor_ids=["D1", "D0", "D2"],
        pseudobulk=synth.inputs.pseudobulk,
        cell_type_mask=synth.inputs.cell_type_mask,
        cell_data=synth.inputs.cell_data,
        cell_offsets=synth.inputs.cell_offsets,
        sex=synth.inputs.sex,
        age=synth.inputs.age,
        gpath_mirror=synth.inputs.gpath_mirror,
    )
    with pytest.raises(ValueError, match="aligned to the base raw/fold0"):
        synth.call("raw", "composite", "faithful", inputs=reordered)


def test_sensitivity_grid_config_table():
    assert list(rft.SENSITIVITY_CONFIGS) == [
        "primary", "pathology", "metadata", "bracket", "multiregion",
    ]
    assert rft.SENSITIVITY_CONFIGS["primary"] == ("raw", "composite", "faithful")
    assert rft.SENSITIVITY_CONFIGS["pathology"] == ("raw", "zeros", "faithful")
    assert rft.SENSITIVITY_CONFIGS["metadata"] == ("raw", "composite", "zeros")
    assert rft.SENSITIVITY_CONFIGS["bracket"] == ("scale-align", "composite", "faithful")
    # multiregion shares the primary axes (raw/composite/faithful); only its
    # region_pseudobulk differs (3 regions vs DFC-only).
    assert rft.SENSITIVITY_CONFIGS["multiregion"] == ("raw", "composite", "faithful")


def test_run_grid_writes_dfc_only_distinct_dirs(synth):
    # The 4 DFC-only configs (multiregion needs MTG/MEC inputs -> covered by the
    # multiregion fixture below).
    dfc_only = ["primary", "pathology", "metadata", "bracket"]
    results = rft.run_grid(
        dfc_only,
        region="DFC",
        inputs=synth.inputs,
        base_dir=synth.base_dir,
        splits=synth.splits,
        rosmap_precomputed_dir=synth.tmp_path / "rosmap_pc",
        rosmap_metadata_csv=synth.tmp_path / "meta.csv",
        ckpt_root=synth.tmp_path / "ckpts",
        canonical_config_path=synth.tmp_path / "canonical.yaml",
        default_config_path=synth.tmp_path / "default.yaml",
        out_dir=synth.out_dir,
        device="cpu",
    )
    expected = {
        "primary": synth.out_dir / "raw" / "composite_faithful" / "ensemble.npz",
        "pathology": synth.out_dir / "raw" / "zeros_faithful" / "ensemble.npz",
        "metadata": synth.out_dir / "raw" / "composite_zeros" / "ensemble.npz",
        "bracket": synth.out_dir / "scale-align" / "composite_faithful" / "ensemble.npz",
    }
    assert len({str(p) for p in expected.values()}) == 4
    for name, path in expected.items():
        assert path.exists(), f"{name} ensemble.npz missing at {path}"
        assert results[name]["out_path"] == str(path)


# --------------------------------------------------------------------------- #
# Multiregion config (design v3 §2: DFC->0, MTG->2, MEC->3, per-donor mask)
# --------------------------------------------------------------------------- #
@pytest.fixture
def synth_mr(synth, tmp_path):
    """Extend ``synth`` with MTG (all donors) + MEC (D0, D1 only; D2 lacks MEC)
    pseudobulk, and reload inputs with the MTG/MEC dirs so the multiregion config
    can run. D2 is the synthetic donor missing MEC (mirrors the 3 of 77 SEA-AD DFC
    donors with no MEC tissue), so its EC slot (3) must be masked OFF for D2 alone.
    """
    rng = np.random.default_rng(7)
    mtg_dir = tmp_path / "pb" / "MTG"
    mec_dir = tmp_path / "pb" / "MEC"
    mtg_dir.mkdir(parents=True)
    mec_dir.mkdir(parents=True)
    for donor in _DONORS:
        _write_pseudobulk_pt(mtg_dir, donor, rng)
    for donor in ("D0", "D1"):  # D2 intentionally has no MEC .pt
        _write_pseudobulk_pt(mec_dir, donor, rng)

    inputs_mr = rft.load_seaad_inputs(
        pseudobulk_dir=synth.pseudobulk_dir,
        cell_tensor_dir=synth.cell_tensor_dir,
        gene_names_npy=_REAL_GENE_NAMES,
        cohort=synth.cohort,
        donor_ids=_DONORS,
        mtg_pseudobulk_dir=mtg_dir,
        mec_pseudobulk_dir=mec_dir,
    )

    def call_mr(multiregion, *, inputs=inputs_mr):
        return rft.fullstack_transport_region(
            region="DFC",
            bracket="raw",
            pathology_mode="composite",
            metadata_mode="faithful",
            inputs=inputs,
            base_dir=synth.base_dir,
            splits=synth.splits,
            rosmap_precomputed_dir=tmp_path / "rosmap_pc",
            rosmap_metadata_csv=tmp_path / "meta.csv",
            ckpt_root=tmp_path / "ckpts",
            canonical_config_path=tmp_path / "canonical.yaml",
            default_config_path=tmp_path / "default.yaml",
            out_dir=synth.out_dir,
            device="cpu",
            n_folds=5,
            multiregion=multiregion,
        )

    synth.inputs_mr = inputs_mr
    synth.mtg_dir = mtg_dir
    synth.mec_dir = mec_dir
    synth.call_mr = call_mr
    return synth


def test_load_seaad_inputs_dfc_only_has_no_multiregion_fields(synth):
    inp = synth.inputs
    assert inp.pb_mtg is None
    assert inp.pb_mec is None
    assert inp.region_available is None


def test_load_seaad_inputs_multiregion_fields(synth_mr):
    inp = synth_mr.inputs_mr
    assert inp.pb_mtg.shape == (3, N_CELL_TYPES, _N_GENES)
    assert inp.pb_mec.shape == (3, N_CELL_TYPES, _N_GENES)
    # DFC + MTG present for all donors; MEC present for D0, D1 but not D2.
    np.testing.assert_array_equal(inp.region_available["DFC"], [True, True, True])
    np.testing.assert_array_equal(inp.region_available["MTG"], [True, True, True])
    np.testing.assert_array_equal(inp.region_available["MEC"], [True, True, False])
    # D2's MEC row is zero-filled (no .pt); present donors carry real pseudobulk.
    assert np.all(inp.pb_mec[2] == 0.0)
    assert not np.all(inp.pb_mec[0] == 0.0)


def test_multiregion_assembles_three_region_pseudobulk_with_per_donor_mask(synth_mr):
    synth_mr.stub.received.clear()
    synth_mr.call_mr(multiregion=True)
    batch = synth_mr.stub.received[0]
    rpb = batch["region_pseudobulk"].numpy()
    rmask = batch["region_mask"].numpy()

    assert rpb.shape == (3, 6, N_CELL_TYPES, _N_GENES)
    # DFC -> slot 0, MTG -> slot 2 (MTC), MEC -> slot 3 (EC).
    np.testing.assert_allclose(rpb[:, 0], synth_mr.inputs_mr.pseudobulk.astype(np.float32))
    np.testing.assert_allclose(rpb[:, 2], synth_mr.inputs_mr.pb_mtg.astype(np.float32))
    np.testing.assert_allclose(rpb[:, 3], synth_mr.inputs_mr.pb_mec.astype(np.float32))
    # Per-donor mask: DFC + MTG True for all; MEC True for D0,D1 but False for D2.
    assert bool(np.all(rmask[:, 0])) and bool(np.all(rmask[:, 2]))
    np.testing.assert_array_equal(rmask[:, 3], [True, True, False])
    # D2's EC-slot row is the zero row the loader supplied (masked out).
    np.testing.assert_allclose(rpb[2, 3], 0.0)
    # Unsampled slots (AG=1, HC=4, TH=5) stay zero + masked off for every donor.
    for slot in (1, 4, 5):
        np.testing.assert_allclose(rpb[:, slot], 0.0)
        assert not bool(np.any(rmask[:, slot]))


def test_multiregion_writes_distinct_output_dir(synth_mr):
    summary = synth_mr.call_mr(multiregion=True)
    expected = synth_mr.out_dir / "raw_multiregion" / "composite_faithful" / "ensemble.npz"
    assert summary["out_path"] == str(expected)
    assert expected.exists()
    # Must NOT collide with the DFC-only primary (raw/composite_faithful).
    primary_dir = synth_mr.out_dir / "raw" / "composite_faithful"
    assert expected.parent != primary_dir


def test_multiregion_matches_primary_except_region_pseudobulk(synth_mr):
    # Run DFC-only primary and multiregion from the SAME inputs; only the region
    # tensors differ (cell_data / pathology / metadata / base are unchanged, DFC).
    synth_mr.stub.received.clear()
    prim_summary = synth_mr.call_mr(multiregion=False)
    prim_batch = synth_mr.stub.received[0]
    prim_ens = np.load(prim_summary["out_path"], allow_pickle=True)

    synth_mr.stub.received.clear()
    mr_summary = synth_mr.call_mr(multiregion=True)
    mr_batch = synth_mr.stub.received[0]
    mr_ens = np.load(mr_summary["out_path"], allow_pickle=True)

    # Identical non-region encoder inputs + FiLM/pathology.
    for key in ("cell_data", "cell_offsets", "pathology", "metadata", "cell_type_mask"):
        np.testing.assert_array_equal(prim_batch[key].numpy(), mr_batch[key].numpy())
    # Identical base term (y_true) and donor order.
    np.testing.assert_array_equal(prim_ens["y_true"], mr_ens["y_true"])
    assert [str(s) for s in prim_ens["val_subject_ids"]] == [
        str(s) for s in mr_ens["val_subject_ids"]
    ]
    # Region tensors DIFFER: primary is slot-0-only; multiregion adds slots 2, 3.
    prim_mask = prim_batch["region_mask"].numpy()
    mr_mask = mr_batch["region_mask"].numpy()
    assert bool(np.all(prim_mask[:, 0])) and not bool(np.any(prim_mask[:, 1:]))
    assert bool(np.any(mr_mask[:, 2])) and bool(np.any(mr_mask[:, 3]))


def test_multiregion_requires_mtg_mec_inputs(synth):
    # synth.inputs is DFC-only (pb_mtg/pb_mec/region_available are None) -> the
    # multiregion path must raise loudly, not silently fall back to DFC-only.
    with pytest.raises(ValueError, match="multiregion"):
        rft.fullstack_transport_region(
            region="DFC",
            bracket="raw",
            pathology_mode="composite",
            metadata_mode="faithful",
            inputs=synth.inputs,
            base_dir=synth.base_dir,
            splits=synth.splits,
            rosmap_precomputed_dir=synth.tmp_path / "rp",
            rosmap_metadata_csv=synth.tmp_path / "m.csv",
            ckpt_root=synth.tmp_path / "ck",
            canonical_config_path=synth.tmp_path / "c.yaml",
            default_config_path=synth.tmp_path / "d.yaml",
            out_dir=synth.out_dir,
            device="cpu",
            n_folds=5,
            multiregion=True,
        )


def test_run_grid_multiregion_dispatches_flag(synth_mr):
    # run_grid must detect the "multiregion" config by name, route it to the
    # multiregion assembly, and write to the distinct raw_multiregion dir.
    results = rft.run_grid(
        ["primary", "multiregion"],
        region="DFC",
        inputs=synth_mr.inputs_mr,
        base_dir=synth_mr.base_dir,
        splits=synth_mr.splits,
        rosmap_precomputed_dir=synth_mr.tmp_path / "rosmap_pc",
        rosmap_metadata_csv=synth_mr.tmp_path / "meta.csv",
        ckpt_root=synth_mr.tmp_path / "ckpts",
        canonical_config_path=synth_mr.tmp_path / "canonical.yaml",
        default_config_path=synth_mr.tmp_path / "default.yaml",
        out_dir=synth_mr.out_dir,
        device="cpu",
    )
    prim = results["primary"]["out_path"]
    multi = results["multiregion"]["out_path"]
    assert prim.endswith("raw/composite_faithful/ensemble.npz")
    assert multi.endswith("raw_multiregion/composite_faithful/ensemble.npz")
    assert prim != multi


# --------------------------------------------------------------------------- #
# Multiregion misconfiguration guards (XOR mtg/mec dirs, scale-align x
# multiregion, whole-region-missing): each is a config error (not the legitimate
# per-donor MEC gap), so the driver must raise loudly rather than silently
# degrade to a DFC-only run or an all-zero region.
# --------------------------------------------------------------------------- #
def test_load_seaad_inputs_xor_mtg_mec_raises(synth):
    # Supplying only ONE of mtg/mec pseudobulk dirs cannot route DFC->0, MTG->2,
    # MEC->3 (a triple); load_seaad_inputs must reject the half-configured call.
    with pytest.raises(ValueError, match="needs BOTH mtg_pseudobulk_dir and"):
        rft.load_seaad_inputs(
            pseudobulk_dir=synth.pseudobulk_dir,
            cell_tensor_dir=synth.cell_tensor_dir,
            gene_names_npy=_REAL_GENE_NAMES,
            cohort=synth.cohort,
            donor_ids=_DONORS,
            mtg_pseudobulk_dir=synth.pseudobulk_dir,
            mec_pseudobulk_dir=None,
        )


def test_scale_align_multiregion_raises(synth_mr):
    # scale-align rescales only the DFC slot, so scale-align x multiregion would
    # feed a half-scaled batch; the transport must raise (design v3 §2, raw only).
    with pytest.raises(ValueError, match="multiregion transport is raw-bracket only"):
        rft.fullstack_transport_region(
            region="DFC",
            bracket="scale-align",
            pathology_mode="composite",
            metadata_mode="faithful",
            inputs=synth_mr.inputs_mr,
            base_dir=synth_mr.base_dir,
            splits=synth_mr.splits,
            rosmap_precomputed_dir=synth_mr.tmp_path / "rosmap_pc",
            rosmap_metadata_csv=synth_mr.tmp_path / "meta.csv",
            ckpt_root=synth_mr.tmp_path / "ckpts",
            canonical_config_path=synth_mr.tmp_path / "canonical.yaml",
            default_config_path=synth_mr.tmp_path / "default.yaml",
            out_dir=synth_mr.out_dir,
            device="cpu",
            n_folds=5,
            multiregion=True,
        )


def test_whole_region_missing_raises(synth_mr, tmp_path):
    # A region dir with NO .pt for ANY scored donor is a misconfiguration (wrong
    # path), not the per-donor MEC gap; the padded loader must raise rather than
    # silently return an all-zero region + all-False mask (dropping the region).
    empty_mec = tmp_path / "pb" / "MEC_empty"
    empty_mec.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="the whole region is absent"):
        rft.load_seaad_inputs(
            pseudobulk_dir=synth_mr.pseudobulk_dir,
            cell_tensor_dir=synth_mr.cell_tensor_dir,
            gene_names_npy=_REAL_GENE_NAMES,
            cohort=synth_mr.cohort,
            donor_ids=_DONORS,
            mtg_pseudobulk_dir=synth_mr.mtg_dir,
            mec_pseudobulk_dir=empty_mec,
        )
