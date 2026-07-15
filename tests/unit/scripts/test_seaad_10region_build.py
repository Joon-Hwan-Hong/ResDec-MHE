"""Tests for the 10-region extension of the SEA-AD pseudobulk + cell-tensor
builders (whole-model Tasks 0.2/0.3).

The shared ``REGION_INPUTS`` (in ``build_seaad_pseudobulk``, imported by
``build_seaad_cell_tensors``) is extended from the 3 Phase-2/3.1 regions to all
10. These are static assertions: the roster, the design-section-7 region_slot
mapping, the OOD sentinel for V1C/FI, that both builders accept all 10 regions,
that the pseudobulk RECIPE constants are unchanged, and that the two serial
drivers are well-formed. No builder is executed here.
"""
from __future__ import annotations

from pathlib import Path

from src.data.constants import REGION_ORDER
from scripts.resdec_mhe.resilience_ops.build_seaad_pseudobulk import (
    REGION_INPUTS,
    _OOD_REGION_SLOT,
    TARGET_SUM,
    DEFAULT_PANEL,
)

ROOT = Path(__file__).resolve().parents[3]
_NEW_REGIONS = ["AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"]
_PHASE2_REGIONS = ["DFC", "MTG", "MEC"]
_VENV_PY = "/host/milan/tank/Joon/proj_ml_snrna/.venv/bin/python"
# Design 2026-07-14 whole-model interp section 7 slot mapping for the new regions.
_EXPECTED_SLOTS = {
    "AnG": REGION_ORDER.index("AG"),
    "ITG": REGION_ORDER.index("MTC"),
    "STG": REGION_ORDER.index("MTC"),
    "LEC": REGION_ORDER.index("EC"),
    "HIP": REGION_ORDER.index("HC"),
    "FI": _OOD_REGION_SLOT,   # pure OOD, no model slot
    "V1C": _OOD_REGION_SLOT,  # pure OOD, no model slot
}


def test_region_inputs_has_all_ten():
    assert set(REGION_INPUTS) == set(_PHASE2_REGIONS) | set(_NEW_REGIONS)
    assert len(REGION_INPUTS) == 10


def test_ood_sentinel_is_out_of_range():
    # V1C/FI have no model slot; the sentinel must be OUTSIDE the valid 0..5 range
    # so any accidental index into a REGION_ORDER-length tensor errors loudly.
    assert _OOD_REGION_SLOT == len(REGION_ORDER)
    assert _OOD_REGION_SLOT >= len(REGION_ORDER)


def test_new_region_slots_match_design():
    for r, slot in _EXPECTED_SLOTS.items():
        assert REGION_INPUTS[r]["region_slot"] == slot, r


def test_new_region_paths_well_formed():
    for r in _NEW_REGIONS:
        h5ad = REGION_INPUTS[r]["h5ad"]
        parquet = REGION_INPUTS[r]["parquet"]
        assert h5ad.name == f"SEAAD_{r}_RNAseq_final-nuclei.2026-06-22.h5ad", r
        assert "SEA-AD/snRNAseq" in str(h5ad), r
        assert parquet.parts[-2:] == (r, "per_nucleus_annotation.parquet"), r


def test_both_builders_accept_all_ten_regions():
    # Both use argparse choices=list(REGION_INPUTS), so extending the dict is
    # sufficient. Assert the choices list resolves to all 10 for each parser.
    import argparse

    from scripts.resdec_mhe.resilience_ops import (
        build_seaad_pseudobulk as pb,
        build_seaad_cell_tensors as ct,
    )

    for mod in (pb, ct):
        parser = argparse.ArgumentParser()
        parser.add_argument("--region", choices=list(mod.REGION_INPUTS))
        for r in _NEW_REGIONS + _PHASE2_REGIONS:
            assert parser.parse_args(["--region", r]).region == r


def test_pseudobulk_recipe_constants_unchanged():
    # Recipe-invariance guard: the normalize_total target + the 4785 panel are the
    # load-bearing recipe constants; the 10-region change must not touch them.
    assert TARGET_SUM == 1e4
    assert DEFAULT_PANEL.parts[-2:] == ("precomputed", "gene_names.npy")


# --- driver smoke tests (static text; drivers never executed here) ---

def _driver(name: str) -> str:
    return (ROOT / "scripts" / "resdec_mhe" / "whole_model" / name).read_text()


def test_drivers_exist():
    for name in ("run_pseudobulk_10region.sh", "run_cell_tensors_10region.sh"):
        assert (ROOT / "scripts" / "resdec_mhe" / "whole_model" / name).is_file()


def test_drivers_are_fail_fast_venv_serial():
    for name in ("run_pseudobulk_10region.sh", "run_cell_tensors_10region.sh"):
        text = _driver(name)
        assert "set -euo pipefail" in text
        assert _VENV_PY in text
        for line in text.splitlines():
            if line.strip().endswith("&"):
                raise AssertionError(f"{name} backgrounds a command: {line!r}")


def test_drivers_cover_seven_new_regions_only():
    # Check the REGIONS array (the behavior), not the whole text: comments legitimately
    # name DFC/MTG/MEC to explain they are deliberately excluded from the loop.
    for name in ("run_pseudobulk_10region.sh", "run_cell_tensors_10region.sh"):
        text = _driver(name)
        regions_line = next(
            l for l in text.splitlines() if l.strip().startswith("REGIONS=(")
        )
        for r in _NEW_REGIONS:
            assert r in regions_line, f"{name} REGIONS missing {r}"
        for r in _PHASE2_REGIONS:
            assert r not in regions_line, f"{name} REGIONS must not include {r}"


def test_drivers_invoke_correct_builder_and_sentinels():
    pb_text = _driver("run_pseudobulk_10region.sh")
    assert "build_seaad_pseudobulk.py --region" in pb_text
    assert "PSEUDOBULK_10REGION_DONE" in pb_text
    ct_text = _driver("run_cell_tensors_10region.sh")
    assert "build_seaad_cell_tensors.py --region" in ct_text
    assert "CELLTENSORS_10REGION_DONE" in ct_text


# --- MTG/MEC cell-tensor gap-fix driver (D10) ---
# G0 needs cell-tensors for all 10 regions; MTG/MEC were skipped (wrongly assumed
# built in Phase 4.1, which built only DFC), so a separate driver closes the gap
# with the SAME builder + defaults as the 8 already-built regions.

def test_mtg_mec_celltensor_driver_exists_fail_fast_venv_serial():
    text = _driver("run_cell_tensors_mtg_mec.sh")
    assert "set -euo pipefail" in text
    assert _VENV_PY in text
    for line in text.splitlines():
        if line.strip().endswith("&"):
            raise AssertionError(f"driver backgrounds a command: {line!r}")


def test_mtg_mec_driver_covers_mtg_mec_only():
    text = _driver("run_cell_tensors_mtg_mec.sh")
    regions_line = next(
        l for l in text.splitlines() if l.strip().startswith("REGIONS=(")
    )
    for r in ("MTG", "MEC"):
        assert r in regions_line, f"MTG/MEC driver REGIONS missing {r}"
    # It must NOT re-run DFC or any of the 7 already-built regions.
    for r in ["DFC"] + _NEW_REGIONS:
        assert r not in regions_line, f"MTG/MEC driver must not include {r}"


def test_mtg_mec_driver_invokes_builder_and_sentinel():
    text = _driver("run_cell_tensors_mtg_mec.sh")
    assert "build_seaad_cell_tensors.py --region" in text
    assert "CELLTENSORS_MTG_MEC_DONE" in text
    # Same per-worker thread pinning as the 7-region driver (OMP_NUM_THREADS=16).
    assert "OMP_NUM_THREADS=16" in text
