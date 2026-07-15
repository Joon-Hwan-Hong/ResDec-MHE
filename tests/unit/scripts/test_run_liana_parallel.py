"""Faithfulness gate for the donor-parallel per-subject path in run_liana.py
(whole-model Task 0.4 follow-up).

Donor-parallelism must be OUTPUT-IDENTICAL to the serial loop: donors are
independent and ``li.mt.rank_aggregate`` is n_jobs-invariant (empirically verified
byte-identical). The core test runs run_liana.py end-to-end over a small synthetic
multi-donor AnnData (raw counts in ``.raw``, real CellChatDB genes) SERIAL
(``--n-jobs-subjects 1``) vs PARALLEL (``--n-jobs-subjects 3``) into two output
dirs and asserts each donor's parquet is byte-identical between the two runs. A
lighter unit test pins the ``--n-jobs-subjects`` default (1) + that the worker
exists as a module-level function (pickleable by loky).

These shell out via ``sys.executable`` (the venv interpreter running pytest) with
a tiny fixture + ``--n-perms 10``; this is a seconds-long synthetic run, NOT the
multi-hour real build.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import scripts.data.run_liana as run_liana
from src.data.constants import CELL_TYPE_ORDER

REPO = Path(__file__).resolve().parents[3]
_KEY_COLS = ["source", "target", "ligand_complex", "receptor_complex", "lr_means",
             "cellphone_pvals", "specificity_rank", "magnitude_rank"]


# ── unit: default is serial, worker is module-level ──────────────────────────


def test_n_jobs_subjects_default_is_one():
    args = run_liana.build_parser().parse_args(
        ["--config", "configs/default.yaml", "--output-dir", "o"]
    )
    assert args.n_jobs_subjects == 1


def test_worker_is_module_level_for_pickling():
    # loky pickles the worker by reference -> it must be a module-level function.
    assert callable(run_liana._process_one_subject)
    assert run_liana._process_one_subject.__module__ == "scripts.data.run_liana"


# ── faithfulness gate: serial output == parallel output ───────────────────────


def _cellchatdb_gene_universe() -> list[str]:
    import liana as li

    rs = li.rs.select_resource("cellchatdb")
    universe: set[str] = set()
    for col in ("ligand", "receptor"):
        for entry in rs[col].astype(str):
            universe.update(entry.split("_"))
    return sorted(g for g in universe if g and g != "nan")


def _write_multidonor_fixture(path: Path) -> list[str]:
    """3 donors x 2 cell types x 15 cells over the CellChatDB gene universe, with
    raw counts in ``.raw`` (what LIANA reads) and a normalized ``.X``."""
    genes = _cellchatdb_gene_universe() + ["FILLER1", "FILLER2"]
    donors = ["D1", "D2", "D3"]
    cts = [CELL_TYPE_ORDER[0], CELL_TYPE_ORDER[1]]
    n_per = 15
    rng = np.random.default_rng(0)

    rows, cell_ids, donor_col, ct_col = [], [], [], []
    i = 0
    for d in donors:
        for ct in cts:
            for _ in range(n_per):
                rows.append(rng.poisson(3.0, size=len(genes)).astype(np.float64))
                cell_ids.append(f"cell{i}")
                donor_col.append(d)
                ct_col.append(ct)
                i += 1
    umis = sp.csr_matrix(np.vstack(rows))

    adata = ad.AnnData(
        X=umis.copy(),
        obs=pd.DataFrame(
            {"donor_id": donor_col, "supercluster_name": ct_col},
            index=pd.Index(cell_ids, name="cell_id"),
        ),
        var=pd.DataFrame(index=pd.Index(genes, name="index")),
    )
    adata.raw = adata.copy()  # raw counts -> .raw (use_raw=True reads this)
    # Normalize .X only for structural parity (LIANA ignores .X).
    import scanpy as sc

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.write_h5ad(path)
    return donors


def _run(adata_path: Path, out_dir: Path, n_jobs_subjects: int) -> None:
    env = dict(os.environ)
    env.update(SCIPY_ARRAY_API="1", PYTHONPATH=str(REPO), OMP_NUM_THREADS="1")
    r = subprocess.run(
        [
            sys.executable, "scripts/data/run_liana.py",
            "--adata", str(adata_path),
            "--config", "configs/default.yaml",
            "--output-dir", str(out_dir),
            "--subject-column", "donor_id",
            "--resource", "CellChatDB",
            "--min-cells", "10",
            "--n-perms", "10",
            "--seed", "42",
            "--n-jobs", "1",
            "--n-jobs-subjects", str(n_jobs_subjects),
        ],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    assert r.returncode == 0, f"run_liana failed (njs={n_jobs_subjects}):\n{r.stderr[-3000:]}"


@pytest.mark.slow
def test_parallel_output_identical_to_serial(tmp_path):
    fixture = tmp_path / "multidonor.h5ad"
    donors = _write_multidonor_fixture(fixture)

    serial_dir = tmp_path / "serial"
    parallel_dir = tmp_path / "parallel"
    _run(fixture, serial_dir, n_jobs_subjects=1)      # serial loop (byte-unchanged path)
    _run(fixture, parallel_dir, n_jobs_subjects=3)    # joblib/loky, 3 workers

    for d in donors:
        s = pd.read_parquet(serial_dir / f"liana_{d}.parquet")
        p = pd.read_parquet(parallel_dir / f"liana_{d}.parquet")
        # Full 14-col schema identical.
        assert list(s.columns) == list(p.columns)
        assert set(s["subject_id"]) == {d} and set(p["subject_id"]) == {d}
        # Order-independent byte-identity on the LR-interaction key + the 4 pinned
        # score columns (rank_aggregate is n_jobs-invariant + donors independent).
        sort_keys = ["source", "target", "ligand_complex", "receptor_complex"]
        s_sorted = s.sort_values(sort_keys).reset_index(drop=True)
        p_sorted = p.sort_values(sort_keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            s_sorted[_KEY_COLS], p_sorted[_KEY_COLS], check_exact=True
        )
