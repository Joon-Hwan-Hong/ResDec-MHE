"""Regression tests for the Tier-C extract scripts ``is_stale`` skip path.

Pre-fix bug: each Tier-C extract main() built a ``basis_config`` (the dict
of CLI / method args) that fed into the ``is_stale`` pre-flight check, and
a separate ``full_config`` (basis_config extended with runtime-determined
shape fields like ``n_subjects`` / ``n_cell_types`` / ``n_genes``) that
was passed to ``append_extraction_manifest_record``. Because
``config_hash_of(basis_config) != config_hash_of(full_config)`` (the
extended dict has additional keys), the manifest's ``config_hash`` never
matched the basis-config hash that the next run's ``is_stale`` checked
against — so ``is_stale`` always returned True, and the skip-when-fresh
path was unreachable. ``--force`` still worked, but the no-force "skip if
fresh" semantics never triggered, causing every Tier-C extract to re-run.

Fix: pass ``basis_config`` (the dict that drove the staleness check) to
``append_extraction_manifest_record`` so the manifest's ``config_hash``
equals what the next run's ``is_stale`` recomputes from the basis CLI
args. The runtime-determined ``n_subjects`` / etc. continue to flow into
``provenance.json`` only, where they're informational and not part of the
hash basis.

This test parametrizes across all five Tier-C extract scripts:
``gene_attention_gate_extract``, ``isab_attention_extract``,
``granular_cross_attention_extract``, ``region_attention_extract``,
``pma_attention_extract``. For each we monkey-patch ``extract_one_fold``
to return a deterministic small fixture (so the test does not require a
real ckpt + datamodule), invoke ``main()`` once to populate outputs +
manifest, then invoke a second time without ``--force`` and assert the
log line "Output is fresh per manifest" appears AND the NPZ file's mtime
is unchanged AND no extra manifest record was appended.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.support.driver_args import args_for


# --------------------------------------------------------------------------- #
# Per-script harness: returns (module, mk_fake_one_fold, npz_basename,        #
# expected_aggregator).                                                        #
# ``mk_fake_one_fold`` is a function ``(args, fold, device) -> dict`` that    #
# returns the same shape of dict ``main`` expects from ``extract_one_fold``.  #
# ``expected_aggregator`` is the NPZ key whose array will be size-summed in   #
# the assertion (just a smoke check that the script ran end-to-end).          #
# --------------------------------------------------------------------------- #
def _gene_attention_gate_fixture() -> dict[str, Any]:
    n_val, n_ct, n_genes = 4, 2, 3
    rng = np.random.default_rng(0)

    def fake_extract_one_fold(args, fold, device):
        return {
            "subject_ids": np.array([f"S{fold}_{i}" for i in range(n_val)],
                                    dtype=object),
            "pseudobulk": rng.normal(size=(n_val, n_ct, n_genes)).astype(
                np.float32,
            ),
            "gate_hgt": rng.uniform(0, 1, size=(n_ct, n_genes)).astype(
                np.float32,
            ),
            "gate_ct": rng.uniform(0, 1, size=(n_ct, n_genes)).astype(
                np.float32,
            ),
            "fold": np.full(n_val, fold, dtype=np.int32),
        }

    return {
        "module_path": (
            "scripts.resdec_mhe.interpretability.gene_attention_gate_extract"
        ),
        "fake_extract_one_fold": fake_extract_one_fold,
        "npz_basename": "gene_gate_per_subject.npz",
    }


def _isab_attention_fixture() -> dict[str, Any]:
    n_val, n_ct, n_layers, n_inducing = 4, 2, 2, 3
    rng = np.random.default_rng(1)

    def fake_extract_one_fold(args, fold, device):
        return {
            "subject_ids": np.array([f"S{fold}_{i}" for i in range(n_val)],
                                    dtype=object),
            "isab_attention": rng.uniform(
                0, 1, size=(n_val, n_ct, n_layers, n_inducing),
            ).astype(np.float32),
            "fold": np.full(n_val, fold, dtype=np.int32),
        }

    return {
        "module_path": (
            "scripts.resdec_mhe.interpretability.isab_attention_extract"
        ),
        "fake_extract_one_fold": fake_extract_one_fold,
        "npz_basename": "isab_attention_per_subject.npz",
    }


def _granular_cross_attention_fixture() -> dict[str, Any]:
    n_val, n_q, n_k = 4, 3, 3
    rng = np.random.default_rng(2)

    def fake_extract_one_fold(args, fold, device):
        # Each row over n_k softmaxes to ~1 (mean of two softmax dists).
        attn = rng.uniform(0, 1, size=(n_val, n_q, n_k)).astype(np.float32)
        attn /= attn.sum(axis=-1, keepdims=True)
        return {
            "subject_ids": np.array([f"S{fold}_{i}" for i in range(n_val)],
                                    dtype=object),
            "q_to_k_attention": attn,
            "fold": np.full(n_val, fold, dtype=np.int32),
        }

    return {
        "module_path": (
            "scripts.resdec_mhe.interpretability.granular_cross_attention_extract"
        ),
        "fake_extract_one_fold": fake_extract_one_fold,
        "npz_basename": "granular_cross_attention_per_subject.npz",
    }


def _region_attention_fixture() -> dict[str, Any]:
    n_val, R = 4, 6  # REGION_ORDER has 6 entries
    rng = np.random.default_rng(3)

    def fake_extract_one_fold(args, fold, device):
        attn = rng.uniform(0, 1, size=(n_val, R)).astype(np.float32)
        attn /= attn.sum(axis=-1, keepdims=True)
        return {
            "subject_ids": np.array([f"S{fold}_{i}" for i in range(n_val)],
                                    dtype=object),
            "region_attention": attn,
            "fold": np.full(n_val, fold, dtype=np.int32),
        }

    return {
        "module_path": (
            "scripts.resdec_mhe.interpretability.region_attention_extract"
        ),
        "fake_extract_one_fold": fake_extract_one_fold,
        "npz_basename": "region_attention_per_subject.npz",
    }


def _pma_attention_fixture() -> dict[str, Any]:
    n_val, n_ct, n_heads = 4, 2, 4
    rng = np.random.default_rng(4)

    def fake_extract_one_fold(args, fold, device):
        return {
            "subject_ids": np.array([f"S{fold}_{i}" for i in range(n_val)],
                                    dtype=object),
            "pma_attention": rng.uniform(
                0, 1, size=(n_val, n_ct, n_heads),
            ).astype(np.float32),
            "fold": np.full(n_val, fold, dtype=np.int32),
        }

    return {
        "module_path": (
            "scripts.resdec_mhe.interpretability.pma_attention_extract"
        ),
        "fake_extract_one_fold": fake_extract_one_fold,
        "npz_basename": "pma_attention_per_subject.npz",
    }


_FIXTURES = [
    _gene_attention_gate_fixture(),
    _isab_attention_fixture(),
    _granular_cross_attention_fixture(),
    _region_attention_fixture(),
    _pma_attention_fixture(),
]


# --------------------------------------------------------------------------- #
# Helper: build the argparse Namespace that ``main()`` expects.                #
# --------------------------------------------------------------------------- #
def _build_args(module, out_dir: Path, manifest_path: Path, *, force: bool = False
                ) -> argparse.Namespace:
    """Every dest ``module``'s own parser declares, with the Tier-C fields set.

    DERIVED PER PRODUCER, which is what makes "all 5 scripts share the schema" a tested
    claim rather than a comment: ``args_for`` raises on an override naming a dest the
    parser does not declare, so a producer that drifts off the shared schema fails here
    instead of quietly running its own defaults.
    """
    return args_for(
        module,
        config="configs/resdec_mhe/canonical.yaml",
        pred_root="outputs/canonical/p5_canonical_seed42",
        splits_path="outputs/splits.json",
        out_dir=str(out_dir),
        metadata_path=None,
        precomputed_dir=None,
        manifest_path=str(manifest_path),
        force=force,
    )


# --------------------------------------------------------------------------- #
# The regression test: parametrized over all 5 Tier-C extract scripts.         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("fixture", _FIXTURES,
                         ids=[f["module_path"].rsplit(".", 1)[-1]
                              for f in _FIXTURES])
def test_is_stale_skip_when_fresh_output_exists(
    fixture, tmp_path, monkeypatch, caplog,
):
    """After a successful run, a second invocation without --force detects
    the existing output as fresh (matching basis_config_hash) and skips.

    This is the regression test for the Tier-C is_stale bug: prior to the
    fix, the manifest stored ``config_hash_of(extended_config)`` while
    is_stale recomputed ``config_hash_of(basis_config)`` — so the hashes
    NEVER matched, ``is_stale`` always returned True, and the skip path
    was unreachable. After the fix, the manifest stores
    ``config_hash_of(basis_config)``, and the skip path triggers as
    designed.
    """
    module = importlib.import_module(fixture["module_path"])
    monkeypatch.setattr(
        module, "extract_one_fold", fixture["fake_extract_one_fold"],
    )

    out_dir = tmp_path / "out"
    manifest_path = tmp_path / "manifest.json"

    # ---- First run: produces NPZ, provenance, manifest record. ----------- #
    args1 = _build_args(module, out_dir, manifest_path)
    rc1 = module.main(args1)
    assert rc1 == 0, "first run must succeed"
    out_npz = out_dir / fixture["npz_basename"]
    assert out_npz.is_file(), (
        f"first run must produce {out_npz!r}"
    )
    assert manifest_path.is_file(), (
        f"first run must write manifest at {manifest_path!r}"
    )
    n_records_before = len(
        json.loads(manifest_path.read_text())["records"]
    )
    assert n_records_before == 1, (
        f"first run must append exactly 1 manifest record, got "
        f"{n_records_before}"
    )
    mtime_before = out_npz.stat().st_mtime_ns

    # Sleep briefly so any rewrite would be detectable on filesystems with
    # coarse mtime resolution.
    time.sleep(0.01)

    # ---- Second run: identical args, no --force. Must skip. -------------- #
    args2 = _build_args(module, out_dir, manifest_path)
    caplog.clear()
    with caplog.at_level(logging.INFO,
                         logger=fixture["module_path"]):
        rc2 = module.main(args2)
    assert rc2 == 0, "second run must succeed via skip path"

    # The hallmark log line proving the skip path triggered.
    assert any(
        "Output is fresh per manifest" in rec.message
        for rec in caplog.records
    ), (
        "Second run must log 'Output is fresh per manifest' — proving the "
        "is_stale skip path actually triggered. Captured log records: "
        f"{[rec.message for rec in caplog.records]}"
    )

    # NPZ must NOT have been re-written.
    mtime_after = out_npz.stat().st_mtime_ns
    assert mtime_after == mtime_before, (
        "skip path must not re-write the NPZ — the bug pre-fix re-wrote on "
        "every invocation because is_stale always returned True"
    )

    # No additional manifest records appended.
    n_records_after = len(
        json.loads(manifest_path.read_text())["records"]
    )
    assert n_records_after == n_records_before, (
        f"skip path must not append a manifest record; got "
        f"{n_records_before} -> {n_records_after}"
    )
