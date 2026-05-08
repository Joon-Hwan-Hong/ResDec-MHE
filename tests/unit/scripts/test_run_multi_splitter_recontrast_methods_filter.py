"""Regression tests for the ``--methods`` filter on
``run_multi_splitter_recontrast.py``.

The filter must:
- Default to processing every entry in ``NPZ_TARGETS`` when ``--methods`` is
  omitted (current behavior, not exercised here — covered by the empty-set
  test indirectly by negation: an unknown name produces zero per-NPZ work).
- Skip every ``NPZ_TARGETS`` entry whose ``method`` is not in the filter.
- Accept a comma-separated list and process only those methods.

We invoke ``main()`` in-process with a tiny synthetic cohort (no real NPZs).
Methods that pass the filter then fall into the ``skipped`` list with reason
``"NPZ missing"`` (since the test fixture has no real attribution NPZs); we
verify the filter contract by inspecting which (method, splitter) pairs
appear (or don't) in the resulting ``summary.json``.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops"
    / "run_multi_splitter_recontrast.py"
)


@pytest.fixture(scope="module")
def mod():
    """Import the script under a stable module name."""
    spec = importlib.util.spec_from_file_location(
        "run_multi_splitter_recontrast", SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_multi_splitter_recontrast"] = module
    spec.loader.exec_module(module)
    return module


def _make_fixture(tmp_path: Path) -> dict[str, Path]:
    """Build minimal metadata.csv + splits.json + gene_names.npy in tmp_path.

    The cohort needs enough subjects with finite gpath / cogn_global / age_death
    / msex / educ / apoe_genotype / for every splitter to succeed (CEM strict,
    CEM-loose, CEM-Bocancea all need at least 1 paired match). We construct
    n=80 deterministic subjects spanning all relevant covariate values so all
    six splitters return non-empty (resilient, vulnerable) tuples.
    """
    rng = np.random.default_rng(2026)
    n = 80
    ids = [f"S{i:04d}" for i in range(n)]
    gpath = rng.uniform(0.1, 4.0, n)
    cogn = rng.normal(0, 1, n)
    metadata = pd.DataFrame({
        "projid": np.arange(n),
        "ROSMAP_IndividualID": ids,
        "gpath": gpath,
        "cogn_global": cogn,
        "age_death": rng.uniform(70, 95, n),
        "msex": rng.integers(0, 2, n),
        "educ": rng.integers(8, 21, n),
        # apoe_genotype values that map to e4 counts via apoe_e4_count_label.
        # Mix 33 (count=0), 34 (count=1), 44 (count=2).
        "apoe_genotype": rng.choice([33.0, 34.0, 44.0], size=n),
    })
    metadata_csv = tmp_path / "metadata.csv"
    metadata.to_csv(metadata_csv, index=False)

    # Splits: one fold containing all subjects in train+val so the cohort
    # filter retains them all.
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps({
        "folds": [
            {"train": ids[: n // 2], "val": ids[n // 2 :], "test": []},
        ],
    }))

    # gene_names: not actually consumed when no NPZs match, but the script
    # reads it unconditionally at startup.
    gene_names_npy = tmp_path / "gene_names.npy"
    np.save(gene_names_npy, np.array(["G0", "G1", "G2"], dtype=object))

    # canres CSV: needs a "residual" column. Empty file with header is fine
    # since CANRES splitter is the only one that consumes it and it uses
    # quantile() which works on any finite values.
    canres_csv = tmp_path / "canres.csv"
    pd.DataFrame({
        "ROSMAP_IndividualID": ids,
        "residual": rng.normal(0, 1, n),
    }).to_csv(canres_csv, index=False)

    return {
        "metadata_csv": metadata_csv,
        "splits_path": splits_path,
        "gene_names_npy": gene_names_npy,
        "canres_csv": canres_csv,
    }


def _invoke_main(
    mod, fixture_paths: dict[str, Path], out_base: Path,
    methods: str | None,
) -> dict:
    """Run ``main()`` with ``--methods`` and return the parsed ``summary.json``."""
    argv = [
        "run_multi_splitter_recontrast",
        f"--metadata-csv={fixture_paths['metadata_csv']}",
        f"--splits-path={fixture_paths['splits_path']}",
        f"--gene-names-npy={fixture_paths['gene_names_npy']}",
        f"--canres-csv={fixture_paths['canres_csv']}",
        f"--out-base={out_base}",
    ]
    if methods is not None:
        argv.append(f"--methods={methods}")
    saved_argv = sys.argv
    try:
        sys.argv = argv
        rc = mod.main()
    finally:
        sys.argv = saved_argv
    assert rc == 0
    summary = json.loads((out_base / "summary.json").read_text())
    return summary


def test_unknown_method_yields_empty_per_npz(mod, tmp_path):
    """Filter to a method name not in NPZ_TARGETS: every splitter section
    should have an empty ``per_npz`` and no ``skipped`` rows for that name."""
    fx = _make_fixture(tmp_path)
    out_base = tmp_path / "out"
    summary = _invoke_main(mod, fx, out_base, methods="this_is_not_a_real_method")

    # All splitters were attempted (cohort fixture is sized to make every
    # splitter return non-empty).
    assert set(summary["splitters"].keys()) >= {
        "BOCANCEA", "RAW", "CANRES", "CEM_STRICT", "CEM_BOC", "CEM_LOOSE",
    }
    # Every splitter must report an EMPTY per_npz under the unknown filter.
    for sname, sblock in summary["splitters"].items():
        if "error" in sblock:
            continue  # splitter compute itself failed (acceptable for fixture)
        assert sblock["per_npz"] == {}, (
            f"splitter {sname} unexpectedly processed entries under unknown "
            f"--methods filter: {sblock['per_npz']}"
        )
    # No `skipped` row should mention the unknown method either.
    for skip in summary["skipped"]:
        assert skip["method"] != "this_is_not_a_real_method"


def test_explicit_filter_selects_only_those_methods(mod, tmp_path):
    """Passing ``--methods captum_ig,gradient_shap`` must restrict the
    attempted (method) set to exactly those two.
    """
    fx = _make_fixture(tmp_path)
    out_base = tmp_path / "out"
    selected = {"captum_ig", "gradient_shap"}
    summary = _invoke_main(
        mod, fx, out_base, methods=",".join(sorted(selected)),
    )

    # Collect every method name that was either processed (per_npz) or
    # skipped with a reason. With no real NPZs in tmp_path, all matches go
    # to `skipped` with reason "NPZ missing".
    visited: set[str] = set()
    for sblock in summary["splitters"].values():
        if "error" in sblock:
            continue
        for key in sblock["per_npz"]:
            # key is "<model_target>/<method>"
            visited.add(key.split("/", 1)[1])
    for skip in summary["skipped"]:
        visited.add(skip["method"])

    # Every visited method must be one of the requested ones.
    extra = visited - selected
    assert not extra, f"filter leaked: also visited {extra}"
    # And we must have visited at least one (otherwise the filter let nothing
    # through, which would be a regression).
    assert visited, "filter excluded everything; expected captum_ig + gradient_shap"


def test_no_filter_visits_all_distinct_methods(mod, tmp_path):
    """Sanity: with ``--methods`` omitted, every distinct method name in
    NPZ_TARGETS gets attempted (default behavior preserved)."""
    fx = _make_fixture(tmp_path)
    out_base = tmp_path / "out"
    summary = _invoke_main(mod, fx, out_base, methods=None)

    visited: set[str] = set()
    for sblock in summary["splitters"].values():
        if "error" in sblock:
            continue
        for key in sblock["per_npz"]:
            visited.add(key.split("/", 1)[1])
    for skip in summary["skipped"]:
        visited.add(skip["method"])

    expected = {entry[1] for entry in mod.NPZ_TARGETS}
    missing = expected - visited
    assert not missing, (
        f"default (no --methods) should attempt every NPZ_TARGETS method; "
        f"missing: {missing}"
    )
