"""Task 5.2 (remainder): NEGATIVE-CONTROL substrates for the SEA-AD replication.

Phase 5 (Analysis 1) companion to ``freeze_moderation_substrate.py``. The observed
substrate sign-concordance (SEA-AD interaction signs vs the frozen ROSMAP signs)
is (partially) significant against the composition-matched null. A negative
control establishes that this signal is SPECIFIC to the discovered moderation
substrate rather than a global artifact of the two cohorts sharing a marginal
sign bias: for ``(cell_type, gene)`` pairs that are NOT in the ROSMAP moderation
substrate, the SEA-AD interaction sign should NOT concord with the ROSMAP sign
beyond chance.

Two control "substrates" are produced, each in the SAME schema the existing
replication drivers consume from ``frozen_substrate.csv`` (``run_seaad_replication``
and ``run_seaad_replication_null`` both take ``--frozen <csv>`` and read
``cell_type, gene, effect_sign, sign_interpretable``), so those drivers run on a
control CSV UNCHANGED:

1. ``control_ct`` -- pairs whose cell_type is a CONTROL cell type: a supercluster
   with ZERO pairs in the frozen substrate (``CELL_TYPE_ORDER`` minus the frozen
   substrate's cell_types). Only ``sign_interpretable == True`` rows of the FULL
   ROSMAP interaction table are eligible, and a SEEDED random sample of size
   ``min(len(frozen), available)`` is drawn so the concordance denominator is
   comparable to the real substrate.
2. ``housekeeping`` -- pairs whose gene is a canonical housekeeping gene
   (``HOUSEKEEPING_GENES`` intersected with the panel), across ALL 31 cell types,
   keeping ``sign_interpretable == True``. Housekeeping genes are expressed
   everywhere with no expected resilience-moderation role.

For BOTH controls the ``effect_sign`` and interaction betas/CIs pass through from
the FULL (un-thresholded) ROSMAP interaction table, and ``sign_interpretable`` is
recomputed EXACTLY as the freeze does (the interaction 95% CI excludes 0:
``ci_lo_95 > 0`` or ``ci_hi_95 < 0``; a NaN CI is False).

BUILD-ONLY: the pure ``build_control_substrates`` core does no I/O; the CLI
defaults point at the real inputs but must be run in the execution session, not
here.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.constants import CELL_TYPE_ORDER

logger = logging.getLogger("build_control_substrate")

_ROOT = Path(__file__).resolve().parents[3]

# Real inputs (CLI defaults; the pure core is fed already-loaded DataFrames).
DEFAULT_INTERACTION = (
    _ROOT
    / "outputs"
    / "canonical"
    / "cogn_residual"
    / "resilience_operationalization"
    / "cohort_inference"
    / "interaction_term_de"
    / "per_ct_gene.csv"
)
DEFAULT_FROZEN = _ROOT / "outputs" / "replication" / "frozen_substrate.csv"
DEFAULT_OUT_DIR = _ROOT / "outputs" / "replication"

DEFAULT_SEED: int = 42

# Canonical housekeeping panel: expressed-everywhere reference genes with no
# expected resilience-moderation role. Ordered, de-duplicated; the builder
# intersects this with the genes present in the interaction table and records
# which were found vs absent from the panel.
HOUSEKEEPING_GENES: tuple[str, ...] = (
    "ACTB",
    "GAPDH",
    "B2M",
    "HPRT1",
    "TBP",
    "PPIA",
    "RPL13A",
    "YWHAZ",
    "SDHA",
    "UBC",
    "GUSB",
    "PGK1",
    "TFRC",
    "RPLP0",
    "POLR2A",
    "EEF1A1",
    "ACTG1",
)

# On-disk control-substrate schema. A superset of the columns the replication
# drivers read (cell_type, gene, effect_sign, sign_interpretable) and a subset of
# the frozen-substrate schema (no consensus q / direction columns, which the
# drivers do not consume), so a control CSV is drop-in for ``--frozen``.
_OUTPUT_COLUMNS = [
    "cell_type",
    "gene",
    "effect_sign",
    "beta_interaction",
    "se_interaction",
    "beta_interaction_ci_lo_95",
    "beta_interaction_ci_hi_95",
    "sign_interpretable",
]


def _sign_interpretable(interaction_df: pd.DataFrame) -> np.ndarray:
    """CI-excludes-0 flag, computed EXACTLY as ``freeze_substrate`` (NaN -> False).

    ``(ci_lo_95 > 0) | (ci_hi_95 < 0)``; NaN comparisons yield ``False`` in pandas,
    so a NaN CI (undefined estimand) maps to ``False`` with no explicit fill.
    """
    ci_lo = interaction_df["beta_interaction_ci_lo_95"]
    ci_hi = interaction_df["beta_interaction_ci_hi_95"]
    return ((ci_lo > 0) | (ci_hi < 0)).to_numpy(dtype=bool)


def control_cell_types(
    frozen_df: pd.DataFrame, *, cell_type_order: Sequence[str] = CELL_TYPE_ORDER
) -> list[str]:
    """Control cell types = ``cell_type_order`` minus the frozen substrate's CTs.

    A control cell type is a supercluster with ZERO pairs in the frozen substrate.
    Returned in ``cell_type_order`` order so the set is reproducible.
    """
    frozen_cts = set(frozen_df["cell_type"].astype(str))
    return [ct for ct in cell_type_order if ct not in frozen_cts]


def partition_housekeeping(
    interaction_df: pd.DataFrame, housekeeping_genes: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Split the housekeeping list into (present-in-panel, absent-from-panel).

    De-duplicates ``housekeeping_genes`` while preserving first-seen order. The
    panel is the set of genes present in ``interaction_df``.
    """
    panel = set(interaction_df["gene"].astype(str))
    ordered_unique = list(dict.fromkeys(str(g) for g in housekeeping_genes))
    present = [g for g in ordered_unique if g in panel]
    missing = [g for g in ordered_unique if g not in panel]
    return present, missing


def _project(df: pd.DataFrame) -> pd.DataFrame:
    """Select the output schema, sorted by ``(cell_type, gene)`` for a stable hash."""
    return (
        df[_OUTPUT_COLUMNS]
        .sort_values(["cell_type", "gene"], kind="mergesort")
        .reset_index(drop=True)
    )


def build_control_substrates(
    interaction_df: pd.DataFrame,
    frozen_df: pd.DataFrame,
    *,
    housekeeping_genes: Sequence[str],
    n_control_ct_target: int | None = None,
    seed: int = DEFAULT_SEED,
    cell_type_order: Sequence[str] = CELL_TYPE_ORDER,
) -> dict[str, pd.DataFrame | int]:
    """Build the two negative-control substrates (pure, no I/O).

    Parameters
    ----------
    interaction_df
        The FULL ROSMAP per-(cell_type, gene) interaction table (un-thresholded);
        needs ``cell_type, gene, effect_sign, beta_interaction, se_interaction,
        beta_interaction_ci_lo_95, beta_interaction_ci_hi_95``. Control pairs draw
        their ``effect_sign``/betas/CIs and their recomputed ``sign_interpretable``
        from HERE (never from the frozen consensus).
    frozen_df
        The frozen ROSMAP moderation substrate; only its ``cell_type`` set (to
        define control cell types) and its ROW COUNT (the default sampling target,
        so the control denominator matches the real substrate) are used.
    housekeeping_genes
        Canonical housekeeping panel (e.g. :data:`HOUSEKEEPING_GENES`); intersected
        with the interaction panel by :func:`partition_housekeeping`.
    n_control_ct_target
        Target ``control_ct`` sample size. ``None`` (default) -> ``len(frozen_df)``,
        so the control substrate is the same size as the real substrate. The actual
        sample is ``min(target, available_interpretable_control_ct_rows)``.
    seed
        Seed for the ``control_ct`` down-sample (``np.random.default_rng(seed)``).
    cell_type_order
        Universe of cell types for the control-CT definition. Defaults to the
        canonical 31-supercluster :data:`CELL_TYPE_ORDER`; injectable for tests.

    Returns
    -------
    dict[str, pd.DataFrame | int]
        ``{"control_ct": ..., "housekeeping": ...}``, each a DataFrame with
        columns :data:`_OUTPUT_COLUMNS`, sorted by ``(cell_type, gene)``, plus
        ``"n_housekeeping_excluded_as_substrate"`` (int): the count of
        housekeeping-eligible pairs dropped because they coincided with a frozen
        substrate pair (0 on current data).
    """
    base = interaction_df.copy()
    base["sign_interpretable"] = _sign_interpretable(base)
    base["cell_type"] = base["cell_type"].astype(str)
    base["gene"] = base["gene"].astype(str)

    # ---- control_ct: sign-interpretable pairs from non-substrate cell types ----
    control_cts = set(control_cell_types(frozen_df, cell_type_order=cell_type_order))
    ct_eligible = base[
        base["cell_type"].isin(control_cts) & base["sign_interpretable"]
    ]
    # Sort BEFORE sampling so the eligible frame (and thus which rows a given seed
    # selects) is invariant to the interaction table's incoming row order.
    ct_eligible = ct_eligible.sort_values(
        ["cell_type", "gene"], kind="mergesort"
    ).reset_index(drop=True)

    target = len(frozen_df) if n_control_ct_target is None else int(n_control_ct_target)
    n_keep = min(target, len(ct_eligible))
    if n_keep < len(ct_eligible):
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(len(ct_eligible), size=n_keep, replace=False))
        ct_sample = ct_eligible.iloc[sel]
    else:
        # Fewer eligible rows than the target: keep them all (no down-sample).
        ct_sample = ct_eligible
    control_ct_df = _project(ct_sample)

    # ---- housekeeping: sign-interpretable pairs on housekeeping genes, all CTs ----
    hk_present, _hk_missing = partition_housekeeping(base, housekeeping_genes)
    hk_eligible = base[
        base["gene"].isin(set(hk_present)) & base["sign_interpretable"]
    ]
    # Guard: the housekeeping control spans ALL cell types, so a (CT, HK_gene)
    # pair could coincide with a frozen substrate pair and leak true-substrate
    # signal into the "negative" control. Drop any such overlap so the control is
    # provably disjoint from the frozen substrate (empty on current data, since
    # housekeeping genes are not substrate genes; the guard is defensive).
    frozen_set = set(
        zip(
            frozen_df["cell_type"].astype(str),
            frozen_df["gene"].astype(str),
        )
    )
    hk_overlap = np.array(
        [pair in frozen_set for pair in zip(hk_eligible["cell_type"], hk_eligible["gene"])],
        dtype=bool,
    )
    n_housekeeping_excluded_as_substrate = int(hk_overlap.sum())
    hk_eligible = hk_eligible[~hk_overlap]
    housekeeping_df = _project(hk_eligible)

    return {
        "control_ct": control_ct_df,
        "housekeeping": housekeeping_df,
        "n_housekeeping_excluded_as_substrate": n_housekeeping_excluded_as_substrate,
    }


def sha256_file(path: Path) -> str:
    """sha256 of a file's bytes (streamed)."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interaction", type=Path, default=DEFAULT_INTERACTION)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    interaction_df = pd.read_csv(args.interaction)
    frozen_df = pd.read_csv(args.frozen)
    logger.info(
        "Loaded interaction (%d rows) + frozen substrate (%d pairs)",
        len(interaction_df),
        len(frozen_df),
    )

    controls = build_control_substrates(
        interaction_df,
        frozen_df,
        housekeeping_genes=HOUSEKEEPING_GENES,
        seed=args.seed,
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ct_path = out_dir / "control_substrate_control_ct.csv"
    hk_path = out_dir / "control_substrate_housekeeping.csv"
    controls["control_ct"].to_csv(ct_path, index=False)
    controls["housekeeping"].to_csv(hk_path, index=False)

    control_cts = control_cell_types(frozen_df)
    hk_present, hk_missing = partition_housekeeping(interaction_df, HOUSEKEEPING_GENES)

    manifest = {
        "created": datetime.date.today().isoformat(),
        "seed": int(args.seed),
        "n_control_ct": len(control_cts),
        "control_cell_types": control_cts,
        "n_control_ct_target": int(len(frozen_df)),
        "n_control_ct_pairs": int(len(controls["control_ct"])),
        "n_housekeeping_pairs": int(len(controls["housekeeping"])),
        "n_housekeeping_excluded_as_substrate": int(
            controls["n_housekeeping_excluded_as_substrate"]
        ),
        "housekeeping_genes_found": hk_present,
        "housekeeping_genes_missing": hk_missing,
        "interaction_path": str(args.interaction),
        "interaction_sha256": sha256_file(args.interaction),
        "frozen_path": str(args.frozen),
        "frozen_sha256": sha256_file(args.frozen),
        "control_ct_csv": str(ct_path),
        "control_ct_sha256": sha256_file(ct_path),
        "housekeeping_csv": str(hk_path),
        "housekeeping_sha256": sha256_file(hk_path),
    }
    manifest_path = out_dir / "control_substrate_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "control_ct: %d pairs (%d control CTs) -> %s",
        manifest["n_control_ct_pairs"],
        manifest["n_control_ct"],
        ct_path,
    )
    logger.info(
        "housekeeping: %d pairs (found %s; missing %s) -> %s",
        manifest["n_housekeeping_pairs"],
        hk_present,
        hk_missing,
        hk_path,
    )
    logger.info("wrote manifest -> %s", manifest_path)
    return manifest


if __name__ == "__main__":
    main()
