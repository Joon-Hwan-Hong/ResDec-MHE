"""Task 4.1: FREEZE the ROSMAP pathology x expression moderation substrate WITH SIGNS.

Phase 4 (idea-12 step 0) of the SEA-AD moderation replication. This is the
PRE-REGISTRATION step: before any SEA-AD interaction is fit, we freeze the exact
set of (cell_type, gene) moderation pairs discovered in ROSMAP AND the SIGN of
each ROSMAP interaction. Downstream (Phase 5+), the SEA-AD interaction is fit for
EXACTLY these frozen pairs and its sign is compared against the frozen ROSMAP
sign, so sign concordance is the primary replication metric. The freeze is
serialized deterministically and hashed (``frozen_sha256``) so the substrate and
its signs cannot be silently changed after the fact.

Primary substrate = consensus rows with ``rra_q_storey < 0.10`` (the RRA/Storey
across-method consensus q). ``cct_q_storey`` (the CCT/Storey complementary
consensus q) is recorded alongside every pair but is NOT used for filtering.

Direction convention (documented for provenance). The ROSMAP interaction model is
``cogn_global ~ ... + b3 * (gpath * expression)``. Cognition is higher = better
and gpath (global AD pathology burden) is higher = worse, so the main pathology
slope on cognition is NEGATIVE. A POSITIVE interaction (``effect_sign = +1``)
therefore FLATTENS the harmful pathology->cognition slope as expression rises,
which is PROTECTIVE moderation; a NEGATIVE interaction (``effect_sign = -1``)
STEEPENS that slope, which is SENSITIZING. An ``effect_sign`` of 0 or NaN (the
estimand is undefined for that pair) is UNDETERMINED. This mapping assumes the
standard negative gpath-cognition main slope.

``sign_interpretable`` is a stricter, sign-agnostic flag: the interaction 95%
confidence interval excludes 0 (``ci_lo_95 > 0`` or ``ci_hi_95 < 0``); a NaN CI is
False. It marks pairs whose ROSMAP sign is itself statistically resolved.

BUILD-ONLY: run on the real substrate separately (defaults point at the real
paths). The pure ``freeze_substrate`` core does no I/O.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("freeze_moderation_substrate")

_ROOT = Path(__file__).resolve().parents[3]

# Default primary-substrate filter: consensus RRA/Storey q strictly below 0.10.
RRA_Q_THRESHOLD: float = 0.10

# Real inputs (the CLI defaults; the pure core is fed already-loaded DataFrames).
DEFAULT_CONSENSUS = (
    _ROOT
    / "outputs"
    / "canonical"
    / "cogn_residual"
    / "resilience_operationalization"
    / "moderation_only_consensus"
    / "per_gene_consensus.csv"
)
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
DEFAULT_OUT_DIR = _ROOT / "outputs" / "replication"

# Consensus columns retained from the primary substrate.
_CONSENSUS_KEEP = ["cell_type", "gene", "rra_q_storey", "cct_q_storey"]

# Interaction estimand columns left-joined onto the substrate (in this order).
_INTERACTION_FIELDS = [
    "effect_sign",
    "beta_interaction",
    "se_interaction",
    "beta_interaction_ci_lo_95",
    "beta_interaction_ci_hi_95",
]

# Deterministic frozen-table column order (the on-disk + hashed schema).
_OUTPUT_COLUMNS = [
    "cell_type",
    "gene",
    "rra_q_storey",
    "cct_q_storey",
    "beta_interaction",
    "se_interaction",
    "effect_sign",
    "beta_interaction_ci_lo_95",
    "beta_interaction_ci_hi_95",
    "sign_interpretable",
    "direction",
]


def freeze_substrate(
    consensus_df: pd.DataFrame,
    interaction_df: pd.DataFrame,
    *,
    rra_q_threshold: float = RRA_Q_THRESHOLD,
) -> tuple[pd.DataFrame, dict]:
    """Freeze the moderation substrate with signs (pure, no I/O).

    Steps (matching the freeze spec exactly):

    1. Filter the consensus to the primary substrate ``rra_q_storey <
       rra_q_threshold`` and keep ``cell_type, gene, rra_q_storey, cct_q_storey``.
    2. LEFT-JOIN the interaction estimand fields on ``(cell_type, gene)``. A
       substrate pair absent from the interaction table is kept with NaN
       interaction fields and counted in ``n_missing_from_interaction``.
    3. ``sign_interpretable`` = the interaction 95% CI excludes 0
       (``ci_lo_95 > 0`` or ``ci_hi_95 < 0``); NaN CI -> False.
    4. ``direction`` = "protective" if ``effect_sign > 0`` else "sensitizing" if
       ``effect_sign < 0`` else "undetermined" (0 or NaN). See the module
       docstring for the sign convention.
    5. Emit ``_OUTPUT_COLUMNS`` sorted by ``(cell_type, gene)`` so the table and
       its hash are reproducible.

    Returns ``(frozen_df, manifest_stats)`` where ``manifest_stats`` holds the
    partition counts (the hashes and paths are added by ``main``).
    """
    # Step 1: primary-substrate filter (strict <) and column projection.
    substrate = consensus_df.loc[
        consensus_df["rra_q_storey"] < rra_q_threshold, _CONSENSUS_KEEP
    ].copy()

    # Step 2: left-join the interaction estimand; indicator flags missing pairs.
    interaction_sub = interaction_df[["cell_type", "gene"] + _INTERACTION_FIELDS].copy()
    merged = substrate.merge(
        interaction_sub,
        on=["cell_type", "gene"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    n_missing = int((merged["_merge"] == "left_only").sum())
    merged = merged.drop(columns="_merge")

    # Step 3: sign_interpretable = CI excludes 0 (NaN comparisons yield False).
    ci_lo = merged["beta_interaction_ci_lo_95"]
    ci_hi = merged["beta_interaction_ci_hi_95"]
    merged["sign_interpretable"] = ((ci_lo > 0) | (ci_hi < 0)).to_numpy(dtype=bool)

    # Step 4: direction partition from effect_sign (0 or NaN -> undetermined).
    sign = merged["effect_sign"]
    merged["direction"] = np.where(
        sign > 0,
        "protective",
        np.where(sign < 0, "sensitizing", "undetermined"),
    )

    # Step 5: deterministic schema + sort so the table and hash are reproducible.
    frozen = merged[_OUTPUT_COLUMNS].sort_values(
        ["cell_type", "gene"], kind="mergesort"
    ).reset_index(drop=True)

    manifest_stats = {
        "n_frozen": int(len(frozen)),
        "n_sign_interpretable": int(frozen["sign_interpretable"].sum()),
        "n_protective": int((frozen["direction"] == "protective").sum()),
        "n_sensitizing": int((frozen["direction"] == "sensitizing").sum()),
        "n_undetermined": int((frozen["direction"] == "undetermined").sum()),
        "n_missing_from_interaction": n_missing,
        "rra_q_threshold": float(rra_q_threshold),
    }
    return frozen, manifest_stats


def _serialize_frozen(frozen_df: pd.DataFrame) -> bytes:
    """Deterministic UTF-8 CSV serialization of the sorted frozen table.

    ``DataFrame.to_csv`` to a string uses ``\\n`` line endings on every platform,
    so the same table hashes identically anywhere. The on-disk CSV is written from
    exactly these bytes, so ``sha256sum frozen_substrate.csv`` == ``frozen_sha256``.
    """
    return frozen_df.to_csv(index=False).encode("utf-8")


def hash_frozen_table(frozen_df: pd.DataFrame) -> str:
    """sha256 of the deterministically serialized sorted frozen table."""
    return hashlib.sha256(_serialize_frozen(frozen_df)).hexdigest()


def sha256_file(path: Path) -> str:
    """sha256 of a file's bytes (streamed)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, default=DEFAULT_CONSENSUS)
    parser.add_argument("--interaction", type=Path, default=DEFAULT_INTERACTION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    consensus_df = pd.read_csv(args.consensus)
    interaction_df = pd.read_csv(args.interaction)

    frozen, stats = freeze_substrate(
        consensus_df, interaction_df, rra_q_threshold=RRA_Q_THRESHOLD
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "frozen_substrate.csv"
    manifest_path = out_dir / "frozen_substrate_manifest.json"

    frozen_bytes = _serialize_frozen(frozen)
    csv_path.write_bytes(frozen_bytes)
    frozen_sha256 = hashlib.sha256(frozen_bytes).hexdigest()

    manifest = {
        "created": datetime.date.today().isoformat(),
        "n_frozen": stats["n_frozen"],
        "n_sign_interpretable": stats["n_sign_interpretable"],
        "n_protective": stats["n_protective"],
        "n_sensitizing": stats["n_sensitizing"],
        "n_undetermined": stats["n_undetermined"],
        "n_missing_from_interaction": stats["n_missing_from_interaction"],
        "rra_q_threshold": stats["rra_q_threshold"],
        "consensus_path": str(args.consensus),
        "consensus_sha256": sha256_file(args.consensus),
        "interaction_path": str(args.interaction),
        "interaction_sha256": sha256_file(args.interaction),
        "frozen_sha256": frozen_sha256,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    logger.info("Froze %d pairs -> %s", stats["n_frozen"], csv_path)
    logger.info("frozen_sha256 = %s", frozen_sha256)
    logger.info("wrote manifest -> %s", manifest_path)
    return manifest


if __name__ == "__main__":
    main()
