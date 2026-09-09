"""Build a small gene-slice of the real pseudobulk so a moderation method runs in
a couple of minutes instead of the ledger's tens of minutes.

This is a VERIFICATION fixture, not an analysis input. It keeps every donor and
every cell type and every value bit-for-bit as they sit in `data/precomputed`, and
only narrows the gene axis, so a run against it is the real pipeline on real data
at 1/32 of the gene count. Nothing here reweights, rescales or imputes.

RUN: .venv/bin/python scripts/audit/moderation_gene_slice_fixture.py --n-genes 150
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# The slice is DATA, so it lives under cache/ next to the cohort parquets; this
# script is an instrument, so it lives in the tracked tree.
_HERE = _ROOT / "cache/decline_seam_check"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n-genes", type=int, default=150)
    p.add_argument(
        "--source-precomputed", type=Path, default=_ROOT / "data/precomputed"
    )
    p.add_argument(
        "--gene-names", type=Path, default=_ROOT / "data/precomputed/gene_names.npy"
    )
    p.add_argument("--out-dir", type=Path, default=_HERE / "precomputed_slice")
    args = p.parse_args()

    gene_names = np.load(args.gene_names, allow_pickle=True)
    keep = np.arange(min(args.n_genes, len(gene_names)))
    sliced_names = np.array(gene_names, dtype=object)[keep]

    # Union of every donor either cohort parquet addresses, so one slice serves the
    # 516-donor level run and the 468-donor decline run.
    ids: set[str] = set()
    for pq in (
        _ROOT / "cache/metadata_cohort_filtered.parquet",
        _ROOT / "cache/metadata_cohort_decline_slope.parquet",
    ):
        if pq.is_file():
            ids.update(
                pd.read_parquet(pq, columns=["ROSMAP_IndividualID"])[
                    "ROSMAP_IndividualID"
                ].astype(str)
            )
    subject_ids = sorted(ids)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.save(_HERE / "gene_names_slice.npy", sliced_names)

    n_written = 0
    for sid in subject_ids:
        src = args.source_precomputed / f"{sid}.pt"
        if not src.is_file():
            print(f"WARN: {src} missing; skipping")
            continue
        blob = torch.load(src, map_location="cpu", weights_only=False)
        torch.save(
            {"pseudobulk": blob["pseudobulk"][:, keep].contiguous()},
            args.out_dir / f"{sid}.pt",
        )
        n_written += 1

    print(
        f"wrote {n_written} donors x {len(sliced_names)} genes -> {args.out_dir}\n"
        f"gene names -> {_HERE / 'gene_names_slice.npy'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
