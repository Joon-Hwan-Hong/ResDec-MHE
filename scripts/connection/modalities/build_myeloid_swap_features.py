"""Substitute a donor's ante-mortem blood myeloid transcriptome for their brain myeloid one.

THE QUESTION, which is the operator's and which no arm in this project has asked. Every ante-mortem
analysis here fits a NEW estimator on blood. None takes the model that was trained on post-mortem
brain and asks whether it reads a living measurement. The monocyte transcriptome is the only
ante-mortem assay in the model's own feature space, because it is genes, and microglia are the
brain's resident myeloid cells. So the deployed model can be asked, in its own terms, whether
peripheral myeloid expression stands in for brain myeloid expression.

THREE DIRECTORIES, AND THE CONTRAST IS THE POINT.
  ref   the donor's real pseudobulk, with the microglia row restricted to the genes the monocyte
        panel also carries. This is the reference, NOT the deployed model's own input, because a
        swap has to be read against a matched restriction rather than against the full row.
  swap  the same, with the microglia row replaced by that donor's own monocyte expression.
  ctrl  the same, with the microglia row replaced by a DIFFERENT donor's monocyte expression,
        rotated within the cohort so no donor keeps their own. If swap beats ctrl, the model is
        reading donor-specific peripheral myeloid signal and not the fact that the row changed.

WHY THE GENE RESTRICTION IS 1,722 AND NOT 4,785. The monocyte quantification is Ensembl v44 gene
IDs and the model's axis is HGNC symbols; mapping through the GENCODE annotation puts 1,722 of the
model's 4,785 genes in the monocyte panel. Zeroing the remaining 3,063 in BOTH arms keeps the
contrast clean: the same genes carry the row in every arm and only their source changes.

WHY THE VALUES ARE RESCALED PER GENE. Monocyte expression is log2(TPM+1) and the model's pseudobulk
is on its own scale, so a raw substitution would hand the encoder values it never saw in training and
measure a magnitude shock. Each gene's monocyte values are standardised across these donors and
mapped onto that gene's real microglia mean and spread, so the arms differ in the DONOR-TO-DONOR
PATTERN alone.

RUN: .venv/bin/python scripts/connection/modalities/build_myeloid_swap_features.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

SRC = ROOT / "data/precomputed"
MAP = ROOT / "outputs/canonical/gencode44_id_to_symbol.npy"
MICROGLIA = "Microglia"



def _shown(p: Path) -> str:
    """Repo-relative when the path is inside the tree, absolute otherwise.

    `relative_to` RAISES on a path that was given relative or that sits outside ROOT, so an
    unguarded call in a progress line throws away completed work at the moment it reports it. This
    is the same guard `serum_vs_model_representation._record_path` carries, for the same reason.
    """
    rp = Path(p).resolve()
    try:
        return str(rp.relative_to(ROOT))
    except ValueError:
        return str(rp)

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-root", type=Path, default=ROOT / "data")
    ap.add_argument("--seed", type=int, default=20260912)
    a = ap.parse_args()

    from scripts.connection.modalities.blood_assay_fusion import load_monocyte
    mono, feats, _ = load_monocyte()
    id2sym = np.load(MAP, allow_pickle=True).item()

    genes = [str(g) for g in np.load(SRC / "gene_names.npy", allow_pickle=True)]
    gidx = {g: i for i, g in enumerate(genes)}

    # One monocyte column per model gene. A symbol carried by several Ensembl IDs takes the column
    # with the highest mean, which is the expressed one; ties are impossible at float resolution.
    by_symbol: dict[str, str] = {}
    means = mono.mean(axis=0)
    for f in feats:
        s = id2sym.get(f)
        if s in gidx and (s not in by_symbol or means[f] > means[by_symbol[s]]):
            by_symbol[s] = f
    shared = sorted(by_symbol)
    cols = [gidx[s] for s in shared]
    print(f"model genes carried by the monocyte panel: {len(shared)} of {len(genes)}")

    model_ids = {os.path.basename(p)[:-3] for p in glob.glob(str(SRC / "*.pt"))}
    donors = sorted(model_ids & set(map(str, mono.index)))
    print(f"donors with both a pseudobulk and a monocyte transcriptome: {len(donors)}")

    real = np.zeros((len(donors), len(shared)), dtype=np.float64)
    for i, d in enumerate(donors):
        pb = torch.load(SRC / f"{d}.pt", map_location="cpu", weights_only=False)
        row = pb["pseudobulk"][pb["cell_type_order"].index(MICROGLIA)].numpy()
        real[i] = row[cols]
    blood = mono.loc[donors, [by_symbol[s] for s in shared]].to_numpy(dtype=np.float64)

    # Per gene, put the blood values on the real row's mean and spread.
    bm, bs = blood.mean(0), blood.std(0)
    rm, rs = real.mean(0), real.std(0)
    bs[bs == 0] = 1.0
    matched = (blood - bm) / bs * rs + rm

    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(donors))
    # A rotation of a shuffled order is a derangement at any size >= 2, so no donor keeps their own.
    order = np.roll(order, 1)

    trees = {"ref": None, "swap": matched, "ctrl": matched[order]}
    for name, payload in trees.items():
        out = a.out_root / f"precomputed_myeloid_{name}"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        shutil.copy(SRC / "gene_names.npy", out / "gene_names.npy")
        for p in glob.glob(str(SRC / "*.pt")):
            d = os.path.basename(p)[:-3]
            rec = torch.load(p, map_location="cpu", weights_only=False)
            if d in donors:
                k = rec["cell_type_order"].index(MICROGLIA)
                # Not every donor file carries a per-region copy; touch only the keys present.
                for key in [k for k in ("pseudobulk", "region_0_pseudobulk") if k in rec]:
                    row = torch.zeros_like(rec[key][k])
                    src = real[donors.index(d)] if payload is None else payload[donors.index(d)]
                    row[cols] = torch.as_tensor(src, dtype=row.dtype)
                    rec[key] = rec[key].clone()
                    rec[key][k] = row
            torch.save(rec, out / f"{d}.pt")
        print(f"  wrote {_shown(out)}")

    (a.out_root / "precomputed_myeloid_ref" / "swap_donors.json").write_text(
        json.dumps({"donors": donors, "n_shared_genes": len(shared),
                    "microglia_slot": MICROGLIA}, indent=2) + "\n")
    print(f"[DONE] {len(donors)} donors swapped over {len(shared)} genes in the {MICROGLIA} slot")


if __name__ == "__main__":
    main()
