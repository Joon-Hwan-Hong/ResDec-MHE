"""Write the ante-mortem panels in the feature schema the cross-attention encoder reads.

WHY THIS EXISTS. Every blood arm in this project is a ridge. That is a property of what was built and
not of the problem: the encoder's input contract is a set of entities each described by a feature
vector, `pseudobulk [n_cell_types, n_genes]` with a mask over entities, and five assay platforms are
such a set. Writing the panels into that schema lets the same architecture read blood.

THE MAPPING. One platform is one entity, in place of one cell type. A platform's full-rank rotation
occupies the first k_p columns of its row and the rest are zero, since the rows must be rectangular
and the widths differ: metabolon 191, baker 157, leiden 137, somascan 132, monocyte 106. The mask
carries coverage, so a donor missing SomaScan is masked at that entity exactly as a donor missing a
cell type is.

WHY ONE DIRECTORY PER FOLD. The rotation and the standardisation behind each component are fitted on
that fold's training donors alone, so fold f's block is the only one a fold-f model may read. Five
directories keep that property structural instead of a flag someone can forget.

THE CELL BRANCH GETS ONE ROW PER PLATFORM. The encoder runs two branches and fuses them by
cross-attention, so dropping the cell branch would leave no cross-attention to speak of and would
stop this being the same architecture. Each platform therefore contributes a single row to
`cell_data`, which is the degenerate end of a range the tissue model already spans, since its sparse
population carries two nuclei per donor.

EDGES ARE COMPLETE. Cell-cell communication has no analogue between assay platforms, and asserting a
particular graph would be inventing structure, so every platform is connected to every other and the
attention decides what to use.

RUN: .venv/bin/python scripts/connection/modalities/build_blood_precomputed.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
NPZ = ROOT / "outputs/canonical/antemortem_panels_per_fold.npz"
OUT = ROOT / "data/blood_precomputed"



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

def build(npz_path: Path, out_root: Path) -> None:
    z = np.load(npz_path, allow_pickle=True)
    sig = z["signature"]                      # [folds, donors, width]
    has_platform = z["has_platform"]          # [folds, donors, platforms]
    platforms = [str(p) for p in z["platforms"]]
    slices = z["component_slices"]            # [platforms, 2]
    subject_ids = [str(s) for s in z["subject_ids"]]
    n_folds, n_donors, _ = sig.shape
    n_plat = len(platforms)
    k = [int(b - a) for a, b in slices]
    k_max = max(k)

    # Complete directed graph over the platforms, self-loops excluded.
    pairs = [(i, j) for i in range(n_plat) for j in range(n_plat) if i != j]
    edge_index = torch.tensor(list(zip(*pairs)), dtype=torch.long)
    edge_type = torch.zeros(edge_index.shape[1], dtype=torch.long)
    edge_attr = torch.ones(edge_index.shape[1], 1, dtype=torch.float32)

    for f in range(n_folds):
        d = out_root / f"fold{f}"
        d.mkdir(parents=True, exist_ok=True)
        for i, sid in enumerate(subject_ids):
            block = np.zeros((n_plat, k_max), dtype=np.float32)
            for p, (a, b) in enumerate(slices):
                row = sig[f, i, int(a):int(b)]
                block[p, : k[p]] = np.nan_to_num(row, nan=0.0)
            mask = torch.as_tensor(has_platform[f, i], dtype=torch.bool)
            pb = torch.from_numpy(block)
            torch.save(
                {
                    "pseudobulk": pb,
                    "cell_type_mask": mask,
                    "cell_counts": mask.to(torch.float32),
                    "region_mask": torch.ones(1, dtype=torch.bool),
                    "ccc_edge_index": edge_index,
                    "ccc_edge_type": edge_type,
                    "ccc_edge_attr": edge_attr,
                    "cell_data": pb.clone(),
                    "cell_offsets": torch.arange(n_plat + 1, dtype=torch.long),
                    "cell_type_order": platforms,
                    "region_0_pseudobulk": pb.clone(),
                    "available_regions": [0],
                },
                d / f"{sid}.pt",
            )
        print(f"  fold {f}: wrote {n_donors} subjects to {_shown(d)}")

    np.save(out_root / "gene_names.npy",
            np.array([f"component_{j}" for j in range(k_max)], dtype=object),
            allow_pickle=True)
    print(f"[DONE] {n_plat} platforms x {k_max} components, widths {dict(zip(platforms, k))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--npz", type=Path, default=NPZ)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    build(a.npz, a.out)


if __name__ == "__main__":
    main()
