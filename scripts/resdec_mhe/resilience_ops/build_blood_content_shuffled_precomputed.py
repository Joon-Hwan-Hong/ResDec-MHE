"""Write the blood-content-shuffled input trees for the five-assay blood encoder's content control.

WHAT THE CONTROL HOLDS FIXED AND WHAT IT MOVES. The Fig. 4B blood encoder (`blood_encoder.yaml`,
272 donors, raw cognition) reads three kinds of input: the five assay platforms as its entities,
autopsy pathology in the attention conditioning, and donor covariates in the prediction head. Its
outcome-shuffled control shuffles the TARGET, so the excess over it measures all three inputs
together. This control moves only the BLOOD: each donor receives another donor's complete assay
block, drawn from a donor with the identical platform-coverage pattern on the same side of the
fold split, while pathology, covariates and the outcome stay with their own donor (they are read
from `metadata.csv` by subject id, which this tree does not touch). Observed minus this arm is the
part of the observed accuracy that needs the donor's own blood.

THE PERMUTATION IS THE EXISTING NEURAL TOKEN CONTROL'S, imported rather than rewritten:
`src.data.serum_film.content_shuffle_block` groups donors by their exact missingness pattern, and
within every group of at least two applies a shuffled-order rotation (a derangement), so no
covered donor keeps their own blood; a donor whose pattern is unique keeps their own row. It is
seeded `run seed x 1000 + fold` and applied separately to the training and validation donors,
exactly as the datamodule applies it for the platform-token arm (Methods, neural token controls).
Here the "component columns" it permutes are a donor index, which then selects whose assay block
the recipient receives; all of a platform block's columns therefore move together, and the
coverage mask, cell counts and the complete platform graph are the recipient's own (they are
identical within a pattern by construction, and that identity is asserted per donor).

ONE TREE PER (SEED, FOLD), because the permutation is drawn from the training run's seed and the
fold's own rotation was fitted on that fold's training donors. Only the 272 split donors are
written; donors outside the blood splits are never read by these runs.

RUN: .venv/bin/python scripts/resdec_mhe/resilience_ops/build_blood_content_shuffled_precomputed.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.data.serum_film import BloodTokenLayout, content_shuffle_block  # noqa: E402

SRC = ROOT / "data/blood_precomputed"
OUT = ROOT / "data/blood_precomputed_contentshuffle"
SPLITS = ROOT / "outputs/splits_blood.json"
SEEDS = (42, 21, 67, 2000)
# The blocks that carry assay content. The tree's builder writes the same [5, 191] block to all
# three (`build_blood_precomputed.py`), so all three move together.
CONTENT_KEYS = ("pseudobulk", "cell_data", "region_0_pseudobulk")
# Keys that must be identical between a recipient and its source, or the two are not in one
# coverage pattern and the control would differ from the arm in more than the pairing.
FIXED_KEYS = ("cell_type_mask", "cell_counts", "region_mask", "ccc_edge_index", "ccc_edge_type",
              "ccc_edge_attr", "cell_offsets")


def permutation_seed(run_seed: int, fold: int) -> int:
    """The datamodule's content-shuffle seed for a run (`_serum_film_block`)."""
    return int(run_seed) * 1000 + int(fold)


def draw_sources(ids: list[str], masks: dict[str, np.ndarray], seed: int) -> tuple[dict[str, str], str, dict]:
    """`{recipient: source}` for one split side, via `content_shuffle_block`.

    Each donor's vector is `[own index, missingness bits...]`; the layout names column 0 as the
    only component column and the bits as the pattern key, so the function's output column 0 is
    the index of the donor whose content the recipient receives.
    """
    n_plat = len(next(iter(masks.values())))
    layout = BloodTokenLayout(platforms=("donor_index",), slices=((0, 1),),
                              bit_index=tuple(range(1, n_plat + 1)), width=n_plat + 1)
    block = {}
    for i, sid in enumerate(ids):
        miss = (~masks[sid].astype(bool)).astype(np.float64)
        block[sid] = torch.tensor(np.concatenate([[float(i)], miss]), dtype=torch.float64)
    out, digest = content_shuffle_block(block, layout, seed=seed)
    src = {sid: ids[int(out[sid][0].item())] for sid in ids}
    groups: dict[tuple, list[str]] = {}
    for sid in ids:
        groups.setdefault(tuple(int(b) for b in masks[sid].astype(bool)), []).append(sid)
    sizes = sorted((len(g) for g in groups.values()), reverse=True)
    info = {"n_donors": len(ids), "n_pattern_groups": len(groups), "pattern_group_sizes": sizes,
            "n_fixed_points": sum(1 for s in ids if src[s] == s),
            "n_unique_pattern_donors": sum(1 for g in groups.values() if len(g) == 1),
            "permutation_sha256": digest}
    return src, digest, info


def check_sources(src: dict[str, str], masks: dict[str, np.ndarray]) -> None:
    """A bijection on the side, pattern-preserving, and a derangement wherever it can be."""
    ids = list(src)
    if sorted(src.values()) != sorted(ids):
        raise AssertionError("the content map is not a bijection on this split side")
    groups: dict[tuple, int] = {}
    for sid in ids:
        key = tuple(int(b) for b in masks[sid].astype(bool))
        groups[key] = groups.get(key, 0) + 1
    for r, s in src.items():
        if not np.array_equal(masks[r].astype(bool), masks[s].astype(bool)):
            raise AssertionError(f"{r} receives {s} across coverage patterns")
        key = tuple(int(b) for b in masks[r].astype(bool))
        if r == s and groups[key] > 1:
            raise AssertionError(f"{r} keeps its own blood inside a group of {groups[key]}")


def shuffled_record(recipient: dict, source: dict) -> dict:
    """The recipient's record with the source's assay content."""
    for k in FIXED_KEYS:
        a, b = recipient[k], source[k]
        if not (torch.equal(a, b) if torch.is_tensor(a) else a == b):
            raise AssertionError(f"{k} differs between recipient and source")
    rec = dict(recipient)
    for k in CONTENT_KEYS:
        rec[k] = source[k].clone()
    return rec


def build(src_root: Path, out_root: Path, splits_path: Path, seeds: tuple[int, ...]) -> dict:
    splits = json.loads(Path(splits_path).read_text())["folds"]
    manifest = {"source_tree": str(src_root), "splits": str(splits_path),
                "rule": "content_shuffle_block within exact coverage pattern, per split side, "
                        "seed = run seed x 1000 + fold", "runs": {}}
    for seed in seeds:
        for fold, fs in enumerate(splits):
            src_dir = src_root / f"fold{fold}"
            dst_dir = out_root / f"seed{seed}" / f"fold{fold}"
            dst_dir.mkdir(parents=True, exist_ok=True)
            pseed = permutation_seed(seed, fold)
            rec = {"permutation_seed": pseed}
            for side in ("train", "val"):
                ids = [str(s) for s in fs[side]]
                data = {sid: torch.load(src_dir / f"{sid}.pt", weights_only=False) for sid in ids}
                masks = {sid: data[sid]["cell_type_mask"].numpy() for sid in ids}
                src, _, info = draw_sources(ids, masks, pseed)
                check_sources(src, masks)
                for r, s in src.items():
                    torch.save(shuffled_record(data[r], data[s]), dst_dir / f"{r}.pt")
                info["source_of"] = src
                rec[side] = info
            manifest["runs"][f"seed{seed}_fold{fold}"] = rec
            print(f"  seed {seed} fold {fold}: train {rec['train']['n_donors']} "
                  f"(groups {rec['train']['pattern_group_sizes']}, fixed "
                  f"{rec['train']['n_fixed_points']}), val {rec['val']['n_donors']} (groups "
                  f"{rec['val']['pattern_group_sizes']}, fixed {rec['val']['n_fixed_points']})",
                  flush=True)
        if (src_root / "gene_names.npy").exists():
            shutil.copy2(src_root / "gene_names.npy", out_root / f"seed{seed}" / "gene_names.npy")
    body = json.dumps(manifest, indent=1, sort_keys=True)
    manifest["manifest_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    (out_root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--splits", type=Path, default=SPLITS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    a = ap.parse_args()
    if (a.out / "MANIFEST.json").exists():
        raise SystemExit(f"{a.out}/MANIFEST.json exists; remove the tree to rebuild it")
    build(a.src, a.out, a.splits, tuple(a.seeds))
    print(f"[DONE] {a.out}")


if __name__ == "__main__":
    main()
