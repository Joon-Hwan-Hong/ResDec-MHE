"""Did the model actually use the blood tokens, per cell type and per fold?

WHY NO ACCURACY NUMBER FROM THE TOKEN ARM IS READABLE WITHOUT THIS. The seam adds five keys to a
softmax over thirty-six. The optimiser is free to route around them: if the learned platform
embeddings and projections settle where the queries score them far below the branch tokens, the arm
computes the deployed model with 960 spare parameters and a null says something about the optimiser
and nothing about blood. So the attention mass on the blood positions is read off the trained
checkpoints and reported beside the accuracy, whatever it shows.

WHAT IS MEASURED. Both pairwise operations return, under ``return_attention=True``, a
``[B, n_heads, 31, 31 + P]`` softmax. The blood mass for a donor and a cell type is the sum of that
row's trailing P entries, averaged over heads. Because each row is a softmax it sums to one, so the
mass is directly the FRACTION of that cell type's attention spent on blood and needs no
normalisation to be comparable across cell types, folds and arms.

THE MASK CHECK RIDES ALONG AND IS NOT OPTIONAL. A donor carrying no platform has every blood
position masked, so their mass must be exactly zero. Covered and uncovered donors differing in that
mass is what says the missingness bit became a mask rather than a value; it is asserted here rather
than eyeballed, and the run fails if it does not hold.

RUN: ./py scripts/resdec_mhe/resilience_ops/blood_token_attention_mass.py \
       --arm-root outputs/canonical/am_tokens/p5_seed42 \
       --config configs/resdec_mhe/stacked_key_tokens.yaml --seed 42 \
       --out outputs/canonical/am_tokens_attention_mass_seed42.json
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.interpretability._fold_loader import (  # noqa: E402
    load_fold_model_and_val_batches,
    move_batch_to_device,
)
from scripts.resdec_mhe.interpretability.granular_cross_attention_extract import (  # noqa: E402
    _compute_branch_embeddings,
)
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402

logger = logging.getLogger(__name__)
_BEST_CKPT_RE = re.compile(r"^best-(\d+)-(-?\d+\.\d+)\.ckpt$")


def _pick_best_ckpt(ckpt_dir: Path) -> Path:
    """The checkpoint the fold's own validation score selected, by the name it wrote."""
    best: tuple[Path, float] | None = None
    for p in ckpt_dir.glob("best-*.ckpt"):
        m = _BEST_CKPT_RE.match(p.name)
        if m and (best is None or float(m.group(2)) > best[1]):
            best = (p, float(m.group(2)))
    if best is None:
        raise FileNotFoundError(f"no best-*.ckpt in {ckpt_dir}")
    return best[0]


def fold_mass(cfg, arm_root: Path, fold: int, splits_path: Path, device: torch.device) -> dict:
    """Per-cell-type blood attention mass for one fold, split by whether the donor is covered."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    OmegaConf.set_struct(cfg, False)
    cfg.data.fold = int(fold)
    ckpt = _pick_best_ckpt(arm_root / f"fold{fold}" / "checkpoints")
    model, _dm, batches = load_fold_model_and_val_batches(
        cfg, ckpt, splits_path, fold, device,
        precomputed_dir=str(_ROOT / "data/precomputed"),
    )
    enc = model.encoder
    if enc.blood_tokens is None:
        raise ValueError(
            f"{ckpt} was rebuilt WITHOUT blood tokens, so there is no blood position to read mass "
            f"on. The config passed here has to be the arm's own.")
    n_platforms = enc.blood_tokens.n_platforms
    C = enc.n_cell_types

    per_op: dict[str, list[np.ndarray]] = {"hgt_from_ct": [], "ct_from_hgt": []}
    per_platform: list[np.ndarray] = []
    covered_flag: list[np.ndarray] = []
    n_own: list[np.ndarray] = []
    with torch.no_grad():
        for batch in batches:
            b = move_batch_to_device(batch, device)
            block = model._batch_to_encoder_kwargs(b)["blood_block"]
            kv, mask = enc.blood_tokens(block)
            hgt_emb, cell_emb = _compute_branch_embeddings(enc, b)
            _, maps = enc.fusion_layer(
                hgt_emb, cell_emb, extra_kv=kv, extra_mask=mask, return_attention=True)
            for name in per_op:
                a = maps[name].float()                       # [B, H, C, C + P]
                per_op[name].append(
                    a[..., C:].sum(-1).mean(1).cpu().numpy())  # [B, C]
            # Which platform token the weight went to, averaged over heads and cell types.
            a = maps["hgt_from_ct"].float()[..., C:]          # [B, H, C, P]
            per_platform.append(a.mean(1).mean(1).cpu().numpy())
            covered_flag.append(mask.any(1).cpu().numpy())
            n_own.append(mask.sum(1).cpu().numpy())

    cov = np.concatenate(covered_flag)
    n_plat = np.concatenate(n_own)
    out: dict = {
        "fold": fold, "ckpt": ckpt.name, "n_donors": int(cov.size),
        "n_covered": int(cov.sum()), "n_uncovered": int((~cov).sum()),
        "platforms": list(enc.blood_tokens.platforms),
        "mean_platforms_per_covered_donor": round(float(n_plat[cov].mean()), 4) if cov.any() else None,
    }
    for name, chunks in per_op.items():
        m = np.concatenate(chunks, axis=0)                    # [N, C]
        out[name] = {
            "mass_covered_mean": round(float(m[cov].mean()), 6) if cov.any() else None,
            "mass_uncovered_max": float(np.abs(m[~cov]).max()) if (~cov).any() else None,
            "mass_covered_per_celltype": {
                ct: round(float(v), 6)
                for ct, v in zip(CELL_TYPE_ORDER[:m.shape[1]], m[cov].mean(0))
            } if cov.any() else {},
            "mass_covered_celltype_min": round(float(m[cov].mean(0).min()), 6) if cov.any() else None,
            "mass_covered_celltype_max": round(float(m[cov].mean(0).max()), 6) if cov.any() else None,
        }
    pp = np.concatenate(per_platform, axis=0)                 # [N, P]
    out["per_platform_mass_covered"] = {
        p: round(float(v), 6)
        for p, v in zip(enc.blood_tokens.platforms, pp[cov].mean(0))
    } if cov.any() else {}
    # THE MASK CHECK. An uncovered donor has every blood key excluded from the softmax, so their
    # mass is exactly zero, not approximately so.
    for name in per_op:
        um = out[name]["mass_uncovered_max"]
        if um is not None and um != 0.0:
            raise AssertionError(
                f"fold {fold} {name}: an uncovered donor carries attention mass {um} on the blood "
                f"positions. The missingness bit did not become a mask, and every number from this "
                f"arm describes a model that spent weight on a platform the donor does not have.")
    assert n_platforms == len(out["platforms"])
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-root", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=None,
                    help="Must match the seed the checkpoints were trained at; a content-shuffled "
                         "control's block is drawn from it.")
    ap.add_argument("--splits-path", type=Path, default=_ROOT / "outputs/splits.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = OmegaConf.merge(
        OmegaConf.load(_ROOT / "configs/default.yaml"), OmegaConf.load(args.config))
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.metadata_path = str(_ROOT / "data/metadata_ROSMAP")
    if args.seed is not None:
        cfg.experiment.seed = int(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = [fold_mass(cfg, args.arm_root, f, args.splits_path, device) for f in args.folds]
    agg = {
        "arm_root": str(args.arm_root), "config": str(args.config), "seed": args.seed,
        "what": "fraction of each cell type's cross-attention softmax spent on the blood platform "
                "tokens, averaged over heads, at each fold's own best checkpoint",
        "why": "a mass near zero means the optimiser routed around the tokens, which is a statement "
               "about the optimiser and not about blood, and any accuracy null has to be reported "
               "that way",
        "per_fold": rows,
    }
    for name in ("hgt_from_ct", "ct_from_hgt"):
        vals = [r[name]["mass_covered_mean"] for r in rows if r[name]["mass_covered_mean"] is not None]
        agg[f"{name}_mass_covered_mean_over_folds"] = round(float(np.mean(vals)), 6) if vals else None
        agg[f"{name}_mass_uncovered_max_over_folds"] = max(
            (r[name]["mass_uncovered_max"] or 0.0) for r in rows)
    agg["chance_if_uniform"] = round(
        len(rows[0]["platforms"]) / (len(CELL_TYPE_ORDER) + len(rows[0]["platforms"])), 6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(agg, indent=1) + "\n")

    print(f"\n{'fold':>5}{'n_cov':>7}{'n_unc':>7}{'hgt<-ct blood':>15}{'ct<-hgt blood':>15}"
          f"{'unc max':>10}")
    for r in rows:
        print(f"{r['fold']:>5}{r['n_covered']:>7}{r['n_uncovered']:>7}"
              f"{r['hgt_from_ct']['mass_covered_mean']:>15.6f}"
              f"{r['ct_from_hgt']['mass_covered_mean']:>15.6f}"
              f"{r['hgt_from_ct']['mass_uncovered_max']:>10.1f}")
    print(f"\nuniform-attention reference (P of 31 + P): {agg['chance_if_uniform']:.6f}")
    print(f"[WROTE] {args.out}")


if __name__ == "__main__":
    main()
