"""Chunked-vs-unchunked MTG, beside the machine's own unchunked-vs-unchunked spread."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/attn_chunk")
READOUTS = ["attnlrp", "gmar", "gaf_af", "gaf_agf", "gaf_gf"]


def per_ct(summary_path: Path, readout: str) -> tuple[list[str], np.ndarray]:
    payload = json.loads(summary_path.read_text())
    rows = payload[readout]["rank_by_mean_importance"]
    order = sorted(rows, key=lambda r: r["cell_type"])
    return ([r["cell_type"] for r in order],
            np.array([r["mean_importance"] for r in order], dtype=np.float64))


def ranked(summary_path: Path, readout: str) -> list[str]:
    payload = json.loads(summary_path.read_text())
    return [r["cell_type"] for r in payload[readout]["rank_by_mean_importance"]]


def main() -> int:
    a, b, c = (ROOT / t for t in ("A_unchunked", "B_chunk6", "Acontrol_unchunked"))
    for d in (a, b, c):
        print(f"{d.name}: {(d / 'RESULT.txt').read_text().strip()}")
    npz = {d.name: np.load(d / "per_subject_attribution.npz", allow_pickle=True)
           for d in (a, b, c)}
    print()
    print(f"{'readout':10} {'rho(A,B)':>10} {'maxdiff(A,B)':>14} "
          f"{'maxdiff(A,Actl)':>16} {'rho(A,Actl)':>12} {'rank moves':>11}")
    for r in READOUTS:
        names_a, va = per_ct(a / "attention_attribution_summary.json", r)
        names_b, vb = per_ct(b / "attention_attribution_summary.json", r)
        names_c, vc = per_ct(c / "attention_attribution_summary.json", r)
        assert names_a == names_b == names_c
        rho_ab = spearmanr(va, vb).statistic
        rho_ac = spearmanr(va, vc).statistic
        md_ab = float(np.abs(npz["A_unchunked"][r] - npz["B_chunk6"][r]).max())
        md_ac = float(
            np.abs(npz["A_unchunked"][r] - npz["Acontrol_unchunked"][r]).max()
        )
        ra, rb = ranked(a / "attention_attribution_summary.json", r), \
            ranked(b / "attention_attribution_summary.json", r)
        moves = sum(1 for x, y in zip(ra, rb) if x != y)
        print(f"{r:10} {rho_ab:10.8f} {md_ab:14.3e} {md_ac:16.3e} "
              f"{rho_ac:12.8f} {moves:11d}")
    print()
    for d in (a, b, c):
        payload = json.loads((d / "attention_attribution_summary.json").read_text())
        print(f"{d.name}: encoder_chunk_size={payload.get('encoder_chunk_size', 'ABSENT')} "
              f"cohort={payload['cohort']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
