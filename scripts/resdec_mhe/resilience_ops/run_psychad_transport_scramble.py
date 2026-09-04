"""The context-scramble null for the PsychAD transport, so it carries the control SEA-AD carries.

WHY THIS EXISTS SEPARATELY FROM THE POINT ESTIMATE. The manuscript's SEA-AD paragraph reports a
shuffled-label arm beside the transported one, and a PsychAD paragraph placed next to it without an
equivalent would present a weaker control as an equal one. The analytic Spearman p on 762
independent donors is not the weak link; what it cannot address is whether the transport machinery
manufactures rank agreement on its own. Permuting the ROSMAP context target and transporting again
answers exactly that, and it is the construction EXP-335 already uses for both SEA-AD directions.

INPUTS COME FROM THE POINT-ESTIMATE PRODUCER'S OWN `build_inputs`, not a second copy of that
loading, so the null is taken on the arrays the observed value was taken on. The observed value is
recomputed here and checked against the stored one before any draw is read, because a null is
meaningless against a number this run cannot reproduce.

ONLY THE PRIMARY VARIANT IS SCRAMBLED. The sensitivity variant differs by 39 features and shares the
question; a null for it would cost the same again and answer nothing the primary does not.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/run_psychad_transport_scramble.py \
         --n-perm 200
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.run_psychad_transport import (  # noqa: E402
    BRACKET, DEVICE, SEED, TABPFN_CACHE, build_inputs,
)
from scripts.resdec_mhe.tabpfn._helpers import resolve_tabpfn_cache_dir  # noqa: E402
from src.analysis.replication.base_transport import select_top_k, transport_one_fold  # noqa: E402

POINT = _ROOT / "outputs/canonical/psychad_transport.json"
OUT = _ROOT / "outputs/canonical/psychad_transport_context_scramble.json"
VARIANT = "primary_drop_unmeasured"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("psychad_scramble")


def transport(Xc: np.ndarray, yc: np.ndarray, Xq: np.ndarray) -> np.ndarray:
    return np.asarray(transport_one_fold(Xc, yc.astype(np.float32), Xq,
                                         seed=SEED, bracket=BRACKET, device=DEVICE)[0]).reshape(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--reproduction-tolerance", type=float, default=0.02,
                    help="how far the recomputed Spearman may sit from the stored one. TabPFN runs "
                         "on GPU, so this is a tolerance and not an equality")
    args = ap.parse_args()
    resolve_tabpfn_cache_dir(default=TABPFN_CACHE)
    t0 = time.time()

    stored = json.loads(POINT.read_text())["arms"]
    inp = build_inputs()
    sel = inp["idx"][inp["variants"][VARIANT]]
    Xc_all = select_top_k(inp["Xr"], sel)
    Xq = select_top_k(inp["Xq_full"], sel)
    meta = inp["meta"]

    pairings = {
        "residual_to_residual": (inp["res"], inp["has_res"], meta["residual"].to_numpy(float)),
        "cognition_to_cdr": (inp["cog"], np.ones(len(inp["Xr"]), bool),
                             meta["cdr_oriented"].to_numpy(float)),
    }

    arms = {}
    rng = np.random.default_rng(42)
    for pairing, (yc_all, cmask, yq) in pairings.items():
        Xc, yc = Xc_all[cmask], yc_all[cmask]
        obs = float(stats.spearmanr(transport(Xc, yc, Xq), yq).statistic)
        was = float(stored[f"{VARIANT}::{pairing}"]["spearman"])
        if abs(obs - was) > args.reproduction_tolerance:
            raise RuntimeError(
                f"{pairing}: recomputed Spearman {obs:+.4f} against the stored {was:+.4f}, a gap of "
                f"{abs(obs - was):.4f} beyond the {args.reproduction_tolerance} tolerance. A null "
                f"against an unreproducible point estimate says nothing; refusing.")
        log.info("%s: recomputed %+.4f, stored %+.4f", pairing, obs, was)

        draws = np.empty(args.n_perm)
        for i in range(args.n_perm):
            draws[i] = float(stats.spearmanr(
                transport(Xc, rng.permutation(yc), Xq), yq).statistic)
            log.info("  %s scramble %d/%d: %+.4f", pairing, i + 1, args.n_perm, draws[i])
        arms[pairing] = {
            "n_context": int(cmask.sum()), "n_query": len(yq), "n_features": int(Xc.shape[1]),
            "spearman_stored": round(was, 4), "spearman_recomputed": round(obs, 4),
            "n_perm": args.n_perm,
            "null_mean": round(float(draws.mean()), 4), "null_sd": round(float(draws.std()), 4),
            "null_max_abs": round(float(np.abs(draws).max()), 4),
            "z_over_null": round(float((was - draws.mean()) / draws.std()), 2),
            "p_two_sided": round(float((np.sum(np.abs(draws) >= abs(was)) + 1)
                                       / (args.n_perm + 1)), 5),
            "draws": [round(float(v), 4) for v in draws],
        }
        log.info("%s: null %+.4f +/- %.4f, p %.5f", pairing,
                 arms[pairing]["null_mean"], arms[pairing]["null_sd"],
                 arms[pairing]["p_two_sided"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether the PsychAD transport's rank agreement survives destroying the "
                    "correspondence between ROSMAP expression and the ROSMAP target, which is the "
                    "control the SEA-AD arm carries.",
        "construction": "the ROSMAP context target is permuted across context donors, the transport "
                        "is refitted, and the transported prediction is correlated with the same "
                        "unchanged PsychAD target. Query, features and seed are held fixed, so a "
                        "draw differs from the observed arm only in that correspondence.",
        "p_floor": f"1/(n_perm+1) = {1.0 / (args.n_perm + 1):.5f}; a p at the floor says no draw "
                   f"reached the observed value and not how much smaller the probability is",
        "variant": VARIANT,
        "arms": arms,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    log.info("[WROTE] %s", OUT.relative_to(_ROOT))


if __name__ == "__main__":
    main()
