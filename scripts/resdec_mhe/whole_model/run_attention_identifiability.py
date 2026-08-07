"""Per-CT argmax identifiability for the attention family on the RESIDUAL targets.

Why this exists. `RANK_CONSENSUS_METHODS` carries ten methods, and the residual-target
consensus includes all ten on the strength of identifiability measured on the COMPOSITE
target (D220: P(argmax) 0.995-1.000). D357 then measured that CMI's verdict does NOT
transfer between those two targets, which makes the same transfer for the other methods
an assumption rather than a measurement.

The attention family is checkable for free: `per_subject_attribution.npz` persists a
[N, C] array per readout on both residual targets, and `per_ct_argmax_identifiability`
resamples exactly that axis.

The reduction is ANCHORED before it is bootstrapped. The recorded summary's
`mean_importance` must be reproducible from the per-subject array, otherwise the
bootstrap would be resampling a different quantity than the one the consensus scores,
and a disagreement would be unattributable between the two.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from src.analysis.whole_model.method_registry import score_attention  # noqa: E402
from src.analysis.whole_model.occlusion import (  # noqa: E402
    per_ct_argmax_identifiability,
)

READOUTS = ("attnlrp", "gmar", "gaf_af", "gaf_agf", "gaf_gf")
TARGETS = ("multi_axis", "gpath_only")
ROOT = pathlib.Path(__file__).resolve().parents[3]


def top5_stability(per_subject: np.ndarray, *, n_boot: int, seed: int) -> dict:
    """Stability of the TOP-5 SET, which is what the rank consensus actually consumes.

    `per_ct_argmax_identifiability` answers a different question. `top5_counts` tallies
    membership of each method's top five, so a method whose leading two cell types swap
    freely can still contribute a perfectly stable set of five, and a method with a
    decisive argmax can still have an unstable fifth place. Reporting argmax share as
    though it licensed the consensus would be scoring one quantity to justify another.

    Returns the mean Jaccard against the observed top five, the rate at which the whole
    set is reproduced exactly, and the weakest member's inclusion probability, which is
    the binding constraint on set stability.
    """
    n, n_ct = per_subject.shape
    observed = np.argsort(-per_subject.mean(axis=0))[:5]
    obs_set = set(observed.tolist())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    # Mean over the resampled subject axis, one replicate per row.
    means = per_subject[idx].mean(axis=1)  # [n_boot, C]
    # argpartition gives the top-5 membership without a full sort per replicate.
    top = np.argpartition(-means, 5, axis=1)[:, :5]

    incl = np.zeros(n_ct, dtype=np.int64)
    np.add.at(incl, top.ravel(), 1)
    incl_p = incl / n_boot

    inter = np.array([len(obs_set & set(row.tolist())) for row in top])
    return {
        "top5_mean_jaccard": float(np.mean(inter / (10 - inter))),
        "top5_exact_rate": float(np.mean(inter == 5)),
        "top5_weakest_incl": float(np.min(incl_p[observed])),
    }


def analyse(target: str) -> list[dict]:
    base = ROOT / "outputs/canonical/cogn_residual" / target / "interpretability"
    npz_path = base / "attention_attribution/per_subject_attribution.npz"
    summary = json.loads(
        (base / "attention_attribution/attention_attribution_summary.json").read_text()
    )

    rows: list[dict] = []
    with np.load(npz_path, allow_pickle=True) as z:
        fold = np.asarray(z["fold"])
        for readout in READOUTS:
            # The scored quantity is the mean of the ABSOLUTE per-subject value.
            # attnlrp is signed (21.6 percent of its entries are negative) so the
            # signed mean and the absolute mean differ for it by 30 to 60 percent;
            # the other four readouts are non-negative, where the two coincide. Taking
            # the absolute value here is therefore not a safeguard but the definition,
            # and resampling the signed array would bootstrap a different estimand.
            per_subject = np.abs(np.asarray(z[readout], dtype=np.float64))  # [N, C]

            # ANCHOR. Reproduce the recorded per-CT score from the per-subject array
            # before resampling it. The registry scores `mean_importance`; the mean is
            # taken over the subject axis, which is the axis the bootstrap resamples.
            recorded = score_attention(summary, readout)
            order = sorted(recorded)
            recomputed = per_subject.mean(axis=0)
            if len(order) != per_subject.shape[1]:
                raise SystemExit(
                    f"{target}/{readout}: summary lists {len(order)} cell types but the "
                    f"per-subject array carries {per_subject.shape[1]} columns"
                )
            # The npz column order is the canonical CELL_TYPE_ORDER, not sorted order,
            # so match on the recorded ranking's own values rather than assuming either.
            rec_vals = np.array([recorded[c] for c in order])
            max_abs = float(np.max(np.abs(np.sort(recomputed) - np.sort(rec_vals))))
            rel = max_abs / max(float(np.max(np.abs(rec_vals))), 1e-30)

            res = per_ct_argmax_identifiability(per_subject, n_boot=10000, seed=42)
            res_str = per_ct_argmax_identifiability(
                per_subject, n_boot=10000, seed=42, strata=fold
            )
            share = np.asarray(res["argmax_share"], dtype=float)
            top5 = top5_stability(per_subject, n_boot=10000, seed=42)
            rows.append(
                {
                    "target": target,
                    "method": readout,
                    "anchor_rel_err": rel,
                    "top1_share": float(share.max()),
                    "top1_idx": int(np.argmax(share)),
                    "margin": float(res["margin"]),
                    "top1_share_stratified": float(
                        np.max(np.asarray(res_str["argmax_share"], dtype=float))
                    ),
                    **top5,
                }
            )
    return rows


def main() -> None:
    all_rows: list[dict] = []
    for target in TARGETS:
        all_rows.extend(analyse(target))

    print(f"{'target':<11}{'method':<10}{'anchor':>10}{'P(argmax)':>11}{'margin':>9}"
          f"{'top5_jac':>10}{'top5_exact':>12}{'weakest':>9}  consensus-relevant verdict")
    for r in all_rows:
        # The consensus consumes top-5 MEMBERSHIP, so the verdict is read off the set
        # statistic, not the argmax share. Both are printed because they dissociate.
        ok = "top5 STABLE" if r["top5_exact_rate"] >= 0.90 else (
            "top5 usable" if r["top5_exact_rate"] >= 0.70 else "top5 UNSTABLE"
        )
        flag = "" if r["anchor_rel_err"] < 1e-5 else "  <-- ANCHOR FAILED"
        print(f"{r['target']:<11}{r['method']:<10}{r['anchor_rel_err']:>10.2e}"
              f"{r['top1_share']:>11.3f}{r['margin']:>9.3f}"
              f"{r['top5_mean_jaccard']:>10.3f}{r['top5_exact_rate']:>12.3f}"
              f"{r['top5_weakest_incl']:>9.3f}  {ok}{flag}")

    out = ROOT / "outputs/canonical/interpretability/whole_model/attention_identifiability/attention_identifiability.json"
    out.write_text(json.dumps(all_rows, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
