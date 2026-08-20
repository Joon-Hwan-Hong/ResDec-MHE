"""Recompute the model-versus-TabPFN comparison for the two residual arms that scored it on the wrong target.

THE DEFECT, AND HOW IT WAS CONFIRMED RATHER THAN INFERRED. `gpath_only` and `multi_axis` predict the
RESIDUAL target. Their `best_vs_tabpfn_summary.json` files record `tabpfn_dir = data/canonical`, which
is the RAW-COGNITION TabPFN cache. So `ours` is scored against residual truth while `tab_ge` and
`tab_en` are scored against raw-cognition truth, and the two columns of a single comparison table are
R2 values on different targets.

This is not read off the label. The two caches were opened and their `y_true` compared on the SAME
subjects in the same fold:

    data/canonical fold 0 y_true : mean -0.9116  sd 1.1767
    gpath_only     fold 0 y_true : mean +0.0102  sd 0.9887   (a residual is centred by construction)
    Pearson between them +0.8793, and they are NOT equal.

and the recorded number reproduces exactly from the wrong cache: the file's fold-0 `tab_ge` r2 of
0.4753 is `data/canonical`'s fold-0 R2 to four decimals. That is what makes this a confirmed
mislabel rather than a suspicion.

SCOPE, MEASURED. 58 `best_vs_tabpfn_summary.json` files name `data/canonical`, and every one is under
`gpath_only` or `multi_axis`. Every later residual arm (`copath_*`, `domain_*`, `panel_*`) points at
its own cache. This is a legacy defect in the two original arms, not a systemic one, and that
boundary matters: it means no co-pathology or cognitive-domain result inherits it.

WHY NOTHING IS OVERWRITTEN. The existing files are the record of what was actually run and computed.
Editing them would destroy the evidence that the mislabel happened while leaving nothing that says so.
The correction is written alongside, and the original values are carried INSIDE it so the two can be
compared without opening both.

THE CORRECTION DOES NOT ESTABLISH THAT THE MODEL WINS, AND SAYING SO WOULD REPEAT THE ORIGINAL ERROR
IN THE OPPOSITE DIRECTION. `ours` is best-epoch selected on the very fold whose R2 it reports, and the
TabPFN comparator has no epoch selection to exploit. So the corrected margin is an UPPER BOUND on the
model's advantage, computed under a selection asymmetry that favours the model. The nested-CV run is
the experiment that resolves it. Every margin here is reported with that label attached.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/cogn_residual")
WRONG_CACHE = Path("/host/milan/tank/Joon/proj_ml_snrna/data/canonical")
ARMS = ("gpath_only", "multi_axis")
OUT = ROOT / "corrected_tabpfn_comparator.json"


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def cache_r2_by_fold(cache: Path) -> dict[int, float]:
    """Per-fold R2 of the cached TabPFN prediction against the y_true stored beside it.

    Scoring against the cache's OWN y_true is the whole point: it is what makes the target explicit
    instead of assumed. A cache whose y_true is raw cognition can only produce a raw-cognition R2.
    """
    out: dict[int, float] = {}
    for f in sorted(cache.glob("tabpfn_outer_fold[0-9].npz")):
        k = int(f.stem.replace("tabpfn_outer_fold", ""))
        z = np.load(f, allow_pickle=True)
        out[k] = r2(z["y_true"], z["y_tabpfn"])
    return out


def y_true_signature(cache: Path, fold: int = 0) -> dict:
    z = np.load(cache / f"tabpfn_outer_fold{fold}.npz", allow_pickle=True)
    y = np.asarray(z["y_true"], float)
    return {"n": int(y.size), "mean": float(y.mean()), "sd": float(y.std())}


def main() -> int:
    report: dict = {
        "what": "model-vs-TabPFN for the two residual arms whose recorded comparator was the raw-cognition cache",
        "caveat": (
            "Every margin below is an UPPER BOUND. `ours` is best-epoch selected on the fold it "
            "reports; the TabPFN comparator has no epoch selection. The nested-CV run resolves it."
        ),
        "arms": {},
    }

    wrong = cache_r2_by_fold(WRONG_CACHE)
    wrong_sig = y_true_signature(WRONG_CACHE)
    print(f"WRONG comparator, data/canonical (raw cognition): mean R2 "
          f"{np.mean(list(wrong.values())):+.4f}   fold0 y_true mean {wrong_sig['mean']:+.4f} sd {wrong_sig['sd']:.4f}")

    for arm in ARMS:
        cache = ROOT / arm / "tabpfn_cache"
        if not cache.is_dir():
            print(f"SKIP {arm}: no own tabpfn_cache")
            continue
        right = cache_r2_by_fold(cache)
        right_sig = y_true_signature(cache)

        # A residual is centred by construction; raw cognition in this cohort is not. If the arm's own
        # cache did NOT look like a residual, the premise of this whole correction would be wrong, so
        # it is checked rather than assumed.
        assert abs(right_sig["mean"]) < 0.25, (
            f"{arm}: its own cache has y_true mean {right_sig['mean']:+.4f}, which does not look like "
            "a residual. Do not apply this correction without re-deriving what that cache holds."
        )

        seeds: dict = {}
        for summ in sorted((ROOT / arm).glob("p5_seed*/best_vs_tabpfn_summary.json")):
            doc = json.loads(summ.read_text())
            per = doc.get("per_fold", [])
            ours = {int(p["fold"]): float(p["ours"]["r2"]) for p in per if "ours" in p}
            rec_ge = {int(p["fold"]): float(p["tab_ge"]["r2"]) for p in per if "tab_ge" in p}

            folds = sorted(set(ours) & set(right))
            ours_m = float(np.mean([ours[f] for f in folds]))
            right_m = float(np.mean([right[f] for f in folds]))
            rec_m = float(np.mean([rec_ge[f] for f in folds])) if rec_ge else float("nan")

            # Does the RECORDED comparator reproduce the wrong cache? This is the confirmation step,
            # re-run every time rather than trusted from the docstring.
            reproduces = all(
                abs(rec_ge[f] - wrong[f]) < 1e-6 for f in folds if f in rec_ge and f in wrong
            )

            seeds[summ.parent.name] = {
                "n_folds": len(folds),
                "ours_mean_r2": ours_m,
                "recorded_comparator_mean_r2": rec_m,
                "recorded_comparator_reproduces_raw_cognition_cache": bool(reproduces),
                "correct_comparator_mean_r2": right_m,
                "margin_as_recorded": ours_m - rec_m,
                "margin_corrected_UPPER_BOUND": ours_m - right_m,
                "verdict_as_recorded": "model loses" if ours_m < rec_m else "model wins",
                "verdict_corrected": "model wins" if ours_m > right_m else "model loses",
            }

        report["arms"][arm] = {
            "own_cache": str(cache),
            "own_cache_fold0_y_true": right_sig,
            "raw_cognition_fold0_y_true": wrong_sig,
            "correct_comparator_per_fold": {str(k): v for k, v in sorted(right.items())},
            "wrong_comparator_per_fold": {str(k): v for k, v in sorted(wrong.items())},
            "seeds": seeds,
        }

        print(f"\n{'='*96}\n{arm}\n{'='*96}")
        print(f"  its own cache fold0 y_true: mean {right_sig['mean']:+.4f} sd {right_sig['sd']:.4f}  "
              f"-> correct comparator mean R2 {np.mean(list(right.values())):+.4f}")
        print(f"  {'seed':<12}{'ours':>9}{'recorded':>11}{'correct':>10}"
              f"{'margin rec':>12}{'margin corr':>13}   reproduces-wrong-cache")
        for s, v in seeds.items():
            print(f"  {s:<12}{v['ours_mean_r2']:>+9.4f}{v['recorded_comparator_mean_r2']:>+11.4f}"
                  f"{v['correct_comparator_mean_r2']:>+10.4f}{v['margin_as_recorded']:>+12.4f}"
                  f"{v['margin_corrected_UPPER_BOUND']:>+13.4f}   {v['recorded_comparator_reproduces_raw_cognition_cache']}")
        flips = sum(1 for v in seeds.values() if v["verdict_as_recorded"] != v["verdict_corrected"])
        print(f"  seeds whose VERDICT flips once the comparator is corrected: {flips} of {len(seeds)}")
        report["arms"][arm]["n_seeds_verdict_flips"] = flips

        # ---- THE COMPARISON THAT IS NOT SELECTION-INFLATED ------------------------------------
        #
        # Everything above uses `ours`, which is the BEST-EPOCH value: the checkpoint was chosen by
        # `val/r2` on the very fold whose R2 is then reported. TabPFN has no epochs, so it cannot
        # exploit that. Reporting the corrected margin alone would therefore repeat the original
        # error with the sign reversed, which is why the final-epoch value is computed here rather
        # than left as a caveat sentence.
        #
        # `val_predictions_final.npz` is the last epoch's held-out prediction, taken with no
        # selection at all, and it is the estimator the permutation nulls actually use. Scoring it
        # against the same residual truth puts model and comparator on the same footing.
        fin_by_seed: dict = {}
        for seed_dir in sorted((ROOT / arm).glob("p5_seed*")):
            per_fold = {}
            for npz in sorted(seed_dir.glob("fold[0-9]/val_predictions_final.npz")):
                k = int(npz.parent.name.replace("fold", ""))
                z = np.load(npz, allow_pickle=True)
                keys = set(z.keys())
                yk = next((c for c in ("targets", "y_true", "y") if c in keys), None)
                pk = next((c for c in ("predictions", "y_pred", "preds", "y_hat") if c in keys), None)
                if yk is None or pk is None:
                    continue
                mine = r2(z[yk], z[pk])
                # Verify the verifier: these files also store the R2 the training run computed. If my
                # recomputation disagrees with it, one of the two is wrong and neither should be used.
                if "r2" in keys:
                    stored = float(z["r2"])
                    assert abs(mine - stored) < 1e-5, (
                        f"{npz}: recomputed R2 {mine:.6f} disagrees with the stored {stored:.6f}. "
                        "Resolve this before quoting either."
                    )
                per_fold[k] = mine
            if per_fold:
                fin_by_seed[seed_dir.name] = {
                    "per_fold": {str(k): v for k, v in sorted(per_fold.items())},
                    "mean_r2": float(np.mean(list(per_fold.values()))),
                    "n_folds": len(per_fold),
                }
        if fin_by_seed:
            fin_means = [v["mean_r2"] for v in fin_by_seed.values()]
            right_m_all = float(np.mean(list(right.values())))
            report["arms"][arm]["final_epoch"] = {
                "by_seed": fin_by_seed,
                "mean_across_seeds": float(np.mean(fin_means)),
                "correct_comparator": right_m_all,
                "margin_at_matched_estimator": float(np.mean(fin_means)) - right_m_all,
                "n_seeds_model_beats_comparator": int(sum(m > right_m_all for m in fin_means)),
            }
            fe = report["arms"][arm]["final_epoch"]
            print(f"\n  FINAL-EPOCH (no selection; the estimator the nulls use):")
            for s, v in fin_by_seed.items():
                print(f"      {s:<12} mean R2 {v['mean_r2']:>+8.4f} over {v['n_folds']} folds")
            print(f"      across seeds {fe['mean_across_seeds']:+.4f} vs correct comparator "
                  f"{right_m_all:+.4f}  ->  margin {fe['margin_at_matched_estimator']:+.4f}")
            print(f"      seeds where the model beats its own TabPFN base: "
                  f"{fe['n_seeds_model_beats_comparator']} of {len(fin_means)}")

    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
