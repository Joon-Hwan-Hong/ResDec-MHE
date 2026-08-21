"""Score a residual variant's NESTED run against its own base, reading every number from an artifact.

WHY THIS IS A TRACKED SCRIPT AND NOT A SHELL BLOCK. The equivalent comparison for `gpath_only` was done
inline in a terminal and never elevated, so its table could not be re-derived without retyping it. Three
more variants need the same treatment, and the 2026-08-19 artifact audit was largely about numbers whose
provenance had evaporated. Every value below is read from a file; nothing is carried as a literal.

WHAT IS BEING COMPARED, AND WHY EACH PIECE COMES FROM WHERE IT DOES.

    NESTED    outputs/audit_nested_variants/<v>/seed<s>/fold<k>/val_predictions_best.npz -> r2
              The honest number: the epoch was chosen on a 62-donor inner split carved out of the
              training portion, then scored on the held-out outer fold at full n.

    BASE      outputs/canonical/cogn_residual/<v>/stacked_cache/tabpfn_outer_fold<k>.npz
              R2 of `y_tabpfn` against `y_true`. This is the variant's OWN stacked base. Using the
              raw-cognition TabPFN cache instead is the exact mislabelling D592 found, which flipped
              the verdict in 10 of 10 arm-seed combinations, so the base is taken from the variant's
              own stacked cache and nowhere else.

    RECORDED  outputs/canonical/cogn_residual/<v>/p5_seed<s>/fold<k>/val_predictions_best.npz -> r2
              The epoch-selected number this project has been quoting. RECORDED minus NESTED is the
              INFLATION that selecting on the scored fold buys.

THE MARGIN IS AGAINST THE BASE, NOT AGAINST ANOTHER ARM. A margin between two differently-selected arms
is meaningless, which is the whole reason the nested work exists.

A GUARD THAT MUST PASS BEFORE ANY NUMBER IS PRINTED. `gpath_only`'s fold-0 stacked base is recorded in
the D-log as +0.2360. This script recomputes it from the artifact and ABORTS if it does not reproduce,
because a base read the wrong way is precisely the failure that made the residual-variant comparisons
wrong once already. Reproducing a stored value before trusting a recomputed one is the rule here.

PAIRED ACROSS FOLDS, because folds are the unit that recurs. The per-fold spread across seeds is printed
beside every mean: seed-to-seed spread has exceeded the margins argued over in this project before, and
a mean without it invites a claim no single seed supports.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
NESTED = ROOT / "outputs/audit_nested_variants"
CANON = ROOT / "outputs/canonical/cogn_residual"

GUARD_VARIANT, GUARD_FOLD, GUARD_VALUE = "gpath_only", 0, 0.2360   # D-log record


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def base_r2(variant: str, fold: int) -> float:
    f = CANON / variant / "stacked_cache" / f"tabpfn_outer_fold{fold}.npz"
    if not f.exists():
        raise SystemExit(f"missing the variant's OWN stacked base: {f}")
    z = np.load(f, allow_pickle=True)
    return r2(z["y_true"], z["y_tabpfn"])


def guard() -> None:
    got = base_r2(GUARD_VARIANT, GUARD_FOLD)
    if abs(got - GUARD_VALUE) > 5e-4:
        raise SystemExit(
            f"GUARD FAILED: {GUARD_VARIANT} fold {GUARD_FOLD} stacked base recomputes to {got:+.6f} "
            f"but the D-log records {GUARD_VALUE:+.4f}. The base is being read the wrong way; this is "
            "the mislabelling that flipped 10 of 10 verdicts in D592. Refusing to print anything.")
    print(f"guard: {GUARD_VARIANT} fold {GUARD_FOLD} base recomputes to {got:+.6f}, "
          f"matching the recorded {GUARD_VALUE:+.4f}")


def collect(variant: str) -> dict:
    vdir = NESTED / variant
    if not vdir.exists():
        raise SystemExit(f"no nested run for {variant} at {vdir}")
    seeds = sorted(int(m.group(1)) for d in vdir.iterdir()
                   if (m := re.fullmatch(r"seed(\d+)", d.name)))
    rows = {}
    for k in range(5):
        nested = {}
        for s in seeds:
            f = vdir / f"seed{s}" / f"fold{k}" / "val_predictions_best.npz"
            if f.exists():
                nested[s] = float(np.load(f, allow_pickle=True)["r2"])
        if not nested:
            continue
        # INFLATION IS A LIKE-FOR-LIKE QUANTITY, so the epoch-selected side must use the SAME SEEDS
        # the nested side used. gpath_only has five recorded seeds but was run nested at two; averaging
        # all five against a two-seed nested mean mixes a seed-composition difference into what is
        # supposed to isolate the selection effect, and it shifted the number by 0.005 when I did it.
        rec = {}
        for s in nested:
            f = CANON / variant / f"p5_seed{s}" / f"fold{k}" / "val_predictions_best.npz"
            if f.exists():
                rec[s] = float(np.load(f, allow_pickle=True)["r2"])
        rows[k] = {"nested": nested, "base": base_r2(variant, k), "recorded": rec}
    return {"variant": variant, "seeds": seeds, "folds": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    a = ap.parse_args()
    guard()

    out = {}
    for v in a.variants:
        d = collect(v)
        rows = d["folds"]
        if not rows:
            print(f"\n{v}: no completed folds yet")
            continue
        print(f"\n=== {v}: nested selection against its OWN stacked base "
              f"(seeds {d['seeds']}, {len(rows)} folds complete) ===")
        print(f"{'fold':<6}{'nested':>10}{'spread':>9}{'base':>10}{'margin':>10}"
              f"{'recorded':>11}{'inflation':>11}")
        nested_means, bases, margins, infl = [], [], [], []
        for k, r in sorted(rows.items()):
            nm = float(np.mean(list(r["nested"].values())))
            sp = float(max(r["nested"].values()) - min(r["nested"].values())) if len(r["nested"]) > 1 else 0.0
            mg = nm - r["base"]
            rc = float(np.mean(list(r["recorded"].values()))) if r["recorded"] else float("nan")
            inf = rc - nm
            nested_means.append(nm); bases.append(r["base"]); margins.append(mg)
            if np.isfinite(inf):
                infl.append(inf)
            print(f"{k:<6}{nm:>+10.4f}{sp:>9.4f}{r['base']:>+10.4f}{mg:>+10.4f}"
                  f"{rc:>+11.4f}{inf:>+11.4f}")
        nm, bm = float(np.mean(nested_means)), float(np.mean(bases))
        mg = nm - bm
        print(f"\n  {len(rows)}-fold: nested {nm:+.4f} | base {bm:+.4f} | MARGIN {mg:+.4f}")
        if len(margins) > 1:
            t = stats.ttest_rel(nested_means, bases)
            dz = float(np.mean(margins) / np.std(margins, ddof=1)) if np.std(margins, ddof=1) else float("nan")
            print(f"  paired t {t.statistic:+.3f}, p {t.pvalue:.4f}, dz {dz:+.3f}, "
                  f"{sum(1 for m in margins if m > 0)}/{len(margins)} folds positive")
        if infl:
            rec_seeds = sorted({s for r in rows.values() for s in r["recorded"]})
            same = rec_seeds == d["seeds"]
            print(f"  recorded (epoch-selected) mean inflation over nested: {np.mean(infl):+.4f}"
                  f"   [recorded seeds {rec_seeds} vs nested {d['seeds']}"
                  f"{'' if same else ' -- NOT MATCHED, inflation carries a seed difference'}]")
        else:
            print("  no epoch-selected run found for these folds, so inflation is not computable here")
        out[v] = {"n_folds": len(rows), "seeds": d["seeds"],
                  "nested_mean": nm, "base_mean": bm, "margin": mg,
                  "per_fold": {str(k): {"nested_mean": float(np.mean(list(r["nested"].values()))),
                                        "nested_by_seed": r["nested"], "base": r["base"],
                                        "recorded_by_seed": r["recorded"]} for k, r in rows.items()},
                  "paired_t_p": (float(stats.ttest_rel(nested_means, bases).pvalue)
                                 if len(margins) > 1 else None),
                  "folds_positive": int(sum(1 for m in margins if m > 0)),
                  "mean_inflation": (float(np.mean(infl)) if infl else None)}

    f = ROOT / "outputs/canonical/cogn_residual/nested_variant_summary.json"
    prev = json.loads(f.read_text()) if f.exists() else {}
    prev.update(out)
    f.write_text(json.dumps(prev, indent=2))
    print(f"\nwrote {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
