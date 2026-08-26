"""#434: is CMI's per-cell-type ordering identifiable for the RESIDUAL targets?

The decision this settles. The two `cogn_residual` consensus artifacts predate the
CMI exclusion and still carry CMI as a voting method. Whether they should adopt the
exclusion is NOT a house-consistency call: `method_registry.py` justifies excluding
CMI on identifiability, "estimation error exceeds the between-cell-type spread, and
no cell-type pair separates". That is a property of the ESTIMATOR AT THIS N, so it
plausibly transfers to a different outcome on the same cohort, but plausibly is not
measured. This measures it.

Three statistics, and they are deliberately redundant because each fails differently:

1. RATIO of between-CT spread to mean per-CT standard error. Below 1 means the
   ordering is mostly estimation noise. Depends on both quantities being on the same
   scale, so the subsample SD at m is rescaled to n by sqrt(m/n) (Politis-Romano).
2. IMPLIED TRUE between-CT variance, observed variance minus mean estimation
   variance. A NEGATIVE value is the unambiguous form of "no resolvable signal" and
   needs no threshold. This is the primary readout.
3. COUNT OF SEPARATING PAIRS at 95%. Threshold-free and assumption-free: it does not
   decompose a variance at all, so it survives if the variance argument is disputed.

Reference values, canonical target, re-derived from the deployed artifact:
    between-CT SD 0.00892 | mean SE 0.01859 | ratio 0.480
    implied true variance -2.69e-04 (NEGATIVE) | separating pairs 0 of 465

DECISION RULE. If the residual target reproduces that pattern (negative implied
variance AND ~zero separating pairs), it adopts the exclusion and the artifacts are
rebuilt with the current 10-method consensus. If the residual target instead shows a
POSITIVE implied variance and pairs that separate, CMI is identifiable there and
excluding it would be transferring a verdict that does not hold, which is the error
this script exists to prevent.

The instrument is validated against the canonical artifact FIRST, so a wrong answer
on the residual arm cannot be blamed on the code.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CANONICAL = ROOT / "outputs/canonical/interpretability/ct_ranking_nulls/cmi_subsample_bootstrap_ci.json"
TARGETS = {
    "multi_axis": ROOT / "outputs/canonical/cogn_residual/multi_axis/interpretability/cmi_subsample_bootstrap_ci.json",
    "gpath_only": ROOT / "outputs/canonical/cogn_residual/gpath_only/interpretability/cmi_subsample_bootstrap_ci.json",
}


def assess(path: pathlib.Path) -> dict | None:
    if not path.exists():
        return None
    per = json.loads(path.read_text())["per_ct"]
    # The producer emits None for subsample_std / ci_pr_* when a cell type drew fewer
    # than 10 valid bootstrap replicates (run_cmi_subsample_bootstrap.py:292-305).
    # np.array([...], float) raises on None, so a single degenerate cell type would
    # crash this instead of being reported. Degeneracy is itself evidence about
    # identifiability, so it is counted and excluded rather than silently dropped.
    degenerate = [c for c in per
                  if per[c].get("subsample_std") is None
                  or per[c].get("ci_pr_lo") is None
                  or per[c].get("ci_pr_hi") is None]
    cts = [c for c in per if c not in set(degenerate)]
    if len(cts) < 3:
        return {"n_ct": len(cts), "degenerate": degenerate, "unusable": True}

    obs = np.array([per[c]["observed_cmi"] for c in cts], float)
    sd = np.array([per[c]["subsample_std"] for c in cts], float)
    # The subsample SD is computed at m < n; rescale to the full-n standard error.
    scale = float(per[cts[0]]["scale_m_over_n"])
    se_n = sd * np.sqrt(scale)

    between = float(obs.std(ddof=1))
    mean_se = float(se_n.mean())
    implied = between**2 - float((se_n**2).mean())

    lo = np.array([per[c]["ci_pr_lo"] for c in cts], float)
    hi = np.array([per[c]["ci_pr_hi"] for c in cts], float)
    n = len(cts)
    sep = sum(1 for i in range(n) for j in range(i + 1, n)
              if lo[i] > hi[j] or lo[j] > hi[i])
    return {
        "n_ct": n, "between_sd": between, "mean_se": mean_se,
        "ratio": between / mean_se if mean_se else float("nan"),
        "implied_var": implied, "sep_pairs": sep, "n_pairs": n * (n - 1) // 2,
        "span": (float(obs.min()), float(obs.max())),
        "degenerate": degenerate, "unusable": False,
    }


def report(label: str, r: dict) -> bool:
    print(f"\n{label}")
    if r.get("degenerate"):
        print(f"  DEGENERATE cell types          {len(r['degenerate'])} "
              f"(fewer than 10 valid boots; excluded): {r['degenerate']}")
        print("    A cell type whose bootstrap will not resolve is itself evidence")
        print("    against a readable ordering, so this count is reported, not hidden.")
    if r.get("unusable"):
        print(f"  only {r['n_ct']} usable cell types remain; no verdict is computable.")
        return False
    print(f"  cell types                     {r['n_ct']}")
    print(f"  observed CMI span              {r['span'][0]:.4f} .. {r['span'][1]:.4f}")
    print(f"  between-CT SD                  {r['between_sd']:.5f}")
    print(f"  mean per-CT SE (rescaled to n) {r['mean_se']:.5f}")
    print(f"  ratio spread/error             {r['ratio']:.3f}"
          f"   ({'error exceeds spread' if r['ratio'] < 1 else 'spread exceeds error'})")
    print(f"  implied TRUE between-CT var    {r['implied_var']:+.6e}"
          f"   {'<- NEGATIVE, no resolvable signal' if r['implied_var'] < 0 else '<- positive'}")
    print(f"  pairs separating at 95%        {r['sep_pairs']} of {r['n_pairs']}")
    # THE TWO PRE-REGISTERED INSTRUMENTS CAN DISAGREE, and the original conjunction
    # resolved that case silently toward "identifiable". The documented rule names two
    # patterns only, "negative implied variance AND ~zero separating pairs" -> exclude,
    # and "POSITIVE implied variance and pairs that separate" -> identifiable. A target
    # with a NEGATIVE implied variance and MANY separating pairs matches neither, and
    # `implied_var < 0 and sep_pairs == 0` quietly sends it to the second branch by
    # default. On the composite and multi_axis both instruments agreed, so the gap was
    # invisible; gpath_only is the first target where they split.
    #
    # Resolved by the hierarchy this file already pre-registered, not by preference:
    # the variance decomposition "needs no threshold. This is the PRIMARY readout"
    # (docstring item 2), and the pair count is the robustness check that "survives if
    # the variance argument is disputed" (item 3). A negative implied true variance
    # means the observed between-cell-type spread is smaller than estimation noise alone
    # would produce, so the primary readout governs and the split is REPORTED rather
    # than hidden behind a boolean.
    primary_says_no = r["implied_var"] < 0
    secondary_says_no = r["sep_pairs"] == 0
    split = primary_says_no != secondary_says_no
    not_identifiable = primary_says_no
    if split:
        print(f"  !! INSTRUMENTS SPLIT: implied variance says "
              f"{'NOT identifiable' if primary_says_no else 'identifiable'}, "
              f"separating pairs say "
              f"{'NOT identifiable' if secondary_says_no else 'identifiable'}")
        print(f"     {r['sep_pairs']} of {r['n_pairs']} pairs separate "
              f"({100 * r['sep_pairs'] / r['n_pairs']:.1f}%), against ~5% expected at a "
              f"95% interval under no signal, so the pair count is above chance but the "
              f"spread still sits inside estimation noise.")
        print("     PRIMARY readout governs (docstring item 2), and this disagreement "
              "travels with the verdict.")
    print(f"  => ordering identifiable:      {not not_identifiable}"
          f"{'   (SPLIT, primary readout governs)' if split else ''}")
    return not_identifiable


def main() -> int:
    can = assess(CANONICAL)
    if can is None:
        print(f"canonical bootstrap absent, cannot validate the instrument: {CANONICAL}")
        return 1
    print("=" * 74)
    print("INSTRUMENT VALIDATION on the canonical target (known: NOT identifiable)")
    print("=" * 74)
    ok = report("canonical (raw cogn_global)", can)
    if not ok:
        print("\n  *** the instrument does not reproduce the known canonical verdict;")
        print("      fix that before reading anything below. ***")
        return 1
    print("\n  instrument reproduces the documented canonical verdict.")

    print("\n" + "=" * 74)
    print("RESIDUAL TARGETS")
    print("=" * 74)
    pending = []
    for name, path in TARGETS.items():
        r = assess(path)
        if r is None:
            pending.append(name)
            print(f"\n{name}: not written yet -> {path}")
            continue
        excl = report(f"{name} (residual target)", r)
        print(f"  DECISION: {'ADOPT the CMI exclusion and rebuild' if excl else 'CMI IS identifiable here; do NOT transfer the exclusion'}")
    if pending:
        print(f"\nstill pending: {', '.join(pending)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
