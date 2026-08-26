"""Can either candidate reduction RANK cell types at all, before anyone argues its meaning?

EXP-125 compares three reductions by their correlation against SEA-AD abundance (0.8334,
0.3748, 0.2819) and concludes the two candidates are "not predetermined". That comparison
presumes each score vector carries a real between-cell-type ordering. Reading the vectors
shows why that cannot be presumed: GINI spans 0.4096 to 0.4184 across all 31 cell types, a
range of 0.0088 on a statistic bounded in [0, 1]. A vector that is nearly constant will be
uncorrelated with abundance, with the model, and with everything else, so a LOW abundance
correlation is exactly what pure noise produces. That is the worst possible reason to
prefer an estimand.

THE INSTRUMENT, and it is NOT the EXP-123/126 one. Those ran a Politis-Romano subsampling
bootstrap over n=516 ROSMAP subjects. This array holds n=20 counterfactual subjects, so the
replicate dimension is the 20 subjects directly and the estimator is a plain across-subject
standard error. Same DECOMPOSITION (observed between-CT variance minus mean estimation
variance = implied true between-CT variance), different estimator and a far smaller n. The
verdicts are therefore comparable in FORM to EXP-123/126 and not in magnitude.

THE BUILT-IN CONTROL. The deployed SUM reduction spans 6.1 to 37.9, a six-fold range that
is visibly a real ordering. It is scored by the same instrument here. If the instrument
cannot certify the deployed reduction as identifiable, the instrument is uninformative and
its verdict on the candidates means nothing either.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
CF = ROOT / "outputs/canonical/interpretability/whole_model/counterfactuals"

# ROSMAP anchor, unchanged: its two files live in DIFFERENT directories, which is why they
# are named separately rather than derived from one root.
_ROSMAP_PERT = CF / "rosmap_topk/counterfactual_perturbations_fold0.npz"
_ROSMAP_DEPLOYED = CF / "rosmap/counterfactuals_fold0.json"


def _artifacts(argv: list[str]) -> tuple[pathlib.Path, pathlib.Path, str]:
    """(delta sidecar, summary json, label) for one run directory, or the ROSMAP anchor.

    D413 registered that an identifiability verdict transfers neither between targets nor
    between cohorts, so every SEA-AD region has to be scored on its own array rather than
    inheriting ROSMAP's. Passing a region directory points both files at it; with no argument
    the ROSMAP anchor is read exactly as before.
    """
    if len(argv) > 1:
        d = pathlib.Path(argv[1])
        return (d / "counterfactual_perturbations_fold0.npz",
                d / "counterfactuals_fold0.json",
                d.name)
    return _ROSMAP_PERT, _ROSMAP_DEPLOYED, "rosmap (anchor)"


N_CT, N_GENES = 31, 4785


def _per_subject_reductions(delta: np.ndarray) -> dict[str, np.ndarray]:
    """Per-SUBJECT, per-cell-type scores: ``[n_subj, 31]`` for each reduction.

    The elevated producer averages over subjects before correlating. Keeping the
    pre-reduction array is what makes the estimation error measurable at all, per
    [[feedback_aggregation_confounds_the_score]]'s "keep the pre-reduction array".
    """
    d = np.abs(delta.reshape(delta.shape[0], N_CT, N_GENES))

    s = np.sort(d, axis=-1)
    n = s.shape[-1]
    idx = np.arange(1, n + 1)
    gini = (2.0 * (s * idx).sum(axis=-1)) / (n * np.clip(s.sum(axis=-1), 1e-30, None)) - (n + 1) / n

    return {
        "deployed SUM|d|": d.sum(axis=-1),
        "GINI within block": gini,
        "MEDIAN / MAX": np.median(d, axis=-1) / np.clip(d.max(axis=-1), 1e-30, None),
    }


def main() -> None:
    pert, deployed, label = _artifacts(sys.argv)
    with np.load(pert, allow_pickle=True) as z:
        delta = np.asarray(z["delta"], dtype=np.float64)
        sids = [str(s) for s in z["subject_ids"]]
    cts = json.loads(deployed.read_text())["cell_types"]

    n_subj = delta.shape[0]
    print(f"  ARTIFACT {label}")
    print(f"  n = {n_subj} SUBJECTS ({len(set(sids))} distinct ids), "
          f"{len(cts)} CELL TYPES, {N_GENES} genes per block\n")

    hdr = (f"{'reduction':<20}{'span':>22}{'relSpread':>10}{'betweenSD':>11}{'meanSE':>10}"
           f"{'sprd/err':>10}{'impliedVar':>13}{'pairs/465':>11}  detectable  worth ranking")
    print(hdr)
    for name, per_subj in _per_subject_reductions(delta).items():
        mean_ct = per_subj.mean(axis=0)                       # [31]
        se_ct = per_subj.std(axis=0, ddof=1) / np.sqrt(n_subj)  # [31]

        between_var = float(mean_ct.var(ddof=1))
        mean_est_var = float((se_ct ** 2).mean())
        implied = between_var - mean_est_var

        # Pairs whose 95% intervals do not overlap, the EXP-123/126 robustness readout.
        diff = mean_ct[:, None] - mean_ct[None, :]
        pooled = np.sqrt(se_ct[:, None] ** 2 + se_ct[None, :] ** 2)
        sep = np.abs(diff) > 1.96 * pooled
        n_pairs = int(sep[np.triu_indices(N_CT, k=1)].sum())

        # DETECTABILITY: the variance decomposition, per EXP-126's resolved hierarchy; the
        # pair count is the robustness check and is reported even when the two disagree.
        detectable = "YES" if implied > 0 else "No"
        if (implied > 0) != (n_pairs > 23):  # 23 = 5% of 465, the no-signal expectation
            detectable += " (SPLIT)"

        # EFFECT SIZE, and it is a SEPARATE question from detectability. A reduction whose
        # 31 cell types differ by 2% of its own value has a detectable ordering as soon as
        # the estimation error is smaller than that, which says nothing about whether the
        # difference means anything in tissue. Reporting only `implied > 0` answers
        # "can this be measured" and lets it be read as "does this differ", which in noisy
        # biological data from a small extreme-selected donor set are not the same question.
        rel_spread = (mean_ct.max() - mean_ct.min()) / abs(mean_ct.max())
        # 10% across 31 cell types is the floor for calling an ordering worth ranking here.
        # It is a JUDGEMENT, stated so it can be argued with, not a test: it sits an order
        # of magnitude below the deployed SUM reduction's ~84% and an order above the
        # ~2% that a bounded concentration statistic produces on this substrate.
        worth = "yes" if rel_spread >= 0.10 else "NO, spread is noise-level"

        print(f"{name:<20}{f'{mean_ct.min():.4g} to {mean_ct.max():.4g}':>22}"
              f"{rel_spread * 100:>9.1f}%{np.sqrt(between_var):>11.5f}{se_ct.mean():>10.5f}"
              f"{np.sqrt(between_var) / se_ct.mean():>10.3f}{implied:>13.3e}"
              f"{n_pairs:>11}  {detectable:<11} {worth}")

    print("\n  TWO SEPARATE QUESTIONS, and only reporting the first is how a 2% spread")
    print("  gets read as a cell-type ordering:")
    print("    DETECTABLE    = implied true between-CT variance > 0. Answers 'is the")
    print("                    ordering measurable above estimation error at this n'.")
    print("                    Pair count's no-signal expectation is ~5% of 465 = 23.")
    print("    WORTH RANKING = relative spread of the per-CT means >= 10%. Answers 'is the")
    print("                    difference large enough to be about tissue rather than about")
    print("                    having enough subjects to resolve it'.")
    print("  A reduction can be DETECTABLE and NOT WORTH RANKING. That combination is the")
    print("  one to watch: it is what a small consistent artefact looks like.")


if __name__ == "__main__":
    main()
