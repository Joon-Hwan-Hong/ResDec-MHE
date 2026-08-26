"""Does a structural floor REPRODUCE the counterfactual MED/MAX cell-type ordering?

THE CLAIM UNDER TEST, fixed before any floor existed (FLOOR-ARM-DESIGN.md): MGE interneuron
ranks 1 of 31 under MEDIAN/MAX in 17 of 20 deployed region-modes, and 1 or 2 in 19 of 20.
MED/MAX is the ONLY reduction that survived both of this sweep's filters -- large enough to
rank (9.1 to 26.6% relative spread) and not magnitude-confounded (abundance rho 0.32 against
the deployed 0.83) -- so every reportable per-cell-type claim rests on it.

ARGMAX AND RANK CORRELATION ARE REPORTED SEPARATELY, and that is the project's hard-won
convention rather than a formatting choice. In the base-vs-residual work the gene-axis floor
reproduced the base argmax in only ONE of ten regions while BOTH floors tracked the full
ranking at Spearman +0.98. A high rho does not license an argmax claim: the disagreement is
confined to the single entry a headline would quote, so a combined score would hide exactly
the thing being claimed.

EFFECT SIZE TRAVELS WITH EVERY VERDICT. A floor arm whose own per-CT spread is noise-level
cannot meaningfully "reproduce" or "fail to reproduce" an ordering, because it has no ordering
to speak of. `relSpread` is printed for both arms so a reproduction claim can never rest on a
2% spread the way the GINI reduction's did.

READ ONLY: this opens the persisted delta sidecars and computes numpy reductions. No model, no
GPU, and it never writes into the artifact tree.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
DEST = ROOT / "outputs/replication/seaad/whole_model/counterfactuals"
KINDS = ("gene_axis", "marginal_matched")
SUBSTRATE = [
    "Deep-layer intratelencephalic",
    "MGE interneuron",
    "Deep-layer corticothalamic and 6b",
    "Upper-layer intratelencephalic",
    "CGE interneuron",
]


def _median_over_max(delta: np.ndarray, n_ct: int) -> np.ndarray:
    """Per-(subject, cell-type) median/max over genes, averaged over subjects -> [n_ct].

    THE DELTA SIDECAR IS FLAT, ``[n_subj, n_ct * n_genes]``, so it MUST be reshaped before
    any within-block reduction. Reducing the flat array over ``axis=-1`` silently computes
    one statistic per SUBJECT over all 148335 features, which is a different quantity that
    happens to have a plausible shape.

    The reshape and the ratio are character-for-character
    ``.scratchpad/cf_estimand/score_madl1_pretest.py``'s, so the number here is the same
    MEDIAN/MAX the four-way table reported rather than a re-derivation that might differ.

    The pre-reduction array is kept until the last step: the mean of the per-subject RATIO
    is not the ratio of the means.
    """
    d = np.abs(delta.reshape(delta.shape[0], n_ct, -1))
    per_subj = np.median(d, axis=-1) / np.clip(d.max(axis=-1), 1e-30, None)
    return per_subj.mean(axis=0)


def _load(run_dir: Path) -> tuple[np.ndarray, list[str], str]:
    npz = run_dir / "counterfactual_perturbations_fold0.npz"
    js = run_dir / "counterfactuals_fold0.json"
    with np.load(npz, allow_pickle=True) as z:
        key = "delta" if "delta" in z.files else z.files[0]
        delta = np.asarray(z[key], dtype=np.float64)
    payload = json.loads(js.read_text())
    # Stamps are FLAT at the top level of this producer's artifact; there is no
    # `provenance` sub-dict. Reading `payload["provenance"][...]` returns nothing and looks
    # like an unstamped run.
    return delta, payload["cell_types"], str(payload.get("input_shuffle"))


def _rank_of(vec: np.ndarray, cts: list[str], name: str) -> int:
    """1-based rank of ``name`` under ``vec``, 1 = highest score."""
    order = list(np.argsort(-vec))
    return order.index(cts.index(name)) + 1


def main() -> None:
    # TARGET MODE IS A PARAMETER, and it was HARDCODED to "relative" until 2026-08-10.
    #
    # This is the dangerous shape rather than a crash. The absolute-mode floor arm writes to
    # `<region>_absolute[_shuffle_<kind>]`, so a hardcoded "relative" run against a completed
    # absolute arm does NOT error and does NOT report anything missing: it silently re-scores
    # the relative pass and prints the numbers already in `floor_score_FINAL.txt`, which look
    # exactly like a fresh result for the arm you waited hours on. Same failure class as D324
    # and D326, where an analysis script would have exited 0 with nothing compared.
    #
    # Default stays "relative" so every number already recorded from this script reproduces
    # unchanged; only the tag construction is parameterised, no arithmetic is touched.
    #
    # Usage: score_floor.py [--mode relative|absolute] [REGION ...]
    argv = sys.argv[1:]
    mode = "relative"
    if argv and argv[0] == "--mode":
        if len(argv) < 2:
            sys.exit("--mode needs a value: relative or absolute")
        mode = argv[1]
        argv = argv[2:]
    if mode not in ("relative", "absolute"):
        sys.exit(f"unknown --mode {mode!r}: expected 'relative' or 'absolute'")
    regions = argv or [
        "DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C",
    ]
    print("MEDIAN/MAX under the deployed arm and its structural floors")
    print(f"TARGET MODE: {mode}   (every number below is true of THIS mode only)")
    print("argmax reproduction and rank correlation are SEPARATE columns, deliberately\n")
    hdr = (f"{'region':<8}{'arm':<18}{'relSpread':>10}{'MGE rank':>10}{'argmax CT':<36}"
           f"{'rho vs deployed':>16}{'argmax repro':>14}")
    print(hdr)
    rows = []
    for region in regions:
        tag = f"{region}_{mode}"
        dep_dir = DEST / tag
        if not (dep_dir / "counterfactual_perturbations_fold0.npz").is_file():
            print(f"{region:<8}deployed arm MISSING, skipped")
            continue
        dep, cts, dep_shuf = _load(dep_dir)
        dep_v = _median_over_max(dep, len(cts))
        dep_arg = cts[int(np.argmax(dep_v))]
        dep_spread = (dep_v.max() - dep_v.min()) / abs(dep_v.max())
        print(f"{region:<8}{'deployed':<18}{dep_spread * 100:>9.1f}%"
              f"{_rank_of(dep_v, cts, 'MGE interneuron'):>10}{dep_arg:<36}"
              f"{'-':>16}{'-':>14}")
        assert dep_shuf in ("None", "none"), f"{tag}: deployed arm is stamped {dep_shuf!r}"

        for kind in KINDS:
            f_dir = DEST / f"{tag}_shuffle_{kind}"
            if not (f_dir / "counterfactual_perturbations_fold0.npz").is_file():
                print(f"{'':<8}{kind:<18}{'not yet run':>10}")
                continue
            fl, f_cts, f_shuf = _load(f_dir)
            assert f_shuf == kind, f"{f_dir.name}: stamped {f_shuf!r}, expected {kind!r}"
            assert f_cts == cts, f"{f_dir.name}: cell-type roster differs from the deployed arm"
            fl_v = _median_over_max(fl, len(cts))
            fl_arg = cts[int(np.argmax(fl_v))]
            spread = (fl_v.max() - fl_v.min()) / abs(fl_v.max())
            rho = spearmanr(dep_v, fl_v).statistic
            repro = "YES" if fl_arg == dep_arg else "no"
            print(f"{'':<8}{kind:<18}{spread * 100:>9.1f}%"
                  f"{_rank_of(fl_v, cts, 'MGE interneuron'):>10}{fl_arg:<36}"
                  f"{rho:>+16.4f}{repro:>14}")
            rows.append((region, kind, fl_arg == dep_arg, rho, spread))
        print()

    if not rows:
        print("no floor arm has completed yet")
        return
    for kind in KINDS:
        sub = [r for r in rows if r[1] == kind]
        if not sub:
            continue
        n_rep = sum(1 for r in sub if r[2])
        rhos = [r[3] for r in sub]
        print(f"{kind:<18} rho median {np.median(rhos):+.4f} "
              f"(min {min(rhos):+.4f}, max {max(rhos):+.4f})   "
              f"[argmax agreed {n_rep}/{len(sub)}, SEE THE WARNING BELOW]")
    print("\n" + "=" * 78)
    print("DO NOT REPORT THE ARGMAX TALLY AS THE RESULT (D449). A count of a discrete")
    print("outcome inherits that outcome's stability, so 'reproduced k of n' is a tally of")
    print("coin flips wherever the deployed top is unresolved. Quote RHO, which does not")
    print("depend on the top entry being resolved.")
    print("")
    print(f"The stability of the deployed argmax is MODE-SPECIFIC and is NOT restated here.")
    print(f"Run:  argmax_stability.py --mode {mode}")
    print("")
    print("This block used to hardcode the RELATIVE pass's figures (gap/SE median 0.88,")
    print("P(top) median 0.705, 0.448 at DFC) and printed them under any --mode. Run against")
    print("the absolute arm it therefore asserted 0.448 for a DFC that measures 0.942, i.e. a")
    print("printed label contradicting the run it was describing. Corrected 2026-08-10.")
    print("=" * 78)
    print("\nCOUNTING RULE: the regions are ten TISSUES FROM LARGELY THE SAME 84 DONORS.")
    print("'k of n regions' is a description of correlated re-reads, not n replications,")
    print("and carries no count-based confidence. n=20 subjects per region, and they are")
    print("the 10 most-resilient and 10 most-vulnerable, not 20 random donors.")


if __name__ == "__main__":
    main()
