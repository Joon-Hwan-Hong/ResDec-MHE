"""#432's deliverable: floor the DEPLOYED 10-method rank consensus AS A WHOLE.

Until now the consensus could not be floored end to end. Eight of its ten rank
methods had structural floors; Wasserstein gained one at EXP-109 and LOCO only
once ``floor_loco_per_ct`` reaches the artifact (D277 found the producer computed
it and the aggregation dropped it, so the first attempt would have emitted
nothing).

The question. Every INDIVIDUAL method's per-cell-type ranking has been shown
reproducible from structureless input (10 of 11 in ROSMAP). A consensus is a
different object: it could in principle be more robust than its members, because
averaging ten rankings might cancel each one's structural component. This asks
whether it is.

Method. Rebuild the SAME consensus statistic the deployed figure reports
(``top5_counts`` over ``RANK_CONSENSUS_METHODS``, which is what
``compute_consensus`` emits) twice: once from the observed per-method rankings,
once from each method's floored ranking under one shuffle kind. Then compare the
two consensuses, not the two sets of member rankings.

Instrument. These are GPU-produced attributions reduced to RANKS, so rank
agreement and argmax identity are the instruments; equality is not. Report argmax
agreement and rank correlation SEPARATELY (section-7 rule 9): the floor programme
has counterexamples in both directions, +0.98 with 1/10 argmax agreement and
+0.8565 with the argmax still reproduced.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.resdec_mhe.interpretability.make_consensus_heatmap_figure import (  # noqa: E402
    RANK_CONSENSUS_METHODS,
    _load_all_rankings,
    _rank_dict,
    resolve_method_json_paths,
)
from src.analysis.whole_model.method_registry import (  # noqa: E402
    score_attention,
    score_captum,
    score_wasserstein,
)

INTERP = ROOT / "outputs/canonical/interpretability"
# The gradient and attention floors live under their own whole_model trees, not
# beside the deployed unshuffled artifacts. Verified by locating each directory.
GRAD = INTERP / "whole_model/gradient_trio/rosmap"
ATTN = INTERP / "whole_model/attention_family/rosmap"
REFRESH = INTERP / "whole_model/consensus_refresh/rosmap"
FLOOR_LOCO = ROOT / "outputs/canonical/interpretability/whole_model/structural_floor_loco/structural_floor.json"

# Each rank method -> (floor artifact under the given shuffle kind, scorer).
# GradientSHAP and SmoothGrad share one producer directory but different files.
def _floor_paths(kind: str) -> dict[str, tuple[pathlib.Path, str]]:
    return {
        "IG":            (GRAD / f"captum_ig_shuffle_{kind}/composite_attribution_summary.json", "captum"),
        "GradientSHAP":  (GRAD / f"captum_robustness_shuffle_{kind}/gradientshap_attribution_summary.json", "captum"),
        "SmoothGrad":    (GRAD / f"captum_robustness_shuffle_{kind}/smoothgrad_attribution_summary.json", "captum"),
        "AttnLRP":       (ATTN / f"attention_attribution_shuffle_{kind}/attention_attribution_summary.json", "attn:attnlrp"),
        "GMAR":          (ATTN / f"attention_attribution_shuffle_{kind}/attention_attribution_summary.json", "attn:gmar"),
        "GAF AF":        (ATTN / f"attention_attribution_shuffle_{kind}/attention_attribution_summary.json", "attn:gaf_af"),
        "GAF AGF":       (ATTN / f"attention_attribution_shuffle_{kind}/attention_attribution_summary.json", "attn:gaf_agf"),
        "GAF GF":        (ATTN / f"attention_attribution_shuffle_{kind}/attention_attribution_summary.json", "attn:gaf_gf"),
        "Wasserstein":   (REFRESH / f"distributional_resilience_shuffle_{kind}/wasserstein_per_celltype_pseudobulk.json", "wass"),
    }


def _score(path: pathlib.Path, how: str) -> dict[str, float] | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    if how == "captum":
        return score_captum(d)
    if how == "wass":
        return score_wasserstein(d)
    if how.startswith("attn:"):
        return score_attention(d, how.split(":", 1)[1])
    raise ValueError(how)


def _top5_counts(rankings: dict[str, dict[str, int]], roster: list[str]) -> dict[str, int]:
    """The DEPLOYED consensus statistic: how many RANK methods place each CT top-5."""
    return {
        ct: sum(1 for m, r in rankings.items()
                if m in RANK_CONSENSUS_METHODS and r.get(ct, 10**6) <= 5)
        for ct in roster
    }


# The observed rankings and the floored LOCO block are read from disk and do not change
# during a run, but `consensus_floor_summary` is called once per shuffle kind and `main`
# calls it again, so an unmemoized loader re-reads ~11 method JSONs each time. Pure IO
# reuse: no value is recomputed differently, and the callers' output is unchanged.
_OBS_CACHE: dict[str, dict] = {}
_LOCO_CACHE: dict[str, object] = {}


def _observed_rankings() -> dict:
    if "obs" not in _OBS_CACHE:
        _OBS_CACHE["obs"] = _load_all_rankings(
            resolve_method_json_paths("rosmap"), "rosmap", None)
    return _OBS_CACHE["obs"]


def _loco_floor() -> tuple[dict | None, list | None]:
    """``(floor_loco_per_ct, cell_types)`` from the structural-floor artifact, once."""
    if "loaded" not in _LOCO_CACHE:
        if FLOOR_LOCO.exists():
            fj = json.loads(FLOOR_LOCO.read_text())
            _LOCO_CACHE["v"] = (fj.get("floor_loco_per_ct"), fj.get("cell_types"))
        else:
            _LOCO_CACHE["v"] = (None, None)
        _LOCO_CACHE["loaded"] = True
    return _LOCO_CACHE["v"]  # type: ignore[return-value]


def consensus_floor_summary(kind: str) -> dict | None:
    """Rebuild the DEPLOYED consensus twice (observed, floored) under one shuffle kind.

    Returns the comparison as data so the draft's number-verification script can
    re-derive the published figures without duplicating this reconstruction.
    Returns None when the floored LOCO arm is absent, since a 9-method consensus is
    a different statistic and must not be silently compared against the 10-method one.
    """
    obs = _observed_rankings()
    roster = sorted({ct for r in obs.values() for ct in r})
    loco_floor, cts = _loco_floor()
    if not loco_floor or kind not in loco_floor:
        return None

    fl: dict[str, dict[str, int]] = {}
    for m, (p, how) in _floor_paths(kind).items():
        sc = _score(p, how)
        if sc is not None:
            fl[m] = _rank_dict(sc)
    vec = np.asarray(loco_floor[kind]["true_composite"], float)
    fl["LOCO"] = _rank_dict({c: float(v) for c, v in zip(cts, vec)})

    shared = [m for m in RANK_CONSENSUS_METHODS if m in fl]
    o = _top5_counts({m: obs[m] for m in shared}, roster)
    f = _top5_counts(fl, roster)
    ov = np.array([o[c] for c in roster], float)
    fv = np.array([f[c] for c in roster], float)
    t5o = {c for c in sorted(roster, key=lambda c: -o[c])[:5]}
    t5f = {c for c in sorted(roster, key=lambda c: -f[c])[:5]}
    return {
        "n_methods": len(shared),
        "observed_top": sorted(c for c in roster if o[c] == max(o.values())),
        "floored_top": sorted(c for c in roster if f[c] == max(f.values())),
        "observed_max_count": int(max(o.values())),
        "floored_max_count": int(max(f.values())),
        "spearman": float(spearmanr(ov, fv).statistic),
        "top5_overlap": len(t5o & t5f),
    }


def main() -> int:
    obs = _observed_rankings()
    roster = sorted({ct for r in obs.values() for ct in r})
    obs_counts = _top5_counts(obs, roster)

    loco_floor = None
    if FLOOR_LOCO.exists():
        fj = json.loads(FLOOR_LOCO.read_text())
        loco_floor = fj.get("floor_loco_per_ct")
        cts = fj.get("cell_types")
    print(f"floor_loco artifact present: {FLOOR_LOCO.exists()}   "
          f"carries floor_loco_per_ct: {bool(loco_floor)}")
    if not loco_floor:
        print("\n#432 has not landed yet (or emitted no floored LOCO). Running the")
        print("9-method partial consensus so the machinery is validated meanwhile.\n")

    for kind in ("gene_axis", "marginal_matched"):
        print(f"\n{'='*76}\nSHUFFLE KIND: {kind}")
        fl: dict[str, dict[str, int]] = {}
        missing = []
        for m, (p, how) in _floor_paths(kind).items():
            sc = _score(p, how)
            if sc is None:
                missing.append(m)
            else:
                fl[m] = _rank_dict(sc)
        # LOCO's floor comes from the structural-floor artifact, not a shuffle dir
        if loco_floor and kind in loco_floor:
            vec = np.asarray(loco_floor[kind]["true_composite"], float)
            fl["LOCO"] = _rank_dict({c: float(v) for c, v in zip(cts, vec)})
        else:
            missing.append("LOCO")

        print(f"  floored methods available: {len(fl)} of {len(RANK_CONSENSUS_METHODS)}"
              + (f"   MISSING: {missing}" if missing else ""))
        if not fl:
            continue

        # Compare the CONSENSUS, restricted to the methods available on both sides
        shared = [m for m in RANK_CONSENSUS_METHODS if m in fl]
        obs_sub = {m: obs[m] for m in shared}
        o = _top5_counts(obs_sub, roster)
        f = _top5_counts(fl, roster)
        ov = np.array([o[c] for c in roster], float)
        fv = np.array([f[c] for c in roster], float)
        rho = spearmanr(ov, fv).statistic
        top_o = [c for c in roster if o[c] == max(o.values())]
        top_f = [c for c in roster if f[c] == max(f.values())]
        print(f"  consensus over the {len(shared)} shared methods:")
        print(f"    observed top (count {int(max(o.values()))}): {top_o}")
        print(f"    floored  top (count {int(max(f.values()))}): {top_f}")
        print(f"    argmax set identical: {set(top_o) == set(top_f)}")
        print(f"    Spearman(observed counts, floored counts) = {rho:+.4f}")
        t5o = {c for c in sorted(roster, key=lambda c: -o[c])[:5]}
        t5f = {c for c in sorted(roster, key=lambda c: -f[c])[:5]}
        print(f"    top-5 overlap: {len(t5o & t5f)}/5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
