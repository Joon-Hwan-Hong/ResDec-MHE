"""STEP 3b of Build D. A stricter control than random, written BEFORE step 3's result was read.

WHY IT IS NEEDED. The sub-pathway expansion, set S, is dominated by amino-acid sub-pathways:
tryptophan, methionine/cysteine/taurine, tyrosine, glutamate, glycine/serine/threonine, alanine and
aspartate. A registered earlier analysis (EXP-151) already found the Amino Acid SUPER_PATHWAY
surviving Benjamini-Hochberg among nine super-pathways. So a random draw from the WHOLE panel is a
control that S could beat merely by being made of amino acids, with the brain contributing nothing.

THE CONTROL. Draw random metabolite sets that match S's SUPER_PATHWAY composition exactly, member
for member, and score them by the identical procedure. If S sits high against this null too, the
brain axis picked something inside the amino-acid neighbourhood that a coarse composition match does
not reproduce. If S sits in the middle, the honest reading is that the brain axis pointed at a broad
metabolic neighbourhood that was already known to carry signal, and the sub-pathway detail added
nothing on top.

Both readings are reportable. This script is committed to before its result is seen, which is the
only thing that makes the second reading survivable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from common import (  # noqa: E402
    RESULTS,
    SEED,
    cohort_ids,
    fitpred,
    load_serum,
    metadata,
    residual_target,
    serum_matrices,
)

N_DRAWS = 2000


def main() -> None:
    frozen = json.loads((RESULTS / "step2_metabolite_set.json").read_text())
    prior = json.loads((RESULTS / "step3_heldout_result.json").read_text())

    coh = cohort_ids()
    mb, feat, ann = load_serum()
    md = metadata()
    known = set(md["ROSMAP_IndividualID"])
    inside = [i for i in mb.index if i in coh and i in known]
    outside = [i for i in mb.index if i not in coh and i in known]
    tmap = residual_target(inside + outside, set(inside))
    train = [i for i in inside if np.isfinite(tmap.get(i, np.nan))]
    test = [i for i in outside if np.isfinite(tmap.get(i, np.nan))]
    ytr = np.array([tmap[i] for i in train])
    yte = np.array([tmap[i] for i in test])

    L_tr, L_te, ok = serum_matrices(mb, feat, train, test)
    kept = [c for c, k in zip(feat, ok) if k]
    mu, sd = L_tr[:, ok].mean(0), L_tr[:, ok].std(0)
    sd[sd == 0] = 1.0
    Ztr = (L_tr[:, ok] - mu) / sd
    Zte = (L_te[:, ok] - mu) / sd
    pos = {c: j for j, c in enumerate(kept)}

    sup = {str(r["CHEM_ID"]).strip(): str(r["SUPER_PATHWAY"]) for _, r in ann.iterrows()}
    pool: dict[str, list[int]] = {}
    for c in kept:
        pool.setdefault(sup.get(c, "nan"), []).append(pos[c])

    out = {}
    rng = np.random.default_rng(SEED + 2)
    for name in ("W_neuroactive_ligand", "S_sub_pathway_expansion"):
        members = [c for c in frozen["sets"][name] if c in pos]
        need: dict[str, int] = {}
        for c in members:
            k = sup.get(c, "nan")
            need[k] = need.get(k, 0) + 1
        feasible = all(len(pool.get(k, [])) >= n for k, n in need.items())
        obs = prior["arms"][name]["r"]
        print(f"{name}: k {len(members)}, composition {need}, feasible {feasible}", flush=True)
        if not feasible:
            out[name] = {"note": "composition not drawable from the QC-passing panel", "composition": need}
            continue
        draws = np.empty(N_DRAWS)
        for b in range(N_DRAWS):
            cols = np.concatenate([rng.choice(pool[k], size=n, replace=False) for k, n in need.items()])
            pr, _ = fitpred(Ztr[:, cols], ytr, Zte[:, cols])
            draws[b] = float(stats.pearsonr(yte, pr)[0])
        out[name] = {
            "k": len(members),
            "composition": need,
            "n_draws": N_DRAWS,
            "observed_r": obs,
            "matched_r_mean": round(float(draws.mean()), 4),
            "matched_r_sd": round(float(draws.std(ddof=1)), 4),
            "matched_r_p95": round(float(np.quantile(draws, 0.95)), 4),
            "percentile_of_observed": round(float((draws < obs).mean() * 100), 2),
            "p_vs_matched": round((int((draws >= obs).sum()) + 1) / (N_DRAWS + 1), 5),
            "z_vs_matched": round(float((obs - draws.mean()) / draws.std(ddof=1)), 3),
        }
        print(
            f"  observed r {obs:+.4f} | composition-matched mean {draws.mean():+.4f} sd "
            f"{draws.std(ddof=1):.4f} | percentile {out[name]['percentile_of_observed']:.1f} | "
            f"p {out[name]['p_vs_matched']:.4f}",
            flush=True,
        )

    path = RESULTS / "step3b_composition_matched_control.json"
    path.write_text(json.dumps({"n_train": len(train), "n_heldout": len(test), "arms": out}, indent=2))
    print(f"\nwrote {path}")


main()
